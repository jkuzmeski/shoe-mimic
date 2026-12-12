"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on every clip of the motion library.

Each clip plays once from its first frame (one env per clip), deterministic policy; ``--action-noise``
adds training's exploration noise instead (N(0, sigma^2) on the excitations, clipped to [0, 1]). A clip
fails if its rollout triggers a training termination. Normalized return is the undiscounted reward sum
divided by its maximum attainable value. Tracking errors, over every state reached before a clip's end or failure,
against its reference frame (``METRICS``):

* joints: ``joint_rmse_deg`` and ``joint_mae_deg`` over the independent joint angles, ``joint_mae_all_deg`` over every
  non-root joint (the coupled ones too: MS-Human-700's 79; slide joints count by their value);
* root-relative bodies, the reward's sites without the pelvis: ``body_rmse_cm`` (RMS distance) and ``mpjpe_mm`` (mean
  distance) of their world-axis offsets from the pelvis; ``mpjpe_pelvis_mm`` the same mean with the pelvis counted (its
  term is 0); ``mpjpe_root_mm`` and ``mpjpe_heading_mm`` with the offsets in the root's frame and in its heading
  (yaw) frame;
* world: ``g_mpjpe_mm`` the tracked bodies' positions, pelvis included; ``root_ori_rad`` the root's rotation angle;
  ``body_vel_mps`` the tracked bodies' linear velocities.

Each is pooled over all counted states of all clips, and with the suffix ``_clip`` averaged per clip first, then over
the clips that counted a state; ``per_clip_err`` holds each clip's pooled values.

  uv run ms-eval --checkpoint logs/rsl_rl/mshuman700_tracking/<run>/model_014000.pt \
      --motion-file data/mshuman700_kit/kit_kinesis_test.txt
  uv run ms-eval --run-dir logs/rsl_rl/mshuman700_tracking/<run> --motion-file data/mshuman700_kit/kit_kinesis_test.txt --watch

``--skip-before-min M`` (with ``--run-dir``) leaves out the checkpoints saved before M minutes of training (their
``wall_time``): on MS-Human-700 every clip still fails in the first minutes, so evaluating them only costs time.

``--batch K`` (with ``--run-dir``) evaluates K checkpoints at once in one env of K x C worlds (world k C + j plays clip
j with checkpoint k): with ~100 clips the GPU is mostly idle per step, so K checkpoints take about as long as one. A
rollout matches the one-at-a-time evaluation up to the float rounding the worlds' shared contact pools introduce (on
a 5 s clip ~1e-3 of its return; the GPU evaluation already differs that much between runs).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from tensordict import TensorDict

from muscle_supermimic.assets.robots.mshuman700 import SUBJECT_SCALE_ENV, SubjectScale
from muscle_supermimic.tasks.tracking.mdp.motion import load_force_targets, motion_files
from muscle_supermimic.utils.rotations import mat_to_quat


def _apply_subject_scale_env(subject_scale: dict | str | Path | None) -> None:
    if subject_scale is None:
        return
    scale = SubjectScale.from_dict(subject_scale) if isinstance(subject_scale, dict) else SubjectScale.from_json(subject_scale)
    os.environ[SUBJECT_SCALE_ENV] = json.dumps(scale.to_dict())


def _clips_have_force_targets(motion_path: str) -> tuple[bool, bool]:
    """Return ``(has_grf_z, has_grf_xy)`` across all clips in ``motion_path``."""
    files = motion_files(motion_path)
    if not files:
        return False, False
    has_xy = True
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
        if not {"grf_z_n", "grf_z_valid"} <= keys:
            return False, False
        has_xy &= "grf_xyz_n" in keys
    return True, has_xy


def _parse_reward_func_tags(yaml_text: str) -> dict[str, str]:
    """Extract ``!!python/name:...`` tags for ``rewards.<name>.func`` without executing arbitrary YAML."""
    tags: dict[str, str] = {}
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        return tags
    for k_node, v_node in root.value:
        if k_node.value == "rewards" and isinstance(v_node, yaml.MappingNode):
            for r_key, r_val in v_node.value:
                if not isinstance(r_val, yaml.MappingNode):
                    continue
                for f_key, f_val in r_val.value:
                    if f_key.value == "func" and isinstance(f_val.tag, str) and "python/name:" in f_val.tag:
                        tags[str(r_key.value)] = f_val.tag.split("python/name:", 1)[1]
    return tags


def _resolve_reward_func(name: str, func_path: str | None):
    """Safely resolve a reward function from ``muscle_supermimic.tasks.tracking.mdp.rewards``."""
    from muscle_supermimic.tasks.tracking.mdp import rewards as mdp_rewards

    if func_path:
        prefix = "muscle_supermimic.tasks.tracking.mdp.rewards."
        if not func_path.startswith(prefix):
            raise ValueError(f"Unsupported reward function path for {name!r}: {func_path!r}")
        attr = func_path[len(prefix) :]
        fn = getattr(mdp_rewards, attr, None)
        if fn is None:
            raise ValueError(f"Reward function {func_path!r} for term {name!r} not found")
        return fn
    fn = getattr(mdp_rewards, name, None)
    if fn is None:
        raise ValueError(f"Cannot resolve reward function for saved term {name!r}")
    return fn


def _apply_env_yaml_rewards(cfg, env_yaml: str | Path | None) -> None:
    """Restore full saved training reward specification from ``params/env.yaml`` and assert parity."""
    if env_yaml is None:
        return
    path = Path(env_yaml)
    if not path.is_file():
        return
    from mjlab.managers.reward_manager import RewardTermCfg

    text = path.read_text(encoding="utf-8")
    saved = yaml.load(text, Loader=yaml.BaseLoader) or {}
    saved_rewards = saved.get("rewards") or {}
    func_tags = _parse_reward_func_tags(text)
    is_full_spec = bool(saved_rewards) and all(isinstance(s, dict) and "func" in s for s in saved_rewards.values())

    if is_full_spec:
        for extra in [k for k in list(cfg.rewards) if k not in saved_rewards]:
            cfg.rewards.pop(extra)

    expected: dict[str, tuple[float | None, dict | None]] = {}
    for name, spec in saved_rewards.items():
        if not isinstance(spec, dict):
            continue
        w = float(spec["weight"]) if "weight" in spec else None
        params = (
            {key: yaml.safe_load(value) for key, value in spec["params"].items()}
            if isinstance(spec.get("params"), dict)
            else None
        )
        expected[name] = (w, params)
        if name in cfg.rewards:
            reward = cfg.rewards[name]
            if w is not None:
                reward.weight = w
            if params is not None:
                reward.params = params
        else:
            fn = _resolve_reward_func(name, func_tags.get(name))
            cfg.rewards[name] = RewardTermCfg(
                func=fn,
                weight=0.0 if w is None else w,
                params={} if params is None else params,
            )

    if is_full_spec:
        assert set(cfg.rewards) == set(saved_rewards), (
            f"Eval reward terms mismatch saved env.yaml: {sorted(cfg.rewards)} vs {sorted(saved_rewards)}"
        )
    for name, (w, params) in expected.items():
        assert name in cfg.rewards, f"Missing restored reward term {name!r}"
        if w is not None:
            assert math.isclose(float(cfg.rewards[name].weight), w, rel_tol=1e-6, abs_tol=1e-9), (
                f"Reward weight parity failed for {name!r}: {cfg.rewards[name].weight} != {w}"
            )
        if params is not None:
            assert cfg.rewards[name].params == params, (
                f"Reward params parity failed for {name!r}: {cfg.rewards[name].params} != {params}"
            )

    saved_motion = (saved.get("commands") or {}).get("motion") or {}
    if "motion" in cfg.commands:
        for key in ("compliant_tendons", "include_phase"):
            if key in saved_motion:
                setattr(cfg.commands["motion"], key, bool(yaml.safe_load(saved_motion[key])))


def build(task: str, motion_path: str, device: str, copies: int = 1, decimation: int | None = None,
          stride: int | None = None, *, shoe_mount: dict | None = None,
          subject_scale: dict | str | Path | None = None, env_yaml: str | Path | None = None):
    _apply_subject_scale_env(subject_scale)
    import mjlab.tasks  # noqa: F401  (registers the tasks, ours included via the entry point)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(task)
    _apply_env_yaml_rewards(cfg, env_yaml)
    cmd = cfg.commands["motion"]
    has_grf_z, has_grf_xy = _clips_have_force_targets(motion_path)
    if cmd.shoes is None or not has_grf_z:
        cfg.rewards.pop("mimic_grf", None)
    if cmd.shoes is None or not (has_grf_z and has_grf_xy):
        cfg.rewards.pop("mimic_grf_xy", None)
    cmd.motion_file = motion_path
    cmd.sampling_mode = "start"
    if shoe_mount is not None:
        if cmd.shoes is None:
            raise ValueError("--shoe-calibration requires a Digital Shoe task")
        from muscle_supermimic.tasks.tracking.mdp.shoe_contact import apply_shoe_mount

        apply_shoe_mount(cmd.shoes, shoe_mount)
    if decimation:  # the control rate the policy was trained at (--env.decimation; the task's 5 is 100 Hz)
        cfg.decimation = decimation
    if stride:  # the goal's frame spacing it was trained with (--env.commands.motion.stride)
        cmd.stride = stride
    cfg.scene.num_envs = len(motion_files(motion_path)) * copies  # world i plays clip i % C (sampling_mode "start")
    cfg.terminations.pop("time_out", None)  # every clip runs to its end
    if "motion_end" in cfg.terminations:
        # Stop before the final clamped-lookahead braking tail while keeping >= 97% of every clip.
        cfg.terminations["motion_end"].params = {
            **cfg.terminations["motion_end"].params,
            "tail_frames": 2 * cmd.stride,
            "max_tail_frac": 0.03,
        }
    if "root_pos_dev" in cfg.terminations:
        # Eval only terminates on real falls (|dz| > 0.35 m), not open-loop lateral (X, Y) yaw drift on long clips.
        cfg.terminations["root_pos_dev"].params = {
            **cfg.terminations["root_pos_dev"].params,
            "z_only": True,
            "threshold": 0.35,
        }
    cfg.episode_length_s = 1e9
    cfg.auto_reset = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device=device)
    _attach_grf_targets(runner.cmd, motion_path)
    return env, runner


def _attach_grf_targets(cmd, motion_path: str) -> None:
    """Attach reference GRF arrays onto ``cmd.motion`` for evaluation when shoe clips supply them."""
    if cmd.shoe_contact is None or cmd.motion.grf_z_n is not None:
        return
    files = motion_files(motion_path)
    has_xy = True
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
        if not {"grf_z_n", "grf_z_valid"} <= keys:
            return
        has_xy &= "grf_xyz_n" in keys
    m = cmd.motion
    m.grf_z_n, m.grf_z_valid, m.grf_xy_n = load_force_targets(files, m.dt, str(m.device), require_xy=has_xy)


def _yaw(R: torch.Tensor) -> torch.Tensor:
    """The rotation about the world z axis to the horizontal heading of R's x axis (..., 3, 3)."""
    psi = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    c, s, z = psi.cos(), psi.sin(), torch.zeros_like(psi)
    return torch.stack((c, -s, z, s, c, z, z, z, z + 1.0), -1).unflatten(-1, (3, 3))


def _in_frame(F: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """The non-root bodies' offsets from the root (body 0) in the frames F (..., 3, 3): F^T (P[1:] - P[0])."""
    return torch.einsum("...ji,...bj->...bi", F, P[..., 1:, :] - P[..., :1, :])


def _angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Rotation angle of Ra^T Rb [rad], from its axis and trace parts (accurate near 0, unlike acos)."""
    M = Ra.transpose(-1, -2) @ Rb
    s = torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1).norm(dim=-1)
    return torch.atan2(s, M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2] - 1.0)


def _track_errors(cmd, ctx=None, f: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Per world, the current state's errors against its reference frame (the per-state means ``METRICS`` average):
    squared and absolute errors of the joints [rad], squared and plain distances of the bodies [m], the root's rotation
    angle [rad] and the bodies' velocity errors [m/s]."""
    if ctx is None:
        ctx = cmd.obs_ctx()
    h, m = cmd.heads, cmd.motion
    if f is None:
        f = cmd.f
    P, _, V, _ = h.fk(ctx)
    rP, R, rR = m.body_p[f], ctx.S[1], m.root_R[f]  # canonical root rotations (x forward, z up)
    dq, dqa = ctx.S[4] - m.q[f], h.joints(ctx)[0] - h.ref_q[f]
    e = h.sites(ctx)[0] - h.ref_rpos[f]  # world-axis offsets from the pelvis, pelvis excluded
    d = e.norm(dim=-1)
    return {
        "q_sq": (dq**2).mean(-1), "q_abs": dq.abs().mean(-1), "qa_abs": dqa.abs().mean(-1),
        "b_sq": (e**2).sum(-1).mean(-1), "b_d": d.mean(-1), "b_d_pelvis": d.sum(-1) / (d.shape[-1] + 1),
        "b_root": (_in_frame(R, P) - _in_frame(rR, rP)).norm(dim=-1).mean(-1),
        "b_heading": (_in_frame(_yaw(R), P) - _in_frame(_yaw(rR), rP)).norm(dim=-1).mean(-1),
        "g_d": (P - rP).norm(dim=-1).mean(-1), "root_ori": _angle(R, rR), "body_vel": (V - m.body_v[f]).norm(dim=-1).mean(-1),
    }  # fmt: skip


_mm = lambda x: 1000.0 * x  # noqa: E731
METRICS = {  # name: (the per-state error it averages, the transform of that average)
    "joint_rmse_deg": ("q_sq", lambda x: math.degrees(math.sqrt(x))),
    "joint_mae_deg": ("q_abs", math.degrees),
    "joint_mae_all_deg": ("qa_abs", math.degrees),
    "body_rmse_cm": ("b_sq", lambda x: 100.0 * math.sqrt(x)),
    "mpjpe_mm": ("b_d", _mm),
    "mpjpe_pelvis_mm": ("b_d_pelvis", _mm),
    "mpjpe_root_mm": ("b_root", _mm),
    "mpjpe_heading_mm": ("b_heading", _mm),
    "g_mpjpe_mm": ("g_d", _mm),
    "root_ori_rad": ("root_ori", float),
    "body_vel_mps": ("body_vel", float),
}
CSV_HEAD = "iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed"


def _grf_step_errors(cmd, f: torch.Tensor | None = None) -> dict[str, torch.Tensor] | None:
    """Per world, step-averaged GRF sums, valid stance sample counts, and step peak vertical load."""
    m = cmd.motion
    if cmd.shoe_contact is None or m.grf_z_n is None or m.grf_z_valid is None:
        return None
    if f is None:
        f = cmd.f
    pred = cmd.shoe_contact.step_force_xyz()
    measured = m.grf_z_valid[f]
    mask = measured.float()
    ref_z = m.grf_z_n[f]
    fz = pred[..., 2]
    out = {
        "fz_sq": (torch.where(measured, fz - ref_z, 0.0) ** 2).sum(-1),
        "fz_pred": (fz * mask).sum(-1),
        "fz_ref": (ref_z * mask).sum(-1),
        "n_grf": mask.sum(-1),
        "peak_fz": fz.amax(-1),
    }
    if m.grf_xy_n is not None:
        diff_xy = torch.where(measured.unsqueeze(-1), pred[..., :2] - m.grf_xy_n[f], 0.0)
        out["fx_sq"] = (diff_xy[..., 0] ** 2).sum(-1)
        out["fy_sq"] = (diff_xy[..., 1] ** 2).sum(-1)
    return out


def _accumulate_step(acc: dict | None, n_ok: torch.Tensor, grf_acc: dict | None, cmd, ok: torch.Tensor):
    errs = _track_errors(cmd)
    acc = {k: e * ok if acc is None else acc[k] + e * ok for k, e in errs.items()}
    n_ok += ok
    grf = _grf_step_errors(cmd)
    if grf is not None:
        if grf_acc is None:
            grf_acc = {k: (torch.where(ok.bool(), v, 0.0) if k == "peak_fz" else v * ok) for k, v in grf.items()}
        else:
            for k, v in grf.items():
                grf_acc[k] = torch.maximum(grf_acc[k], torch.where(ok.bool(), v, 0.0)) if k == "peak_fz" else grf_acc[k] + v * ok
    return acc, n_ok, grf_acc


def _grf_metrics(grf_acc: dict | None, names) -> dict:
    if grf_acc is None:
        return {}
    g = {k: v.double().cpu() for k, v in grf_acc.items()}
    n = g["n_grf"]
    counted = (n > 0).nonzero().flatten().tolist()
    specs = {
        "fz_rmse_n": (lambda idx: math.sqrt(float(g["fz_sq"][idx].sum() / n[idx].sum().clamp(min=1)))),
        "fz_mean_err_n": (lambda idx: float((g["fz_pred"][idx] - g["fz_ref"][idx]).sum() / n[idx].sum().clamp(min=1))),
        "peak_fz_n": (lambda idx: float(g["peak_fz"][idx].max())),
    }
    if "fx_sq" in g:
        specs["fx_rmse_n"] = lambda idx: math.sqrt(float(g["fx_sq"][idx].sum() / n[idx].sum().clamp(min=1)))
        specs["fy_rmse_n"] = lambda idx: math.sqrt(float(g["fy_sq"][idx].sum() / n[idx].sum().clamp(min=1)))
    out, per = {}, {names[i]: {} for i in counted}
    for key, fn in specs.items():
        out[key] = fn(slice(None)) if counted else float("nan")
        vals = [fn(i) for i in counted]
        out[key + "_clip"] = sum(vals) / len(vals) if vals else float("nan")
        for i, v in zip(counted, vals):
            per[names[i]][key] = round(v, 5)
    return {**out, "_grf_per_clip": per}


def _reward_component_bucket(name: str) -> str:
    if name.startswith("mimic_grf"):
        return "grf"
    if "metabolic" in name:
        return "metabolism"
    if "effort" in name:
        return "effort"
    if name.startswith("mimic_"):
        return "motion"
    return "other"


def _reward_component_summary(
    term_ret: torch.Tensor,
    reward_names: list[str],
    eff_steps: torch.Tensor,
    max_step_reward: float,
) -> dict:
    """Summarize per-term and grouped (motion, grf, effort, metabolism) undiscounted & normalized return sums."""
    denom = (eff_steps.float() * max_step_reward).unsqueeze(-1)
    norm_terms = (term_ret / denom).mean(0).double().cpu().tolist()
    raw_terms = term_ret.mean(0).double().cpu().tolist()
    term_norm_map = {n: round(float(v), 6) for n, v in zip(reward_names, norm_terms, strict=True)}
    term_raw_map = {n: round(float(v), 6) for n, v in zip(reward_names, raw_terms, strict=True)}
    comp_norm = {"motion": 0.0, "grf": 0.0, "effort": 0.0, "metabolism": 0.0}
    comp_raw = {"motion": 0.0, "grf": 0.0, "effort": 0.0, "metabolism": 0.0}
    for n, vn, vr in zip(reward_names, norm_terms, raw_terms, strict=True):
        b = _reward_component_bucket(n)
        comp_norm[b] = comp_norm.get(b, 0.0) + float(vn)
        comp_raw[b] = comp_raw.get(b, 0.0) + float(vr)
    return {
        "max_step_reward": round(float(max_step_reward), 6),
        "reward_components": {k: round(v, 6) for k, v in comp_norm.items()},
        "reward_component_sums": {k: round(v, 6) for k, v in comp_raw.items()},
        "reward_terms": term_norm_map,
        "reward_term_sums": term_raw_map,
    }


def _metrics(acc: dict, n: torch.Tensor, names, grf_acc: dict | None = None) -> dict:
    """``METRICS`` pooled over the counted states, per clip first (``_clip``), and each clip's (``per_clip_err``)."""
    acc, n = {k: v.double().cpu() for k, v in acc.items()}, n.double().cpu()
    counted = (n > 0).nonzero().flatten().tolist()
    out, per = {}, {names[i]: {} for i in counted}
    for name, (k, fn) in METRICS.items():
        out[name] = fn(float(acc[k].sum() / n.sum().clamp(min=1)))
        vals = [fn(float(acc[k][i] / n[i])) for i in counted]
        out[name + "_clip"] = sum(vals) / len(vals) if vals else float("nan")
        for i, v in zip(counted, vals):
            per[names[i]][name] = round(v, 5)
    grf_out = _grf_metrics(grf_acc, names)
    for clip_name, vals in grf_out.pop("_grf_per_clip", {}).items():
        per.setdefault(clip_name, {}).update(vals)
    return {**out, **grf_out, "per_clip_err": per}


def _effective_clip_steps(u, cmd) -> torch.Tensor:
    """Effective evaluated step count per clip, accounting for any ``motion_end`` tail trimming."""
    m = cmd.motion
    steps = (m.clip_len - 1).clamp(min=1)
    tm = u.termination_manager
    if "motion_end" in tm._term_names:
        params = tm.get_term_cfg("motion_end").params
        tail_frames = int(params.get("tail_frames", 0))
        max_tail_frac = float(params.get("max_tail_frac", 0.03))
        if tail_frames > 0:
            cap = (m.clip_len.float() * max_tail_frac).long()
            tail = torch.minimum(torch.full_like(cap, tail_frames), cap)
            steps = (m.clip_len - 1 - tail).clamp(min=1)
    return steps


def _can_graph_eval(u, runner, action_noise: float, use_graph: bool) -> bool:
    return (
        use_graph
        and str(u.device).startswith("cuda")
        and action_noise == 0.0
        and runner.hist == 0
        and not u.event_manager.available_modes
        and not u.cfg.auto_reset
    )


class _GraphedEvalStepper:
    """CUDA-graphed evaluation stepper (modeled on ``Collector``) with zero per-step host syncs."""

    def __init__(self, env, runner, policies: list, *, warmup: int = 3):
        import mujoco_warp as mjwarp
        from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx

        self._StepCtx = StepCtx
        self.r, self.u, self.cmd, self.mjwarp = runner, env.unwrapped, runner.cmd, mjwarp
        u, r, cmd = self.u, self.r, self.cmd
        self.sim = sim = u.sim
        d = sim.data
        self.qpos, self.qvel, self.act, self.ctrl = (getattr(d, k)._tensor for k in ("qpos", "qvel", "act", "ctrl"))
        self.reset_mask = sim._reset_mask._tensor
        self.ctrl_ids = cmd.robot.indexing.ctrl_ids.long()
        N, C = u.num_envs, len(cmd.motion.names)
        K = N // C
        assert N == K * C and 1 <= len(policies) <= K, (N, C, len(policies))
        self.N, self.C, self.K = N, C, K
        self.pols = list(policies) + [policies[-1]] * (K - len(policies))
        self.a_last = torch.zeros_like(u.action_manager.action)
        self.a_prev = torch.zeros_like(u.action_manager.prev_action)
        self.imp_states = (
            [torch.zeros(C, r.imp_state_dim, device=u.device) for _ in self.pols]
            if r.imp_state_dim and any(p.raw_output for p in self.pols)
            else None
        )
        self.fail_terms = [(fn, {k: v for k, v in p.items() if k != "soft_width"}) for fn, p in r.fail_terms]
        tm = u.termination_manager
        self.time_outs = [(tc.func, tc.params) for tc in tm._term_cfgs if tc.time_out]
        self.env_clip_id = torch.arange(N, device=u.device, dtype=torch.long) % C
        self.start_frames = cmd.motion.clip_start[self.env_clip_id].clone()
        self.start_bins = torch.zeros(N, dtype=torch.long, device=u.device)
        self.ret = torch.zeros(N, device=u.device)
        self.term_ret = torch.zeros((N, len(r.reward_terms)), device=u.device)
        self.done_eval = torch.zeros(N, dtype=torch.bool, device=u.device)
        self.failed = torch.zeros(N, dtype=torch.bool, device=u.device)
        self.n_ok = torch.zeros(N, device=u.device)
        self.acc = {
            k: torch.zeros(N, device=u.device)
            for k in ("q_sq", "q_abs", "qa_abs", "b_sq", "b_d", "b_d_pelvis", "b_root", "b_heading", "g_d", "root_ori", "body_vel")
        }
        m = cmd.motion
        if cmd.shoe_contact is not None and m.grf_z_n is not None and m.grf_z_valid is not None:
            gkeys = ["fz_sq", "fz_pred", "fz_ref", "n_grf", "peak_fz"]
            if m.grf_xy_n is not None:
                gkeys.extend(("fx_sq", "fy_sq"))
            self.grf_acc: dict[str, torch.Tensor] | None = {k: torch.zeros(N, device=u.device) for k in gkeys}
        else:
            self.grf_acc = None
        self.touch = cmd.read_state(fresh_touch=True)[7].clone()
        self.warmup, self.calls, self.graph, self.wp_graph = warmup, 0, None, None

    def _step(self) -> None:
        r, u, cmd, mjwarp, StepCtx = self.r, self.u, self.cmd, self.mjwarp, self._StepCtx
        heads, m, sim = r.heads, cmd.motion, self.sim
        S = cmd.read_state(fresh_touch=True)[:7] + (self.touch.clone(),)
        f = cmd.f.clone()
        alive = ~self.done_eval
        ctx = StepCtx(S, f, self.a_last, self.a_prev)
        ctx.cache.update(cmd._shared_obs(S))
        obs = r.obs_policy.assemble(None, ctx)
        goal = r.obs_goal.assemble(None, ctx)
        if self.K == 1:
            policy = self.pols[0]
            if self.imp_states is not None and policy.raw_output:
                a, next_imp0 = r.map_action(
                    policy, obs, goal, S, f, imp_state=self.imp_states[0], return_imp_state=True
                )
                next_imps = [next_imp0]
            else:
                a = r.map_action(policy, obs, goal, S if policy.raw_output else None, f)
                next_imps = None
        else:
            actions, next_imps = [], ([] if self.imp_states is not None else None)
            for k, policy in enumerate(self.pols):
                w = slice(k * self.C, (k + 1) * self.C)
                state_k = tuple(v[w] for v in S) if policy.raw_output else None
                if self.imp_states is not None and policy.raw_output:
                    act_k, imp_k = r.map_action(
                        policy, obs[w], goal[w], state_k, f[w], imp_state=self.imp_states[k], return_imp_state=True
                    )
                    next_imps.append(imp_k)
                else:
                    act_k = r.map_action(policy, obs[w], goal[w], state_k, f[w])
                    if next_imps is not None:
                        next_imps.append(self.imp_states[k])
                actions.append(act_k)
            a = torch.cat(actions, dim=0)

        self.ctrl[:, self.ctrl_ids] = a
        if cmd.shoe_contact is not None or cmd.compliant_tendons is not None:
            if cmd.shoe_contact is not None:
                cmd.shoe_contact.begin_step()
            if cmd.compliant_tendons is not None:
                cmd.compliant_tendons.begin_step()
            dec = u.cfg.decimation
            for sub in range(dec):
                mjwarp.step1(sim.wp_model, sim.wp_data)
                if cmd.compliant_tendons is not None:
                    cmd.compliant_tendons.clear_qfrc()
                if cmd.shoe_contact is not None:
                    cmd.shoe_contact.apply(scoped=True, sync_kinematics=False, record_end_of_step=(sub == dec - 1))
                if cmd.compliant_tendons is not None:
                    cmd.compliant_tendons.apply(scoped=True, sync_tendons=False, clear_qfrc=False)
                mjwarp.step2(sim.wp_model, sim.wp_data)
                if r.guard_passive and cmd.shoe_contact is not None:
                    cmd.shoe_contact.finish_substep(scoped=True)
        else:
            for _ in range(u.cfg.decimation):
                mjwarp.step(sim.wp_model, sim.wp_data)
        u.episode_length_buf.add_(1)

        S1 = cmd.read_state(fresh_touch=True)
        valid = None
        if r.guard_passive:
            S1, valid = cmd.shoe_contact.clean_transition(S, S1)
        f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])
        tctx = StepCtx(S1, f1, a, self.a_last)
        tctx.cache.update(cmd._shared_transition(S1))
        if cmd.shoe_contact is not None:
            tctx.cache["grf_xyz"] = cmd.shoe_contact.step_force_xyz()
        terms = torch.stack(
            [torch.nan_to_num(r.reward_w[i] * fn(heads, tctx, **p), nan=0.0, posinf=0.0, neginf=0.0)
             for i, (fn, _, p) in enumerate(r.reward_terms)],
            -1,
        )
        if valid is not None:
            terms = torch.where(valid[:, None], terms, 0.0)
        rew = terms.sum(-1)
        fail = ~valid if valid is not None else torch.zeros_like(f, dtype=torch.bool)
        for fn, p in self.fail_terms:
            fail = fail | fn(heads, tctx, **p)
        trunc = torch.zeros_like(fail)
        for fn, p in self.time_outs:
            trunc = trunc | fn(u, **p)
        done = fail | trunc

        mjwarp.forward(sim.wp_model, sim.wp_data)
        cmd.f.add_(1)

        self.ret.add_(torch.where(alive, rew, 0.0))
        self.term_ret.add_(torch.where(alive[:, None], terms, 0.0))
        ok = (alive & ~done).float()
        f_post = torch.minimum(cmd.f, m.clip_end[self.env_clip_id])
        S_post = cmd.read_state(fresh_touch=True)
        post_ctx = StepCtx(S_post, f_post, a, self.a_last)
        errs = _track_errors(cmd, ctx=post_ctx, f=f_post)
        for k, e in errs.items():
            self.acc[k].add_(e * ok)
        self.n_ok.add_(ok)
        if self.grf_acc is not None:
            grf = _grf_step_errors(cmd, f=f_post)
            assert grf is not None
            ok_b = alive & ~done
            for k, v in grf.items():
                if k == "peak_fz":
                    self.grf_acc[k].copy_(torch.maximum(self.grf_acc[k], torch.where(ok_b, v, 0.0)))
                else:
                    self.grf_acc[k].add_(v * ok)

        self.failed.logical_or_(fail & alive)
        self.done_eval.logical_or_(done)

        # Device-side masked reset for finished worlds (leaves unfinished worlds untouched).
        self.reset_mask.copy_(done)
        mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        cmd.write_reference_state_masked(done, self.start_frames, self.start_bins, self.qpos, self.qvel, self.act)
        u.episode_length_buf.masked_fill_(done, 0)
        dm = done.unsqueeze(-1)
        self.a_prev.copy_(torch.where(dm, 0.0, self.a_last))
        self.a_last.copy_(torch.where(dm, 0.0, a))
        if self.imp_states is not None and next_imps is not None:
            done_mat = done.view(self.K, self.C)
            for k in range(self.K):
                self.imp_states[k].copy_(torch.where(done_mat[k].unsqueeze(-1), 0.0, next_imps[k]))
        mjwarp.forward(sim.wp_model, sim.wp_data)
        if cmd.compliant_tendons is not None:
            cmd.compliant_tendons.reset(done, masked=True, scoped=True, sync_tendons=False)
        fresh = cmd.read_state(fresh_touch=True)[7]
        self.touch.copy_(torch.where(done.any(), fresh, S1[7]))

    def _capture(self) -> None:
        import warp as wp

        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, capture_error_mode="thread_local"), wp.ScopedDevice(self.sim.wp_device):
            ws = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                wp.capture_begin(stream=ws, external=True)
                try:
                    self._step()
                finally:
                    self.wp_graph = wp.capture_end(stream=ws)
        torch.cuda.synchronize()

    @torch.no_grad()
    def step(self) -> None:
        import warp as wp

        self.calls += 1
        if self.calls <= self.warmup:
            with wp.ScopedDevice(self.sim.wp_device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
                self._step()
        else:
            if self.graph is None:
                self._capture()
            self.graph.replay()


@torch.no_grad()
def evaluate(env, runner, record: str | None = None, action_noise: float = 0.0, seed: int = 0,
             *, use_graph: bool = True) -> dict:
    u, cmd = env.unwrapped, runner.cmd
    m, C = cmd.motion, len(cmd.motion.names)
    ids = torch.arange(C, device=u.device)
    obs = TensorDict(u.reset(env_ids=ids)[0], batch_size=[C])
    eff_steps = _effective_clip_steps(u, cmd)
    q_adr = torch.cat((cmd._free_q, cmd.robot.indexing.joint_q_adr.long()))

    if _can_graph_eval(u, runner, action_noise, use_graph):
        pi = runner.deployed
        pi.eval()
        stepper = _GraphedEvalStepper(env, runner, [pi])
        max_steps = int(eff_steps.max().item()) + 4
        bufs: dict[str, torch.Tensor] | None = None
        if record:
            q_dim = int(q_adr.numel())
            n_act = int(cmd._act_adr.numel())
            bufs = {
                "qpos": torch.empty((max_steps, C, q_dim), dtype=u.sim.data.qpos.dtype, device=u.device),
                "f": torch.empty((max_steps, C), dtype=cmd.f.dtype, device=u.device),
                "alive": torch.empty((max_steps, C), dtype=torch.bool, device=u.device),
                "act": torch.empty((max_steps, C, n_act), dtype=u.sim.data.act.dtype, device=u.device),
            }
            if cmd.shoe_contact is not None:
                bufs["sim_grf_z_n"] = torch.empty((max_steps, C, 2), dtype=cmd.shoe_contact.touch.dtype, device=u.device)
            if cmd.compliant_tendons is not None:
                ct = cmd.compliant_tendons
                bufs["sim_v_fiber"] = torch.empty((max_steps, C, n_act), dtype=ct.step_v_fiber.dtype, device=u.device)
                bufs["sim_f_tendon"] = torch.empty((max_steps, C, n_act), dtype=ct.step_f_tendon.dtype, device=u.device)
                bufs["sim_l_m_norm"] = torch.empty((max_steps, C, n_act), dtype=ct.l_m_norm.dtype, device=u.device)
        t = 0
        check_every = 32
        while t < max_steps:
            if bufs is not None:
                qpos = u.sim.data.qpos[:, q_adr]
                bufs["qpos"][t].copy_(qpos)
                bufs["qpos"][t, :, :3].sub_(u.scene.env_origins)
                bufs["f"][t].copy_(cmd.f)
                bufs["alive"][t].copy_(~stepper.done_eval)
                bufs["act"][t].copy_(u.sim.data.act[:, cmd._act_adr])
                if "sim_grf_z_n" in bufs:
                    bufs["sim_grf_z_n"][t].copy_(cmd.shoe_contact.touch[:, ::2])
                if "sim_v_fiber" in bufs:
                    ct = cmd.compliant_tendons
                    bufs["sim_v_fiber"][t].copy_(ct.step_v_fiber)
                    bufs["sim_f_tendon"][t].copy_(ct.step_f_tendon)
                    bufs["sim_l_m_norm"][t].copy_(ct.l_m_norm)
            stepper.step()
            t += 1
            if (t % check_every == 0 or t == max_steps) and bool(stepper.done_eval.all()):
                break
        cmd._obs_ctx, cmd._ctx_step = None, -1
        cmd.touch_sensor._invalidate_cache()
        ret, term_ret, failed, acc, n_ok, grf_acc = (
            stepper.ret, stepper.term_ret, stepper.failed, stepper.acc, stepper.n_ok, stepper.grf_acc,
        )
        norm = ret / (eff_steps.float() * cmd.max_step_reward)
        errs = _metrics(acc, n_ok, m.names, grf_acc)
        comp = _reward_component_summary(term_ret, runner.reward_names, eff_steps, cmd.max_step_reward)
        res = {
            "norm_return": norm.mean().item(),
            "norm_return_framew": (ret.sum() / (eff_steps.sum() * cmd.max_step_reward)).item(),
            "n_failed": int(failed.sum().item()),
            "failed": [m.names[i] for i in failed.nonzero().flatten().tolist()],
            "per_clip": {m.names[i]: round(norm[i].item(), 4) for i in range(C)},
            **comp,
            **errs,
        }
        if record and bufs is not None:
            any_alive = bufs["alive"][:t].any(dim=1).nonzero(as_tuple=False).flatten()
            t_rec = int(any_alive[-1].item()) + 1 if len(any_alive) > 0 else 0
            ref_q, _ = cmd.kin.full_joint_state(m.q, m.qd)
            ref_quat = mat_to_quat(m.root_R @ cmd.kin.R_off.T)
            np.savez_compressed(
                record, names=np.array(m.names), **{k: v[:t_rec].cpu().numpy() for k, v in bufs.items()},
                ref_qpos=torch.cat((m.root_p, ref_quat, ref_q), -1).cpu().numpy(),
                clip_start=m.clip_start.cpu().numpy(), clip_len=m.clip_len.cpu().numpy(), fps=1.0 / u.step_dt,
            )
        return res

    policy = runner.get_inference_policy()
    gen = torch.Generator(device=u.device).manual_seed(seed)
    ret = torch.zeros(C, device=u.device)
    term_ret = torch.zeros((C, len(runner.reward_names)), device=u.device)
    done_eval = torch.zeros(C, dtype=torch.bool, device=u.device)
    failed = torch.zeros_like(done_eval)
    traj = {"qpos": [], "f": [], "alive": [], "act": []}
    if record and cmd.shoe_contact is not None:
        traj["sim_grf_z_n"] = []  # right, left; frames match the recorded poses
    if record and cmd.compliant_tendons is not None:
        traj["sim_v_fiber"] = []
        traj["sim_f_tendon"] = []
        traj["sim_l_m_norm"] = []
    acc, n_ok, grf_acc = None, torch.zeros(C, device=u.device), None
    while not bool(done_eval.all()):
        alive = ~done_eval
        if record:
            qpos = u.sim.data.qpos[:, q_adr].clone()
            qpos[:, :3] -= u.scene.env_origins
            # clone: cmd.f is updated in place and .cpu() aliases it on a CPU device
            traj["qpos"].append(qpos.cpu()), traj["f"].append(cmd.f.clone().cpu()), traj["alive"].append(alive.cpu())
            traj["act"].append(u.sim.data.act[:, cmd._act_adr].cpu())  # muscle activations, in the robot's actuator order
            if "sim_grf_z_n" in traj:
                traj["sim_grf_z_n"].append(cmd.shoe_contact.touch[:, ::2].cpu().clone())
            if "sim_v_fiber" in traj:
                traj["sim_v_fiber"].append(cmd.compliant_tendons.step_v_fiber.cpu().clone())
                traj["sim_f_tendon"].append(cmd.compliant_tendons.step_f_tendon.cpu().clone())
                traj["sim_l_m_norm"].append(cmd.compliant_tendons.l_m_norm.cpu().clone())
        a = policy(obs)
        if action_noise > 0:  # as the runner collects: noise on the excitations, clipped
            a = (a + action_noise * torch.randn(a.shape, generator=gen, device=a.device)).clamp(0.0, 1.0)
        obs, rew, dones, _ = env.step(a)
        ret += torch.where(alive, rew, 0.0)
        step_terms = u.reward_manager._step_reward * runner.reward_scale
        term_ret += torch.where(alive[:, None], step_terms, 0.0)
        ok = (alive & ~dones.bool()).float()  # states reached without a termination (the error metrics' frames)
        acc, n_ok, grf_acc = _accumulate_step(acc, n_ok, grf_acc, cmd, ok)
        failed |= u.reset_terminated & alive
        done_eval |= dones.bool()
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:  # finished clips restart but no longer count
            obs = TensorDict(u.reset(env_ids=reset_ids)[0], batch_size=[C])
    norm = ret / (eff_steps.float() * cmd.max_step_reward)
    errs = _metrics(acc, n_ok, m.names, grf_acc)
    comp = _reward_component_summary(term_ret, runner.reward_names, eff_steps, cmd.max_step_reward)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / (eff_steps.sum() * cmd.max_step_reward)).item(),
        "n_failed": int(failed.sum().item()),
        "failed": [m.names[i] for i in failed.nonzero().flatten().tolist()],
        "per_clip": {m.names[i]: round(norm[i].item(), 4) for i in range(C)},
        **comp,
        **errs,
    }
    if record:
        ref_q, _ = cmd.kin.full_joint_state(m.q, m.qd)
        ref_quat = mat_to_quat(m.root_R @ cmd.kin.R_off.T)
        np.savez_compressed(record, names=np.array(m.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_qpos=torch.cat((m.root_p, ref_quat, ref_q), -1).cpu().numpy(),
                            clip_start=m.clip_start.cpu().numpy(), clip_len=m.clip_len.cpu().numpy(), fps=1.0 / u.step_dt)  # fmt: skip
    return res


@torch.no_grad()
def evaluate_many(env, runner, policies: list, action_noise: float = 0.0, seed: int = 0,
                  *, use_graph: bool = True) -> list[dict]:
    """:func:`evaluate` of several policies at once, in an env built with ``copies >= len(policies)``: policy k drives
    worlds k C .. k C + C - 1, one per clip; worlds of unused copies follow the last policy and are ignored."""
    u, cmd = env.unwrapped, runner.cmd
    m, C = cmd.motion, len(cmd.motion.names)
    N = u.num_envs
    K = N // C
    assert N == K * C and 1 <= len(policies) <= K, (N, C, len(policies))
    pols = list(policies) + [policies[-1]] * (K - len(policies))
    obs = TensorDict(u.reset(env_ids=torch.arange(N, device=u.device))[0], batch_size=[N])
    eff_steps = _effective_clip_steps(u, cmd)

    if _can_graph_eval(u, runner, action_noise, use_graph):
        stepper = _GraphedEvalStepper(env, runner, policies)
        max_steps = int(eff_steps.max().item()) + 4
        t = 0
        while t < max_steps:
            stepper.step()
            t += 1
            if (t % 32 == 0 or t == max_steps) and bool(stepper.done_eval.all()):
                break
        cmd._obs_ctx, cmd._ctx_step = None, -1
        cmd.touch_sensor._invalidate_cache()
        ret, term_ret, failed, acc, n_ok, grf_acc = (
            stepper.ret, stepper.term_ret, stepper.failed, stepper.acc, stepper.n_ok, stepper.grf_acc,
        )
    else:
        gen = torch.Generator(device=u.device).manual_seed(seed)
        ret = torch.zeros(N, device=u.device)
        term_ret = torch.zeros((N, len(runner.reward_names)), device=u.device)
        done_eval = torch.zeros(N, dtype=torch.bool, device=u.device)
        failed = torch.zeros_like(done_eval)
        acc, n_ok, grf_acc = None, torch.zeros(N, device=u.device), None
        needs_state = any(p.raw_output for p in pols)
        imp_states = [torch.zeros(C, runner.imp_state_dim, device=u.device) for _ in pols] if runner.imp_state_dim else None
        while not bool(done_eval.all()):
            alive = ~done_eval
            S = cmd.read_state() if needs_state else ()
            actions = []
            for k, policy in enumerate(pols):
                worlds = slice(k * C, (k + 1) * C)
                state = tuple(value[worlds] for value in S) if policy.raw_output else None
                if imp_states is not None and policy.raw_output:
                    act_k, imp_states[k] = runner.map_action(
                        policy, obs["policy"][worlds], obs["goal"][worlds], state, cmd.f[worlds],
                        imp_state=imp_states[k], return_imp_state=True,
                    )
                else:
                    act_k = runner.map_action(policy, obs["policy"][worlds], obs["goal"][worlds], state, cmd.f[worlds])
                actions.append(act_k)
            a = torch.cat(actions)
            if action_noise > 0:
                a = (a + action_noise * torch.randn(a.shape, generator=gen, device=a.device)).clamp(0.0, 1.0)
            obs, rew, dones, _ = env.step(a)
            ret += torch.where(alive, rew, 0.0)
            step_terms = u.reward_manager._step_reward * runner.reward_scale
            term_ret += torch.where(alive[:, None], step_terms, 0.0)
            ok = (alive & ~dones.bool()).float()
            acc, n_ok, grf_acc = _accumulate_step(acc, n_ok, grf_acc, cmd, ok)
            failed |= u.reset_terminated & alive
            done_eval |= dones.bool()
            reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(reset_ids) > 0:  # finished clips restart but no longer count
                if imp_states is not None:
                    done_mat = dones.bool().view(K, C)
                    for k in range(K):
                        imp_states[k].masked_fill_(done_mat[k].unsqueeze(-1), 0.0)
                obs = TensorDict(u.reset(env_ids=reset_ids)[0], batch_size=[N])
    out = []
    for k in range(len(policies)):
        rk, fk = ret[k * C:(k + 1) * C], failed[k * C:(k + 1) * C]
        trk = term_ret[k * C:(k + 1) * C]
        gk = {key: val[k * C:(k + 1) * C] for key, val in grf_acc.items()} if grf_acc is not None else None
        errs = _metrics({key: a_[k * C:(k + 1) * C] for key, a_ in acc.items()}, n_ok[k * C:(k + 1) * C], m.names, gk)
        comp = _reward_component_summary(trk, runner.reward_names, eff_steps, cmd.max_step_reward)
        norm = rk / (eff_steps.float() * cmd.max_step_reward)
        out.append({
            "norm_return": norm.mean().item(),
            "norm_return_framew": (rk.sum() / (eff_steps.sum() * cmd.max_step_reward)).item(),
            "n_failed": int(fk.sum().item()),
            "failed": [m.names[i] for i in fk.nonzero().flatten().tolist()],
            "per_clip": {m.names[i]: round(norm[i].item(), 4) for i in range(C)},
            **comp,
            **errs,
        })  # fmt: skip
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="Mjlab-SuperMimic-Flat-MS-Human-700")
    ap.add_argument("--motion-file", required=True)
    ap.add_argument("--checkpoint", default=None, help="evaluate one checkpoint")
    ap.add_argument("--run-dir", default=None, help="evaluate every model_*.pt of a run, appending to eval.csv")
    ap.add_argument("--watch", action="store_true", help="keep polling --run-dir for new checkpoints")
    ap.add_argument("--record", default=None, help="save trajectories (npz) of --checkpoint")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--action-noise", type=float, default=0.0, help="exploration noise std on the excitations (training: 0.1)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the action noise")
    ap.add_argument("--batch", type=int, default=1, help="--run-dir: checkpoints evaluated at once (K x C worlds)")
    ap.add_argument("--csv", default="eval.csv", help="--run-dir: the results file in the run directory (another name re-evaluates every checkpoint)")
    ap.add_argument("--decimation", type=int, default=None, help="physics substeps per control step, as trained (--env.decimation)")
    ap.add_argument("--stride", type=int, default=None, help="goal frame spacing in control steps, as trained (--env.commands.motion.stride)")
    ap.add_argument("--shoe-calibration", type=Path, help="summary.json with the fitted Digital Shoe mounts")
    ap.add_argument("--subject-scale", type=Path, help="SubjectScale JSON path (defaults to --shoe-calibration or checkpoint)")
    ap.add_argument("--env-yaml", type=Path, default=None, help="Training params/env.yaml for reward weights (auto-detected from run dir)")
    ap.add_argument("--skip-before-min", type=float, default=0.0,
                    help="--run-dir: skip checkpoints saved before this many minutes of training (not written to eval.csv)")
    ap.add_argument("--no-graph", action="store_true", help="disable CUDA-graphed evaluation loop (run eager env.step)")
    args = ap.parse_args()
    assert args.checkpoint or args.run_dir, "pass --checkpoint or --run-dir"
    cal = json.loads(args.shoe_calibration.read_text(encoding="utf-8")) if args.shoe_calibration else None
    mount = cal["shoe_mount"] if cal else None
    scale_src: dict | Path | None = args.subject_scale or (cal.get("subject_scale") if cal else None)
    if scale_src is None and args.checkpoint:
        scale_src = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("subject_scale")
    elif scale_src is None and args.run_dir:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "model_*.pt")))
        if ckpts:
            scale_src = torch.load(ckpts[0], map_location="cpu", weights_only=False).get("subject_scale")
    env_yaml = args.env_yaml
    if env_yaml is None:
        run_root = Path(args.checkpoint).resolve().parent if args.checkpoint else Path(args.run_dir).resolve()
        candidate = run_root / "params" / "env.yaml"
        if candidate.is_file():
            env_yaml = candidate
    env, runner = build(args.task, args.motion_file, args.device, copies=1 if args.checkpoint else max(1, args.batch),
                        decimation=args.decimation, stride=args.stride, shoe_mount=mount, subject_scale=scale_src,
                        env_yaml=env_yaml)
    C = len(runner.motion.names)
    if args.checkpoint:
        runner.load(args.checkpoint, load_cfg={"actor": True})
        res = evaluate(env, runner, args.record, args.action_noise, args.seed, use_graph=not args.no_graph)
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_clip")}, indent=1))
        return
    out_csv = os.path.join(args.run_dir, args.csv)
    done = set()
    if os.path.exists(out_csv):  # an existing file keeps its columns (files written before the error columns, or fewer of them)
        lines = open(out_csv).read().strip().splitlines()
        done = {int(line.split(",")[0]) for line in lines[1:]}
        err_cols = lines[0].split(",")[len(CSV_HEAD.split(",")):]
    else:
        metric_keys = [*METRICS]
        if runner.cmd.shoe_contact is not None and runner.cmd.motion.grf_z_n is not None:
            metric_keys.extend(("fz_rmse_n", "fz_mean_err_n", "peak_fz_n"))
            if runner.cmd.motion.grf_xy_n is not None:
                metric_keys.extend(("fx_rmse_n", "fy_rmse_n"))
        err_cols = [*metric_keys, *(k + "_clip" for k in metric_keys)]
        open(out_csv, "w").write(",".join([CSV_HEAD, *err_cols]) + "\n")
    pending = []  # (iteration, path, checkpoint dict, policy): evaluated K at a time

    def flush():
        if not pending:
            return
        t0 = time.time()
        results = evaluate_many(env, runner, [p[3] for p in pending], action_noise=args.action_noise, seed=args.seed,
                                use_graph=not args.no_graph)
        for (it, c, ck, _), res in zip(pending, results, strict=True):
            line = (f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},"
                    f"{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}"
                    + "".join(f",{res[k]:.4f}" for k in err_cols)
                    + "\n")  # fmt: skip
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            grf_msg = f", Fz RMSE {res['fz_rmse_n']:.1f} N (peak {res['peak_fz_n']:.0f} N)" if "fz_rmse_n" in res else ""
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, "
                  f"failed {res['n_failed']}/{C}, joint RMSE {res['joint_rmse_deg']:.2f} deg (MAE {res['joint_mae_deg']:.2f}), body RMSE {res['body_rmse_cm']:.2f} cm, "
                  f"MPJPE {res['mpjpe_mm']:.1f} mm (global {res['g_mpjpe_mm']:.1f}){grf_msg} "
                  f"({(time.time() - t0) / len(pending):.0f}s, {len(pending)} at once)", flush=True)  # fmt: skip
            done.add(it)
        pending.clear()

    while True:
        for c in sorted(glob.glob(os.path.join(args.run_dir, "model_*.pt"))):
            it = int(os.path.basename(c)[6:-3])
            if it in done or any(p[0] == it for p in pending):
                continue
            ck = runner.load(c, load_cfg={"actor": True})
            if ck["wall_time"] / 60 < args.skip_before_min:
                print(f"[eval] it {it} ({ck['wall_time'] / 60:.1f} min): skipped (before {args.skip_before_min:g} min)", flush=True)
                done.add(it)
                continue
            pending.append((it, c, ck, copy.deepcopy(runner.deployed).eval()))
            if len(pending) == max(1, args.batch):
                flush()
        flush()  # a partial batch: what is there now
        if not args.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()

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
from muscle_supermimic.tasks.tracking.mdp.metabolics import BASAL_COEFF_W_KG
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
          subject_scale: dict | str | Path | None = None, env_yaml: str | Path | None = None,
          disable_compile: bool = False):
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
    if disable_compile:
        cmd.compile = False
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
    agent = load_rl_cfg(task)
    if disable_compile:
        agent.compile = False
    runner = load_runner_cls(task)(env, asdict(agent), device=device)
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


BIO_SIDE_NAMES = ("right", "left")
BIO_JOINT_NAMES = ("hip_flexion", "knee_angle", "ankle_angle", "mtp_angle")
BIO_COP_MIN_FZ_N = 50.0
BIO_SIGN_CONVENTION = {
    "sides": ["right", "left"],
    "joints": ["hip_flexion", "knee_angle", "ankle_angle", "mtp_angle"],
    "hip_flexion": "positive=flexion, negative=extension (matches V3D HipMomentNorm X)",
    "knee_angle": "positive=flexion, negative=extension (opposite to V3D KneeMomentNorm X extension moment; V3D signed=-KneeMomentNorm_X)",
    "ankle_angle": "positive=dorsiflexion, negative=plantarflexion (matches V3D AnkleMomentNorm X)",
    "mtp_angle": "MuJoCo generalized coordinate (negative=dorsiflexion/toe-up, positive=plantarflexion); P=tau*qd (+generation, -absorption); simulation-only",
    "ext_ankle_moment": "external ground wrench moment about ankle joint center projected onto ankle joint axis (+dorsiflexion, balanced by -plantarflexion internal moment)",
    "cop_foot_ap": "fore-aft CoP minus landmark (heel=calcn origin, ankle=ankle xanchor) along calcn foot-fixed +X heel-to-toe axis [m]",
    "fiber_power": "P_fiber_active = -F_CE * v_fiber (+concentric shortening, -eccentric lengthening); integrated synchronously per physics substep",
    "tendon_work": "dW = 0.5*(F_prev + F_curr)*(l_t_curr - l_t_prev); store=sum(max(dW,0))>=0, return=sum(max(-dW,0))>=0, net_delivered=return-store",
}


def _torch_rajagopal_fp(ln: torch.Tensor) -> torch.Tensor:
    """Rajagopal (2016) / Thelen (2003) passive fiber force-length curve matching compliant_tendon._fp_curve."""
    mid = (torch.exp((4.0 / 0.6) * (ln - 1.0).clamp(min=0.0, max=0.6)) - 1.0) / 53.598150033144236
    hi = 1.0 + 6.791038 * (ln - 1.6)
    return torch.where(ln <= 1.0, 0.0, torch.where(ln <= 1.6, mid, hi))


def _torch_pennation_cos(ln: torch.Tensor, sin_a0: torch.Tensor) -> torch.Tensor:
    """Constant-volume pennation cosine matching compliant_tendon._pennation_cos."""
    sin_a = (sin_a0 / ln.clamp(min=0.4)).clamp(max=0.90)
    return torch.sqrt((1.0 - sin_a * sin_a).clamp(min=0.01))


def _torch_tendon_energy(
    l_t: torch.Tensor,
    l_t_slack: torch.Tensor,
    f_max: torch.Tensor,
    eps0: float | torch.Tensor,
    beta: float,
    ln_inv_beta: float,
) -> torch.Tensor:
    """Exact analytical elastic strain energy U_t(l_t) = integral F_T(l) dl [J] matching compliant_tendon."""
    lts = l_t_slack.clamp(min=1.0e-4)
    eps = ((l_t - lts) / lts).clamp(min=0.0)
    k_exp = ln_inv_beta / eps0
    cap_arg = min(3.5, math.log1p(2.5 / beta))
    eps_cap = cap_arg / k_exp
    eps_exp = torch.minimum(eps, eps_cap) if torch.is_tensor(eps_cap) else eps.clamp(max=eps_cap)
    u_exp = f_max * lts * beta * ((torch.exp(k_exp * eps_exp) - 1.0) / k_exp - eps_exp)
    f_cap = f_max * min(beta * (math.exp(cap_arg) - 1.0), 2.5)
    u_lin = f_cap * lts * (eps - eps_cap).clamp(min=0.0)
    return u_exp + u_lin


def _coupled_knee_tables(cmd, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (sag_q_adr, sag_v_adr, knee_q_adr, knee_q0, knee_coupled_v_adr, knee_coupled_dpoly) for sagittal joints."""
    info = cmd.info
    idx = cmd.robot.indexing
    joint_names = list(cmd.robot.joint_names)
    q_adr_all = idx.joint_q_adr.long().cpu().numpy()
    v_adr_all = idx.joint_v_adr.long().cpu().numpy()
    sag_q = np.zeros((2, 4), dtype=np.int64)
    sag_v = np.zeros((2, 4), dtype=np.int64)
    for si, suf in enumerate(("r", "l")):
        for ji, base in enumerate(BIO_JOINT_NAMES):
            pos = joint_names.index(f"{base}_{suf}")
            sag_q[si, ji] = q_adr_all[pos]
            sag_v[si, ji] = v_adr_all[pos]

    m = info.m
    knee_coupled_v: list[list[int]] = [[], []]
    knee_coupled_dpoly: list[list[list[float]]] = [[], []]
    knee_jids = [m.joint(f"knee_angle_{suf}").id for suf in ("r", "l")]
    knee_q0 = [float(info.qpos0[m.jnt_qposadr[jid]]) for jid in knee_jids]
    for j1, (j2, c) in info.coupled.items():
        if j2 in knee_jids:
            si = knee_jids.index(j2)
            pos = joint_names.index(m.joint(j1).name)
            knee_coupled_v[si].append(int(v_adr_all[pos]))
            knee_coupled_dpoly[si].append([float(c[1]), 2.0 * float(c[2]), 3.0 * float(c[3]), 4.0 * float(c[4])])
    max_k = max(len(knee_coupled_v[0]), len(knee_coupled_v[1]), 1)
    kc_v = np.zeros((2, max_k), dtype=np.int64)
    kc_p = np.zeros((2, max_k, 4), dtype=np.float32)
    for si in range(2):
        for k, (v_i, dp) in enumerate(zip(knee_coupled_v[si], knee_coupled_dpoly[si], strict=True)):
            kc_v[si, k] = v_i
            kc_p[si, k] = dp
    return (
        torch.as_tensor(sag_q, dtype=torch.long, device=device),
        torch.as_tensor(sag_v, dtype=torch.long, device=device),
        torch.as_tensor(knee_q0, dtype=torch.float32, device=device),
        torch.as_tensor(kc_v, dtype=torch.long, device=device),
        torch.as_tensor(kc_p, dtype=torch.float32, device=device),
    )


class _BiomechanicsStepAccumulator:
    """CUDA-graph-safe per-substep accumulator for v44.1 joint-work, CoP, and tendon traces."""

    def __init__(self, u, cmd):
        import warp as wp

        self.u, self.cmd, self.sim = u, cmd, u.sim
        self.device = u.device
        self.N = int(u.num_envs)
        self.dec = int(u.cfg.decimation)
        self.dt = float(u.physics_dt)
        self.inv_dec = 1.0 / max(self.dec, 1)
        self.wp = wp

        d = u.sim.wp_data
        self.qpos = wp.to_torch(d.qpos)
        self.qvel = wp.to_torch(d.qvel)
        self.qacc = wp.to_torch(d.qacc)
        self.qfrc_passive = wp.to_torch(d.qfrc_passive)
        self.qfrc_actuator = wp.to_torch(d.qfrc_actuator)
        self.qfrc_applied = wp.to_torch(d.qfrc_applied)
        self.qfrc_constraint = wp.to_torch(d.qfrc_constraint)
        self.xfrc_applied = wp.to_torch(d.xfrc_applied)
        self.xpos = wp.to_torch(d.xpos)
        self.xmat = wp.to_torch(d.xmat)
        self.xipos = wp.to_torch(d.xipos)
        self.xanchor = wp.to_torch(d.xanchor)
        self.xaxis = wp.to_torch(d.xaxis)
        self.ten_length = wp.to_torch(d.ten_length)
        self.ten_velocity = wp.to_torch(d.ten_velocity)
        self.actuator_force = wp.to_torch(d.actuator_force)
        self.env_origins = u.scene.env_origins

        idx = cmd.robot.indexing
        self.q_adr = torch.cat((cmd._free_q, idx.joint_q_adr.long()))
        self.v_adr = torch.cat((cmd._free_v, idx.joint_v_adr.long()))
        self.ctrl_ids = idx.ctrl_ids.long()
        self.M = int(self.ctrl_ids.numel())
        self.nq = int(self.q_adr.numel())
        self.nv = int(self.v_adr.numel())

        self.sag_q_adr, self.sag_v_adr, self.knee_q0, self.kc_v_adr, self.kc_dpoly = _coupled_knee_tables(cmd, self.device)
        body_names = list(cmd.robot.body_names)
        joint_names = list(cmd.robot.joint_names)
        self.calcn_ids = torch.tensor(
            [int(idx.body_ids[body_names.index(f"calcn_{s}")]) for s in ("r", "l")],
            dtype=torch.long,
            device=self.device,
        )
        self.ankle_jids = torch.tensor(
            [int(idx.joint_ids[joint_names.index(f"ankle_angle_{s}")]) for s in ("r", "l")],
            dtype=torch.long,
            device=self.device,
        )

        # MTP human passive spring parameters per env and side (from ShoeContact when moving toes are enabled).
        self.mtp_human_k = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.mtp_human_ref = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.mtp_q0 = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        if cmd.shoe_contact is not None:
            for g in cmd.shoe_contact._groups:
                for si, toe in enumerate(g.moving_toes):
                    if toe is not None:
                        self.mtp_human_k[g.envs_t, si] = float(toe.surface.human_spring)
                        self.mtp_human_ref[g.envs_t, si] = float(toe.surface.human_springref)
                        self.mtp_q0[g.envs_t, si] = float(toe.surface.q0)

        # Tendon parameters (for synchronous substep active fiber + tendon work).
        self.ct = cmd.compliant_tendons
        if self.ct is not None:
            self.trn_ids = wp.to_torch(self.ct.trn_id_wp).long()
            self.f_max = wp.to_torch(self.ct.f_max_wp)
            self.l_opt = wp.to_torch(self.ct.l_opt_wp)
            self.l_t_slack = wp.to_torch(self.ct.l_t_slack_wp)
            self.sin_a0 = wp.to_torch(self.ct.sin_alpha0_wp)
            eps0_vec_wp = getattr(self.ct, "eps0_vec_wp", None)
            self.eps0_param: float | torch.Tensor = wp.to_torch(eps0_vec_wp) if eps0_vec_wp is not None else self.ct.eps0
        else:
            trn_np = np.asarray(u.sim.mj_model.actuator_trnid[self.ctrl_ids.cpu().numpy(), 0], dtype=np.int64)
            self.trn_ids = torch.as_tensor(trn_np, dtype=torch.long, device=self.device)
            self.f_max = self.l_opt = self.l_t_slack = self.sin_a0 = None
            self.eps0_param = 0.049

        # Pre-allocated scratch tensors (zero dynamic allocations -> CUDA-graph safe).
        dev = self.device
        N, M = self.N, self.M
        self._qpos_pre = torch.zeros_like(self.qpos)
        self._qvel_pre = torch.zeros_like(self.qvel)
        self._qfrc_shoe = torch.zeros_like(self.qfrc_applied)
        self._qfrc_muscle = torch.zeros_like(self.qfrc_applied)
        self._lm_pre = torch.ones((N, M), dtype=torch.float32, device=dev)
        self._prev_step_vf = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self._f_t_curr = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self._l_t_prev = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self._f_t_prev = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self._has_prev_t = torch.zeros((N, 1), dtype=torch.bool, device=dev)
        self._pc_sub = torch.zeros((N, 2, 2), dtype=torch.float32, device=dev)
        self._nf_sub = torch.zeros((N, 2), dtype=torch.float32, device=dev)

        # Per-control-step accumulators.
        self.q_sag = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.qd_sag = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_net = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_muscle = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_passive = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_constraint = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_mtp_ground = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.power_net = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.work_pos = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.work_neg = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.work_muscle_pos = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.work_muscle_neg = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)

        self.grf_xyz = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.grf_torque_orig = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.grf_torque_com = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.pc_num = torch.zeros((N, 2, 2), dtype=torch.float32, device=dev)
        self.pc_den = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.heel_pos = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.ankle_pos = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.ankle_axis = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.foot_rot = torch.zeros((N, 2, 3, 3), dtype=torch.float32, device=dev)
        self.ext_ankle_mom_full = torch.zeros((N, 2), dtype=torch.float32, device=dev)

        self.fiber_force_active = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.fiber_vel = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.fiber_lm = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.fiber_work_pos = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.fiber_work_neg = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_force = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_len_mean = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_len_last = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_store = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_return = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.tendon_energy_last = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.mtu_work_pos = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.mtu_work_neg = torch.zeros((N, M), dtype=torch.float32, device=dev)

        # Last-substep snapshot for exact post-hoc MuJoCo inverse-dynamics balance verification.
        self.qpos_last = torch.zeros((N, self.nq), dtype=torch.float32, device=dev)
        self.qvel_last = torch.zeros((N, self.nv), dtype=torch.float32, device=dev)
        self.qacc_last = torch.zeros((N, self.nv), dtype=torch.float32, device=dev)
        self.xfrc_last = torch.zeros((N, 2, 6), dtype=torch.float32, device=dev)
        self.tau_net_last = torch.zeros((N, 2, 4), dtype=torch.float32, device=dev)
        self.tau_mtp_ground_last = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.step_invalid = torch.zeros((N,), dtype=torch.bool, device=dev)

        # Derived step outputs (populated by finalize_step).
        self.cop_world_xy = torch.zeros((N, 2, 2), dtype=torch.float32, device=dev)
        self.cop_valid = torch.zeros((N, 2), dtype=torch.bool, device=dev)
        self.pc_world_xy = torch.zeros((N, 2, 2), dtype=torch.float32, device=dev)
        self.cop_foot_heel_ap = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.cop_foot_ankle_ap = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.ext_ankle_mom_pc = torch.zeros((N, 2), dtype=torch.float32, device=dev)

    def reset_envs(self, mask: torch.Tensor) -> None:
        """Clear previous-substep tendon history for reset environments."""
        self._has_prev_t.masked_fill_(mask.unsqueeze(-1), False)

    def begin_step(self) -> None:
        for t in (
            self.q_sag, self.qd_sag, self.tau_net, self.tau_muscle, self.tau_passive, self.tau_constraint,
            self.tau_mtp_ground, self.power_net, self.work_pos, self.work_neg,
            self.work_muscle_pos, self.work_muscle_neg,
            self.grf_xyz, self.grf_torque_orig, self.grf_torque_com, self.pc_num, self.pc_den,
            self.heel_pos, self.ankle_pos, self.ankle_axis, self.ext_ankle_mom_full,
            self.fiber_force_active, self.fiber_vel, self.fiber_lm, self.fiber_work_pos, self.fiber_work_neg,
            self.tendon_force, self.tendon_len_mean, self.tendon_store, self.tendon_return,
            self.mtu_work_pos, self.mtu_work_neg,
        ):
            t.zero_()
        self.step_invalid.zero_()

    def _project_sagittal(self, qfrc: torch.Tensor, d_poly: torch.Tensor) -> torch.Tensor:
        tau = qfrc[:, self.sag_v_adr].clone()
        kc = qfrc[:, self.kc_v_adr]
        tau[:, :, 1].add_((d_poly * kc).sum(dim=-1))
        return tau

    def before_tendon_apply(self) -> None:
        self._qpos_pre.copy_(self.qpos)
        self._qvel_pre.copy_(self.qvel)
        self._qfrc_shoe.copy_(self.qfrc_applied)
        if self.ct is not None:
            self._lm_pre.copy_(self.ct.l_m_norm)
            self._prev_step_vf.copy_(self.ct.step_v_fiber)

    def after_tendon_apply(self) -> None:
        self._qfrc_muscle.copy_(self.qfrc_applied).sub_(self._qfrc_shoe)
        origin = self.env_origins[:, None, :]  # (N, 1, 3)

        # Ground contact wrench & landmarks at current substep.
        w_foot = self.xfrc_applied[:, self.calcn_ids, :]  # (N, 2, 6): force, torque about xipos
        f_w = w_foot[..., :3]
        t_com = w_foot[..., 3:6]
        p_com = self.xipos[:, self.calcn_ids, :] - origin
        p_heel = self.xpos[:, self.calcn_ids, :] - origin
        p_ank = self.xanchor[:, self.ankle_jids, :] - origin
        ax_ank = self.xaxis[:, self.ankle_jids, :]
        t_orig = t_com + torch.cross(p_com, f_w, dim=-1)
        m_ext_ank = (t_com + torch.cross(p_com - p_ank, f_w, dim=-1)) * ax_ank

        inv_dec = self.inv_dec
        self.grf_xyz.add_(f_w * inv_dec)
        self.grf_torque_orig.add_(t_orig * inv_dec)
        self.grf_torque_com.add_(t_com * inv_dec)
        self.heel_pos.add_(p_heel * inv_dec)
        self.ankle_pos.add_(p_ank * inv_dec)
        self.ankle_axis.add_(ax_ank * inv_dec)
        self.ext_ankle_mom_full.add_(m_ext_ank.sum(dim=-1) * inv_dec)
        self.foot_rot.copy_(self.xmat[:, self.calcn_ids, :, :])

        if self.cmd.shoe_contact is not None:
            self._pc_sub.zero_()
            self._nf_sub.zero_()
            for g in self.cmd.shoe_contact._groups:
                for si, (_, bed, _, normal) in enumerate(g.feet):
                    pc_g = self.wp.to_torch(bed.bed.pressure_center).view(g.nworld, 2)
                    if g.slice is not None:
                        self._pc_sub[g.slice, si].copy_(pc_g)
                        self._nf_sub[g.slice, si].copy_(normal)
                    else:
                        self._pc_sub[:, si].index_copy_(0, g.envs_t, pc_g)
                        self._nf_sub[:, si].index_copy_(0, g.envs_t, normal)
            pc_local = self._pc_sub - self.env_origins[:, None, :2]
            nf_pos = self._nf_sub.clamp(min=0.0)
            self.pc_num.add_(pc_local * nf_pos.unsqueeze(-1))
            self.pc_den.add_(nf_pos)
            self.step_invalid.logical_or_(self.cmd.shoe_contact.invalid)

        # Synchronous substep compliant fiber & tendon mechanics.
        f_t = (-self.actuator_force[:, self.ctrl_ids]).clamp(min=0.0)
        self._f_t_curr.copy_(f_t)
        if self.ct is not None:
            lm = self._lm_pre
            v_fib = (self.ct.step_v_fiber - self._prev_step_vf) * float(self.dec)
            cos_a = _torch_pennation_cos(lm, self.sin_a0)
            fp = _torch_rajagopal_fp(lm)
            f_ce = (f_t / cos_a - self.f_max * fp).clamp(min=0.0)
            p_fib = -f_ce * v_fib
            self.fiber_force_active.add_(f_ce * inv_dec)
            self.fiber_vel.add_(v_fib * inv_dec)
            self.fiber_lm.add_(lm * inv_dec)
            self.fiber_work_pos.add_(p_fib.clamp(min=0.0) * self.dt)
            self.fiber_work_neg.add_(p_fib.clamp(max=0.0) * self.dt)

            l_mtu = self.ten_length[:, self.trn_ids]
            l_t = l_mtu - lm * self.l_opt * cos_a
            self.tendon_force.add_(f_t * inv_dec)
            self.tendon_len_mean.add_(l_t * inv_dec)
            self.tendon_len_last.copy_(l_t)
            dw_t = torch.where(
                self._has_prev_t,
                0.5 * (self._f_t_prev + f_t) * (l_t - self._l_t_prev),
                0.0,
            )
            self.tendon_store.add_(dw_t.clamp(min=0.0))
            self.tendon_return.add_((-dw_t).clamp(min=0.0))
            self._l_t_prev.copy_(l_t)
            self._f_t_prev.copy_(f_t)
            self._has_prev_t.fill_(True)
            self.tendon_energy_last.copy_(
                _torch_tendon_energy(l_t, self.l_t_slack, self.f_max, self.eps0_param, self.ct.beta, self.ct.ln_inv_beta)
            )

    def after_step2(self, *, is_last: bool) -> None:
        # Synchronized coupled-knee projection at pre-integration (qpos_pre, qvel_pre).
        q_sag = self._qpos_pre[:, self.sag_q_adr]
        qd_sag = self._qvel_pre[:, self.sag_v_adr]
        dq_k = q_sag[:, :, 1] - self.knee_q0[None, :]  # (N, 2)
        p = self.kc_dpoly  # (2, K, 4)
        dq_k3 = dq_k.unsqueeze(-1)
        d_poly = p[..., 0] + dq_k3 * (p[..., 1] + dq_k3 * (p[..., 2] + dq_k3 * p[..., 3]))

        tau_m = self._project_sagittal(self.qfrc_actuator + self._qfrc_muscle, d_poly)
        tau_p = self._project_sagittal(self.qfrc_passive, d_poly)
        tau_c = self._project_sagittal(self.qfrc_constraint, d_poly)

        # On MTP, add human passive spring (stored in qfrc_shoe) into internal passive torque;
        # keep external ground + cradle toe torque separated in tau_mtp_ground.
        mtp_angle = q_sag[:, :, 3] - self.mtp_q0
        tau_human_mtp = -self.mtp_human_k * (mtp_angle - self.mtp_human_ref)
        tau_p[:, :, 3].add_(tau_human_mtp)
        tau_shoe_mtp = self._qfrc_shoe[:, self.sag_v_adr[:, 3]]
        tau_mtp_gnd = tau_shoe_mtp - tau_human_mtp
        tau_n = tau_m + tau_p + tau_c

        p_net = tau_n * qd_sag
        p_musc = tau_m * qd_sag
        inv_dec = self.inv_dec
        self.q_sag.add_(q_sag * inv_dec)
        self.qd_sag.add_(qd_sag * inv_dec)
        self.tau_net.add_(tau_n * inv_dec)
        self.tau_muscle.add_(tau_m * inv_dec)
        self.tau_passive.add_(tau_p * inv_dec)
        self.tau_constraint.add_(tau_c * inv_dec)
        self.tau_mtp_ground.add_(tau_mtp_gnd * inv_dec)
        self.power_net.add_(p_net * inv_dec)
        self.work_pos.add_(p_net.clamp(min=0.0) * self.dt)
        self.work_neg.add_(p_net.clamp(max=0.0) * self.dt)
        self.work_muscle_pos.add_(p_musc.clamp(min=0.0) * self.dt)
        self.work_muscle_neg.add_(p_musc.clamp(max=0.0) * self.dt)

        # Synchronous substep MTU power from ten_velocity computed in step1/step2.
        if self.ct is None:
            f_t_rigid = (-self.actuator_force[:, self.ctrl_ids]).clamp(min=0.0)
            self._f_t_curr.copy_(f_t_rigid)
            self.tendon_force.add_(f_t_rigid * inv_dec)
        v_mtu = self.ten_velocity[:, self.trn_ids]
        p_mtu = -self._f_t_curr * v_mtu
        self.mtu_work_pos.add_(p_mtu.clamp(min=0.0) * self.dt)
        self.mtu_work_neg.add_(p_mtu.clamp(max=0.0) * self.dt)

        if is_last:
            qp = self._qpos_pre[:, self.q_adr]
            self.qpos_last.copy_(qp)
            self.qpos_last[:, :3].sub_(self.env_origins)
            self.qvel_last.copy_(self._qvel_pre[:, self.v_adr])
            self.qacc_last.copy_(self.qacc[:, self.v_adr])
            self.xfrc_last.copy_(self.xfrc_applied[:, self.calcn_ids, :])
            self.tau_net_last.copy_(tau_n)
            self.tau_mtp_ground_last.copy_(tau_mtp_gnd)

    def finalize_step(self) -> None:
        """Derive step-summed full-wrench CoP, foot-fixed projections, and pressure-center comparison."""
        fz = self.grf_xyz[..., 2]
        valid_fz = (fz >= BIO_COP_MIN_FZ_N) & (~self.step_invalid.unsqueeze(-1))
        safe_fz = fz.clamp(min=BIO_COP_MIN_FZ_N)
        cop_x = -self.grf_torque_orig[..., 1] / safe_fz
        cop_y = self.grf_torque_orig[..., 0] / safe_fz
        cop_xy = torch.stack((cop_x, cop_y), dim=-1)
        finite_cop = torch.isfinite(cop_xy).all(dim=-1)
        cop_ok = valid_fz & finite_cop
        nan = float("nan")
        self.cop_valid.copy_(cop_ok)
        self.cop_world_xy.copy_(torch.where(cop_ok.unsqueeze(-1), cop_xy, nan))

        # Foot-fixed fore-aft axis: calcn local +X in world frame (first column of xmat).
        e_ap = self.foot_rot[..., :, 0]
        e_ap = e_ap / e_ap.norm(dim=-1, keepdim=True).clamp(min=1.0e-8)
        cop_3d = torch.cat((cop_xy, torch.zeros_like(cop_x).unsqueeze(-1)), dim=-1)
        heel_ap = ((cop_3d - self.heel_pos) * e_ap).sum(dim=-1)
        ankle_ap = ((cop_3d - self.ankle_pos) * e_ap).sum(dim=-1)
        self.cop_foot_heel_ap.copy_(torch.where(cop_ok, heel_ap, nan))
        self.cop_foot_ankle_ap.copy_(torch.where(cop_ok, ankle_ap, nan))

        # Force-weighted step pressure center & pressure-center-reconstructed external ankle moment.
        pc_ok = (self.pc_den >= BIO_COP_MIN_FZ_N) & (~self.step_invalid.unsqueeze(-1))
        pc_xy = self.pc_num / self.pc_den.clamp(min=BIO_COP_MIN_FZ_N).unsqueeze(-1)
        self.pc_world_xy.copy_(torch.where(pc_ok.unsqueeze(-1), pc_xy, nan))
        pc_3d = torch.cat((pc_xy, torch.zeros_like(pc_xy[..., :1])), dim=-1)
        ax_norm = self.ankle_axis / self.ankle_axis.norm(dim=-1, keepdim=True).clamp(min=1.0e-8)
        m_pc = (torch.cross(pc_3d - self.ankle_pos, self.grf_xyz, dim=-1) * ax_norm).sum(dim=-1)
        self.ext_ankle_mom_pc.copy_(torch.where(pc_ok, m_pc, 0.0))

    def step_tensors(self) -> dict[str, torch.Tensor]:
        """Mapping of NPZ key -> per-step tensor (shape (N, ...)) ready to copy into trace buffers."""
        return {
            "bio_q_sag_rad": self.q_sag,
            "bio_qd_sag_rad_s": self.qd_sag,
            "bio_tau_net_nm": self.tau_net,
            "bio_tau_muscle_nm": self.tau_muscle,
            "bio_tau_passive_nm": self.tau_passive,
            "bio_tau_constraint_nm": self.tau_constraint,
            "bio_tau_mtp_ground_nm": self.tau_mtp_ground,
            "bio_power_net_w": self.power_net,
            "bio_work_pos_j": self.work_pos,
            "bio_work_neg_j": self.work_neg,
            "bio_work_muscle_pos_j": self.work_muscle_pos,
            "bio_work_muscle_neg_j": self.work_muscle_neg,
            "bio_grf_xyz_n": self.grf_xyz,
            "bio_grf_torque_origin_nm": self.grf_torque_orig,
            "bio_grf_torque_com_nm": self.grf_torque_com,
            "bio_cop_world_xy_m": self.cop_world_xy,
            "bio_cop_valid": self.cop_valid,
            "bio_pc_world_xy_m": self.pc_world_xy,
            "bio_heel_pos_w_m": self.heel_pos,
            "bio_ankle_pos_w_m": self.ankle_pos,
            "bio_ankle_axis_w": self.ankle_axis,
            "bio_foot_rot_w": self.foot_rot,
            "bio_cop_foot_heel_ap_m": self.cop_foot_heel_ap,
            "bio_cop_foot_ankle_ap_m": self.cop_foot_ankle_ap,
            "bio_ext_ankle_moment_full_nm": self.ext_ankle_mom_full,
            "bio_ext_ankle_moment_pc_nm": self.ext_ankle_mom_pc,
            "bio_fiber_force_active_n": self.fiber_force_active,
            "bio_fiber_vel_mps": self.fiber_vel,
            "bio_fiber_l_m_norm": self.fiber_lm,
            "bio_fiber_work_pos_j": self.fiber_work_pos,
            "bio_fiber_work_neg_j": self.fiber_work_neg,
            "bio_tendon_force_n": self.tendon_force,
            "bio_tendon_len_mean_m": self.tendon_len_mean,
            "bio_tendon_len_m": self.tendon_len_last,
            "bio_tendon_store_j": self.tendon_store,
            "bio_tendon_return_j": self.tendon_return,
            "bio_tendon_energy_j": self.tendon_energy_last,
            "bio_mtu_work_pos_j": self.mtu_work_pos,
            "bio_mtu_work_neg_j": self.mtu_work_neg,
            "bio_qpos_last": self.qpos_last,
            "bio_qvel_last": self.qvel_last,
            "bio_qacc_last": self.qacc_last,
            "bio_xfrc_last": self.xfrc_last,
            "bio_tau_net_last": self.tau_net_last,
            "bio_tau_mtp_ground_last": self.tau_mtp_ground_last,
            "bio_step_invalid": self.step_invalid,
        }


def _bio_metadata(u, cmd, n_steps: int) -> dict[str, np.ndarray]:
    """Static biomechanics metadata written alongside bio_* traces."""
    human_mass = float(cmd.info.m.body_mass.sum())
    total_mass = float(u.sim.model.body_mass[0].sum().item()) if u.sim.model.body_mass.ndim > 1 else float(u.sim.mj_model.body_mass.sum())
    idx = cmd.robot.indexing
    bnames = list(cmd.robot.body_names)
    calcn_ids = [int(idx.body_ids[bnames.index(f"calcn_{s}")]) for s in ("r", "l")]
    C = len(cmd.motion.names)

    def _body_field(name: str) -> np.ndarray:
        t = getattr(u.sim.model, name)
        if t.ndim > getattr(u.sim.mj_model, name).ndim:
            return t[:C, calcn_ids].detach().cpu().numpy()
        return np.broadcast_to(t[calcn_ids].detach().cpu().numpy()[None, ...], (C, 2, *t.shape[1:])).copy()

    return {
        "bio_time_s": (np.arange(n_steps, dtype=np.float64) + 0.5) * float(u.step_dt),
        "bio_side_names": np.array(BIO_SIDE_NAMES),
        "bio_joint_names": np.array(BIO_JOINT_NAMES),
        "bio_muscle_names": np.array(cmd.info.muscle_names),
        "bio_sim_dt": np.array(float(u.physics_dt), dtype=np.float64),
        "bio_step_dt": np.array(float(u.step_dt), dtype=np.float64),
        "bio_decimation": np.array(int(u.cfg.decimation), dtype=np.int64),
        "bio_body_mass_kg": np.array(human_mass, dtype=np.float64),
        "bio_total_mass_with_shoes_kg": np.array(total_mass, dtype=np.float64),
        "bio_calcn_body_mass": _body_field("body_mass"),
        "bio_calcn_body_ipos": _body_field("body_ipos"),
        "bio_calcn_body_inertia": _body_field("body_inertia"),
        "bio_calcn_body_iquat": _body_field("body_iquat"),
        "bio_sign_convention": np.array(json.dumps(BIO_SIGN_CONVENTION)),
    }


def verify_inverse_dynamics_balance(
    model,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
    xfrc_calcn: np.ndarray,
    tau_net: np.ndarray,
    tau_mtp_ground: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Independent CPU MuJoCo inverse-dynamics check for coupled-knee equivalent internal net moments.

    Validates ``G^T (M(q) qacc + qfrc_bias - J_ext^T xfrc)`` against recorded ``tau_net`` (plus
    ``tau_mtp_ground`` on the MTP joint, since external toe contact torque acts through ``qfrc_applied``).
    Accepts either single-frame arrays or batched ``(T, ...)`` arrays.
    """
    import mujoco
    from muscle_supermimic.assets.robots.model_info import ModelInfo

    single = qpos.ndim == 1
    qp_b = np.atleast_2d(np.asarray(qpos, dtype=np.float64))
    qv_b = np.atleast_2d(np.asarray(qvel, dtype=np.float64))
    qa_b = np.atleast_2d(np.asarray(qacc, dtype=np.float64))
    xf_b = np.asarray(xfrc_calcn, dtype=np.float64)
    if xf_b.ndim == 2:
        xf_b = xf_b[None, ...]
    tn_b = np.asarray(tau_net, dtype=np.float64)
    if tn_b.ndim == 2:
        tn_b = tn_b[None, ...]
    tg_b = None if tau_mtp_ground is None else np.atleast_2d(np.asarray(tau_mtp_ground, dtype=np.float64))

    info = ModelInfo(model)
    d = mujoco.MjData(model)
    calcn_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{s}") for s in ("r", "l")]
    sag_v = np.array(
        [[model.jnt_dofadr[model.joint(f"{jn}_{s}").id] for jn in BIO_JOINT_NAMES] for s in ("r", "l")],
        dtype=np.int64,
    )
    knee_jids = [model.joint(f"knee_angle_{s}").id for s in ("r", "l")]
    knee_qadr = [int(model.jnt_qposadr[jid]) for jid in knee_jids]
    knee_q0 = [float(info.qpos0[qa]) for qa in knee_qadr]
    coupled_by_side: list[list[tuple[int, np.ndarray]]] = [[], []]
    for j1, (j2, c) in info.coupled.items():
        if j2 in knee_jids:
            coupled_by_side[knee_jids.index(j2)].append((int(model.jnt_dofadr[j1]), c))

    T = qp_b.shape[0]
    tau_id = np.zeros((T, 2, 4), dtype=np.float64)
    tau_rec = tn_b.copy()
    if tg_b is not None:
        tau_rec[:, :, 3] += tg_b

    mqacc = np.zeros(model.nv, dtype=np.float64)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    for t in range(T):
        d.qpos[:] = qp_b[t]
        d.qvel[:] = qv_b[t]
        d.qacc[:] = qa_b[t]
        d.xfrc_applied[:] = 0.0
        for si, bid in enumerate(calcn_ids):
            d.xfrc_applied[bid] = xf_b[t, si]
        mujoco.mj_forward(model, d)
        d.qacc[:] = qa_b[t]
        mujoco.mj_mulM(model, d, mqacc, d.qacc)
        qfrc_xfrc = np.zeros(model.nv, dtype=np.float64)
        for si, bid in enumerate(calcn_ids):
            w = xf_b[t, si]
            if np.any(w != 0.0):
                mujoco.mj_jacBodyCom(model, d, jacp, jacr, bid)
                qfrc_xfrc += jacp.T @ w[:3] + jacr.T @ w[3:]
        qfrc_id = mqacc + d.qfrc_bias - qfrc_xfrc
        for si in range(2):
            for ji in range(4):
                tau_id[t, si, ji] = qfrc_id[sag_v[si, ji]]
            dq = qp_b[t, knee_qadr[si]] - knee_q0[si]
            for v_c, c in coupled_by_side[si]:
                g_c = c[1] + dq * (2.0 * c[2] + dq * (3.0 * c[3] + dq * 4.0 * c[4]))
                tau_id[t, si, 1] += g_c * qfrc_id[v_c]

    residual = tau_rec - tau_id
    if single:
        return {"tau_id_nm": tau_id[0], "tau_recorded_nm": tau_rec[0], "residual_nm": residual[0]}
    return {
        "tau_id_nm": tau_id,
        "tau_recorded_nm": tau_rec,
        "residual_nm": residual,
        "max_abs_residual_nm": np.max(np.abs(residual), axis=0),
        "rms_residual_nm": np.sqrt(np.mean(residual**2, axis=0)),
    }


DEFAULT_ANKLE_CORRIDOR_TOL_DEG = 4.0


class _AnkleControlStepAccumulator:
    """CUDA-graph-safe per-step bilateral ankle control & corridor trace accumulator (v44.2C)."""

    def __init__(self, u, runner, bio_acc: _BiomechanicsStepAccumulator | None = None):
        import warp as wp

        cmd = runner.cmd
        self.u, self.runner, self.cmd, self.bio_acc = u, runner, cmd, bio_acc
        self.imp = getattr(runner, "impedance", None)
        self.device = u.device
        self.N = int(u.num_envs)
        self.dec = int(u.cfg.decimation)
        self.dt = float(u.physics_dt)
        self.step_dt = float(u.step_dt)
        self.inv_dec = 1.0 / max(self.dec, 1)
        self.wp = wp

        indep_names = list(cmd.info.indep_names)
        self.ankle_indep_idx = torch.tensor(
            [indep_names.index("ankle_angle_r"), indep_names.index("ankle_angle_l")],
            dtype=torch.long,
            device=self.device,
        )

        # Resolve v43_corridor joint tolerance from mimic_qpos reward if configured, else 4.0 deg.
        q_tol_rad = 0.0
        rew_cfg = u.cfg.rewards.get("mimic_qpos")
        if rew_cfg is not None and isinstance(rew_cfg.params, dict):
            q_tol_rad = float(rew_cfg.params.get("q_tol_rad", 0.0) or 0.0)
        if q_tol_rad > 0.0:
            self.corridor_tol_rad = q_tol_rad
            self.corridor_tol_source = "env_reward"
        else:
            self.corridor_tol_rad = math.radians(DEFAULT_ANKLE_CORRIDOR_TOL_DEG)
            self.corridor_tol_source = "default_4deg"

        self.has_impedance = self.imp is not None
        if self.imp is not None:
            ctrl_names = list(self.imp.control_joint_names)
            self.ankle_ctrl_idx = torch.tensor(
                [ctrl_names.index("ankle_angle_r"), ctrl_names.index("ankle_angle_l")],
                dtype=torch.long,
                device=self.device,
            )
            self.kp0 = self.imp.kp0[self.ankle_ctrl_idx].clone()
            self.kd0 = self.imp.kd0[self.ankle_ctrl_idx].clone()
            self.kp_zoh_max = self.imp.kp_zoh_max[self.ankle_ctrl_idx].clone()
            self.kp_runtime_max = self.imp.kp_runtime_max[self.ankle_ctrl_idx].clone()
            self.kd_zoh_max = self.imp.kd_zoh_max[self.ankle_ctrl_idx].clone()
            self.kd_runtime_max = self.imp.kd_runtime_max[self.ankle_ctrl_idx].clone()
            self._ankle_kp_scale = self.imp._ankle_kp_scale[self.ankle_ctrl_idx].clone()
            self._ankle_kd_scale = self.imp._ankle_kd_scale[self.ankle_ctrl_idx].clone()
            self._has_kp_ov = bool(self.imp._has_ankle_kp_override)
            self._has_kd_ov = bool(self.imp._has_ankle_kd_override)
            self.imp_ref_q = self.imp.ref_q[:, self.ankle_ctrl_idx]
            self.imp_ref_qd = self.imp.ref_qd[:, self.ankle_ctrl_idx] if self.imp.ref_qd is not None else None
        else:
            self.ankle_ctrl_idx = None
            self.kp0 = self.kd0 = self.kp_zoh_max = self.kp_runtime_max = None
            self.kd_zoh_max = self.kd_runtime_max = None
            self._ankle_kp_scale = self._ankle_kd_scale = None
            self._has_kp_ov = self._has_kd_ov = False
            self.imp_ref_q = self.imp_ref_qd = None

        # Lightweight ankle-only substep views when bio_acc is not enabled.
        if bio_acc is None:
            d = u.sim.wp_data
            self.qpos = wp.to_torch(d.qpos)
            self.qvel = wp.to_torch(d.qvel)
            self.qfrc_passive = wp.to_torch(d.qfrc_passive)
            self.qfrc_actuator = wp.to_torch(d.qfrc_actuator)
            self.qfrc_applied = wp.to_torch(d.qfrc_applied)
            self.qfrc_constraint = wp.to_torch(d.qfrc_constraint)
            self.xfrc_applied = wp.to_torch(d.xfrc_applied)
            self.xipos = wp.to_torch(d.xipos)
            self.xanchor = wp.to_torch(d.xanchor)
            self.xaxis = wp.to_torch(d.xaxis)
            self.env_origins = u.scene.env_origins
            idx = cmd.robot.indexing
            jnames = list(cmd.robot.joint_names)
            bnames = list(cmd.robot.body_names)
            q_adr_all = idx.joint_q_adr.long().cpu().numpy()
            v_adr_all = idx.joint_v_adr.long().cpu().numpy()
            self.ankle_q_adr = torch.tensor(
                [int(q_adr_all[jnames.index(f"ankle_angle_{s}")]) for s in ("r", "l")],
                dtype=torch.long,
                device=self.device,
            )
            self.ankle_v_adr = torch.tensor(
                [int(v_adr_all[jnames.index(f"ankle_angle_{s}")]) for s in ("r", "l")],
                dtype=torch.long,
                device=self.device,
            )
            self.calcn_ids = torch.tensor(
                [int(idx.body_ids[bnames.index(f"calcn_{s}")]) for s in ("r", "l")],
                dtype=torch.long,
                device=self.device,
            )
            self.ankle_jids = torch.tensor(
                [int(idx.joint_ids[jnames.index(f"ankle_angle_{s}")]) for s in ("r", "l")],
                dtype=torch.long,
                device=self.device,
            )
            self._q_pre = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
            self._qd_pre = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
            self._qfrc_shoe = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
            self._qfrc_muscle = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)

        dev, N = self.device, self.N
        # Control-step channels (recorded at policy decision time).
        self.q_ref = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.qd_ref = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.q_ref_next = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.qd_ref_next = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.q_sim = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.qd_sim = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.q_mid = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.q_eq = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.delta_q = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.kp = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.kp_unclipped = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.kd = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.kd_unclipped = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.raw_dq = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.raw_kp = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.raw_kd = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.kd_cap_hit = torch.zeros((N, 2), dtype=torch.bool, device=dev)
        self.kp_zoh_hit = torch.zeros((N, 2), dtype=torch.bool, device=dev)
        self.kp_cap_hit = torch.zeros((N, 2), dtype=torch.bool, device=dev)
        self.tau_des = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.tau_des_stiff = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)
        self.tau_des_damp = torch.full((N, 2), float("nan"), dtype=torch.float32, device=dev)

        # Tracking corridor channels (v43_corridor deadzone).
        self.q_err = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.q_abs_err = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.corridor_excess = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.in_corridor = torch.zeros((N, 2), dtype=torch.bool, device=dev)

        # Substep-synchronized realized ankle kinetics & GRF.
        self.q_step = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.qd_step = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.tau_net = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.tau_muscle = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.tau_passive = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.tau_constraint = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.ext_moment = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.grf_xyz = torch.zeros((N, 2, 3), dtype=torch.float32, device=dev)
        self.power_net = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.power_muscle = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.work_pos = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.work_neg = torch.zeros((N, 2), dtype=torch.float32, device=dev)

    def record_control(self, S, f: torch.Tensor, theta: torch.Tensor | None) -> None:
        """Record synchronized pre-step ankle reference, state, corridor residual, and impedance channels."""
        m = self.cmd.motion
        idx_i = self.ankle_indep_idx
        f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])

        q_sim = S[4][:, idx_i]
        qd_sim = S[5][:, idx_i]
        q_ref = m.q[f][:, idx_i]
        qd_ref = m.qd[f][:, idx_i]
        q_ref_next = m.q[f1][:, idx_i]
        qd_ref_next = m.qd[f1][:, idx_i]

        self.q_ref.copy_(q_ref)
        self.qd_ref.copy_(qd_ref)
        self.q_ref_next.copy_(q_ref_next)
        self.qd_ref_next.copy_(qd_ref_next)
        self.q_sim.copy_(q_sim)
        self.qd_sim.copy_(qd_sim)

        q_err = q_sim - q_ref
        q_abs = q_err.abs()
        self.q_err.copy_(q_err)
        self.q_abs_err.copy_(q_abs)
        self.corridor_excess.copy_((q_abs - self.corridor_tol_rad).clamp_min(0.0))
        self.in_corridor.copy_(q_abs <= self.corridor_tol_rad)

        step_dt = self.imp.step_dt if self.imp is not None else self.step_dt
        q_mid = q_sim + (0.5 * step_dt) * qd_sim
        self.q_mid.copy_(q_mid)

        if self.imp is not None and theta is not None:
            raw_dq_all, raw_kp_all, raw_kd_all = theta.split(self.imp.nq, dim=-1)
            idx_c = self.ankle_ctrl_idx
            r_dq = raw_dq_all[:, idx_c]
            r_kp = raw_kp_all[:, idx_c]
            r_kd = raw_kd_all[:, idx_c]
            delta_q = self.imp.dq_max * torch.tanh(r_dq)
            q_eq = self.imp_ref_q[f1] + delta_q
            kp_base = self.kp0 * torch.exp(self.imp.gain_log_range * torch.tanh(r_kp))
            if self._has_kp_ov:
                kp_un = kp_base * self._ankle_kp_scale
                kp = torch.minimum(kp_un, self.kp_runtime_max)
            else:
                kp_un = kp_base
                kp = kp_base
            kd_base = self.kd0 * torch.exp(self.imp.gain_log_range * torch.tanh(r_kd))
            kd_un = kd_base * self._ankle_kd_scale if self._has_kd_ov else kd_base
            kd = torch.minimum(kd_un, self.kd_runtime_max)
            qd_err = (self.imp_ref_qd[f1] - qd_sim) if self.imp_ref_qd is not None else -qd_sim
            tau_stiff = kp * (q_eq - q_mid)
            tau_damp = kd * qd_err
            tau_des = tau_stiff + tau_damp

            self.raw_dq.copy_(r_dq)
            self.raw_kp.copy_(r_kp)
            self.raw_kd.copy_(r_kd)
            self.delta_q.copy_(delta_q)
            self.q_eq.copy_(q_eq)
            self.kp.copy_(kp)
            self.kp_unclipped.copy_(kp_un)
            self.kd.copy_(kd)
            self.kd_unclipped.copy_(kd_un)
            self.kd_cap_hit.copy_(kd_un >= (self.kd_runtime_max - 1e-6))
            self.kp_zoh_hit.copy_(kp >= (self.kp_zoh_max - 1e-6))
            self.kp_cap_hit.copy_(kp_un >= (self.kp_runtime_max - 1e-6))
            self.tau_des_stiff.copy_(tau_stiff)
            self.tau_des_damp.copy_(tau_damp)
            self.tau_des.copy_(tau_des)

    def begin_step(self) -> None:
        if self.bio_acc is not None:
            return
        for t in (
            self.q_step, self.qd_step, self.tau_net, self.tau_muscle, self.tau_passive, self.tau_constraint,
            self.ext_moment, self.grf_xyz, self.power_net, self.power_muscle, self.work_pos, self.work_neg,
        ):
            t.zero_()

    def before_tendon_apply(self) -> None:
        if self.bio_acc is not None:
            return
        self._q_pre.copy_(self.qpos[:, self.ankle_q_adr])
        self._qd_pre.copy_(self.qvel[:, self.ankle_v_adr])
        self._qfrc_shoe.copy_(self.qfrc_applied[:, self.ankle_v_adr])

    def after_tendon_apply(self) -> None:
        if self.bio_acc is not None:
            return
        self._qfrc_muscle.copy_(self.qfrc_applied[:, self.ankle_v_adr]).sub_(self._qfrc_shoe)
        origin = self.env_origins[:, None, :]
        w_foot = self.xfrc_applied[:, self.calcn_ids, :]
        f_w = w_foot[..., :3]
        t_com = w_foot[..., 3:6]
        p_com = self.xipos[:, self.calcn_ids, :] - origin
        p_ank = self.xanchor[:, self.ankle_jids, :] - origin
        ax_ank = self.xaxis[:, self.ankle_jids, :]
        m_ext = ((t_com + torch.cross(p_com - p_ank, f_w, dim=-1)) * ax_ank).sum(dim=-1)
        self.grf_xyz.add_(f_w * self.inv_dec)
        self.ext_moment.add_(m_ext * self.inv_dec)

    def after_step2(self) -> None:
        if self.bio_acc is not None:
            return
        q_a = self._q_pre
        qd_a = self._qd_pre
        tau_m = self.qfrc_actuator[:, self.ankle_v_adr] + self._qfrc_muscle
        tau_p = self.qfrc_passive[:, self.ankle_v_adr]
        tau_c = self.qfrc_constraint[:, self.ankle_v_adr]
        tau_n = tau_m + tau_p + tau_c
        p_net = tau_n * qd_a
        p_musc = tau_m * qd_a
        inv_dec = self.inv_dec
        self.q_step.add_(q_a * inv_dec)
        self.qd_step.add_(qd_a * inv_dec)
        self.tau_net.add_(tau_n * inv_dec)
        self.tau_muscle.add_(tau_m * inv_dec)
        self.tau_passive.add_(tau_p * inv_dec)
        self.tau_constraint.add_(tau_c * inv_dec)
        self.power_net.add_(p_net * inv_dec)
        self.power_muscle.add_(p_musc * inv_dec)
        self.work_pos.add_(p_net.clamp(min=0.0) * self.dt)
        self.work_neg.add_(p_net.clamp(max=0.0) * self.dt)

    def finalize_step(self) -> None:
        if self.bio_acc is None:
            return
        b = self.bio_acc
        # Ankle is index 2 in BIO_JOINT_NAMES = ("hip_flexion", "knee_angle", "ankle_angle", "mtp_angle").
        self.q_step.copy_(b.q_sag[:, :, 2])
        self.qd_step.copy_(b.qd_sag[:, :, 2])
        self.tau_net.copy_(b.tau_net[:, :, 2])
        self.tau_muscle.copy_(b.tau_muscle[:, :, 2])
        self.tau_passive.copy_(b.tau_passive[:, :, 2])
        self.tau_constraint.copy_(b.tau_constraint[:, :, 2])
        self.ext_moment.copy_(b.ext_ankle_mom_full)
        self.grf_xyz.copy_(b.grf_xyz)
        self.power_net.copy_(b.power_net[:, :, 2])
        self.power_muscle.copy_((b.work_muscle_pos[:, :, 2] + b.work_muscle_neg[:, :, 2]) / self.step_dt)
        self.work_pos.copy_(b.work_pos[:, :, 2])
        self.work_neg.copy_(b.work_neg[:, :, 2])

    def step_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "ank_q_ref_rad": self.q_ref,
            "ank_qd_ref_rad_s": self.qd_ref,
            "ank_q_ref_next_rad": self.q_ref_next,
            "ank_qd_ref_next_rad_s": self.qd_ref_next,
            "ank_q_sim_rad": self.q_sim,
            "ank_qd_sim_rad_s": self.qd_sim,
            "ank_q_mid_rad": self.q_mid,
            "ank_q_eq_rad": self.q_eq,
            "ank_delta_q_rad": self.delta_q,
            "ank_kp_nm_rad": self.kp,
            "ank_kp_unclipped_nm_rad": self.kp_unclipped,
            "ank_kd_nms_rad": self.kd,
            "ank_kd_unclipped_nms_rad": self.kd_unclipped,
            "ank_raw_dq": self.raw_dq,
            "ank_raw_kp": self.raw_kp,
            "ank_raw_kd": self.raw_kd,
            "ank_kd_cap_hit": self.kd_cap_hit,
            "ank_kp_zoh_hit": self.kp_zoh_hit,
            "ank_kp_cap_hit": self.kp_cap_hit,
            "ank_tau_des_nm": self.tau_des,
            "ank_tau_des_stiff_nm": self.tau_des_stiff,
            "ank_tau_des_damp_nm": self.tau_des_damp,
            "ank_q_err_rad": self.q_err,
            "ank_q_abs_err_rad": self.q_abs_err,
            "ank_corridor_excess_rad": self.corridor_excess,
            "ank_in_corridor": self.in_corridor,
            "ank_q_step_rad": self.q_step,
            "ank_qd_step_rad_s": self.qd_step,
            "ank_tau_net_nm": self.tau_net,
            "ank_tau_muscle_nm": self.tau_muscle,
            "ank_tau_passive_nm": self.tau_passive,
            "ank_tau_constraint_nm": self.tau_constraint,
            "ank_ext_moment_nm": self.ext_moment,
            "ank_grf_xyz_n": self.grf_xyz,
            "ank_power_net_w": self.power_net,
            "ank_power_muscle_w": self.power_muscle,
            "ank_work_pos_j": self.work_pos,
            "ank_work_neg_j": self.work_neg,
        }


def _ankle_control_metadata(u, runner, ankle_acc: _AnkleControlStepAccumulator, n_steps: int) -> dict[str, np.ndarray]:
    """Static metadata written alongside ank_* synchronized ankle-control traces."""
    cmd = runner.cmd
    human_mass = float(cmd.info.m.body_mass.sum())
    nan2 = np.full(2, np.nan, dtype=np.float64)
    imp = ankle_acc.imp
    return {
        "ank_time_s": (np.arange(n_steps, dtype=np.float64) + 0.5) * float(u.step_dt),
        "ank_side_names": np.array(BIO_SIDE_NAMES),
        "ank_sim_dt": np.array(float(u.physics_dt), dtype=np.float64),
        "ank_step_dt": np.array(float(u.step_dt), dtype=np.float64),
        "ank_decimation": np.array(int(u.cfg.decimation), dtype=np.int64),
        "ank_body_mass_kg": np.array(human_mass, dtype=np.float64),
        "ank_has_impedance": np.array(bool(ankle_acc.has_impedance), dtype=bool),
        "ank_corridor_tol_rad": np.array(float(ankle_acc.corridor_tol_rad), dtype=np.float64),
        "ank_corridor_tol_source": np.array(ankle_acc.corridor_tol_source),
        "ank_kp0_nm_rad": ankle_acc.kp0.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_kp_zoh_max_nm_rad": ankle_acc.kp_zoh_max.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_kp_runtime_max_nm_rad": ankle_acc.kp_runtime_max.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_kd0_nms_rad": ankle_acc.kd0.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_kd_zoh_max_nms_rad": ankle_acc.kd_zoh_max.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_kd_runtime_max_nms_rad": ankle_acc.kd_runtime_max.detach().cpu().numpy().astype(np.float64) if imp is not None else nan2.copy(),
        "ank_dq_max_rad": np.array(float(imp.dq_max) if imp is not None else float("nan"), dtype=np.float64),
        "ank_gain_log_range": np.array(float(imp.gain_log_range) if imp is not None else float("nan"), dtype=np.float64),
        "ank_tau_act_s": np.array(float(imp.tau_act) if imp is not None else float("nan"), dtype=np.float64),
    }


class _GraphedEvalStepper:
    """CUDA-graphed evaluation stepper (modeled on ``Collector``) with zero per-step host syncs."""

    def __init__(
        self,
        env,
        runner,
        policies: list,
        *,
        warmup: int = 3,
        bio_acc: _BiomechanicsStepAccumulator | None = None,
        ankle_acc: _AnkleControlStepAccumulator | None = None,
    ):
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
        self.bio_acc = bio_acc
        self.ankle_acc = ankle_acc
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
                theta_step = next_imp0
            elif self.ankle_acc is not None and policy.raw_output:
                a, theta_step = r.map_action(policy, obs, goal, S, f, return_imp_state=True)
                next_imps = None
            else:
                a = r.map_action(policy, obs, goal, S if policy.raw_output else None, f)
                next_imps = None
                theta_step = None
            if self.ankle_acc is not None:
                self.ankle_acc.record_control(S, f, theta_step)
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
        bio = self.bio_acc
        ank = self.ankle_acc
        ank_own = ank if (ank is not None and bio is None) else None
        if bio is not None:
            bio.begin_step()
        if ank_own is not None:
            ank_own.begin_step()
        if cmd.shoe_contact is not None or cmd.compliant_tendons is not None or bio is not None or ank_own is not None:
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
                if bio is not None:
                    bio.before_tendon_apply()
                if ank_own is not None:
                    ank_own.before_tendon_apply()
                if cmd.compliant_tendons is not None:
                    cmd.compliant_tendons.apply(scoped=True, sync_tendons=False, clear_qfrc=False)
                if bio is not None:
                    bio.after_tendon_apply()
                if ank_own is not None:
                    ank_own.after_tendon_apply()
                mjwarp.step2(sim.wp_model, sim.wp_data)
                if bio is not None:
                    bio.after_step2(is_last=(sub == dec - 1))
                if ank_own is not None:
                    ank_own.after_step2()
                if r.guard_passive and cmd.shoe_contact is not None:
                    cmd.shoe_contact.finish_substep(scoped=True)
            if bio is not None:
                bio.finalize_step()
            if ank is not None:
                ank.finalize_step()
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
        if bio is not None:
            bio.reset_envs(done)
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
             *, use_graph: bool = True, record_biomechanics: bool = False,
             record_ankle_control: bool = False, record_energy_features: bool = False) -> dict:
    if record_biomechanics and not record:
        raise ValueError("record_biomechanics=True requires a record output path")
    if record_ankle_control and not record:
        raise ValueError("record_ankle_control=True requires a record output path")
    u, cmd = env.unwrapped, runner.cmd
    m, C = cmd.motion, len(cmd.motion.names)
    ids = torch.arange(C, device=u.device)
    obs = TensorDict(u.reset(env_ids=ids)[0], batch_size=[C])
    eff_steps = _effective_clip_steps(u, cmd)
    q_adr = torch.cat((cmd._free_q, cmd.robot.indexing.joint_q_adr.long()))
    bio_acc = _BiomechanicsStepAccumulator(u, cmd) if record_biomechanics else None
    ankle_acc = _AnkleControlStepAccumulator(u, runner, bio_acc=bio_acc) if record_ankle_control else None

    # At the recorded state, the previous excitation produced the current activation.
    record_energy = record and (record_energy_features or getattr(runner.cfg, "human_target", None) is not None)
    use_tendon_energy = bool(
        record_energy and cmd.compliant_tendons is not None and getattr(runner, "impedance", None) is not None
    )
    energy_prev_L: torch.Tensor | None = None
    energy_prev_act: torch.Tensor | None = None
    energy_lm: torch.Tensor | None = None
    energy_dt = float(u.step_dt)

    def energy_sample(previous_action):
        nonlocal energy_prev_L, energy_prev_act, energy_lm
        state = cmd.read_state()
        if use_tendon_energy:
            L_curr, _ = runner.heads.geo.length_velocity(state[4], state[5])
            act_curr = state[6]
            if energy_lm is None:
                energy_lm = runner.heads.metabolics.init_fiber_length(L_curr)
                power, features = runner._power(state, act_curr, previous_action, True)
            else:
                net, features, energy_lm = runner.heads.metabolics.net_power_from_tendon_step(
                    energy_prev_L,
                    L_curr,
                    energy_prev_act,
                    act_curr,
                    previous_action,
                    energy_lm,
                    dt=energy_dt,
                    energy_groups=runner.impedance.energy_groups,
                )
                power = net + BASAL_COEFF_W_KG
            energy_prev_L = L_curr.clone()
            energy_prev_act = act_curr.clone()
        else:
            power, features = runner._power(state, state[6], previous_action, True)
        residual = torch.zeros_like(power)
        if runner.energy_head is not None:
            residual = runner.energy_head(features, runner.deployed.human_code.tanh())
        values = torch.stack((power, residual), -1)
        return torch.cat((values, features), -1) if record_energy_features else values

    if _can_graph_eval(u, runner, action_noise, use_graph):
        pi = runner.deployed
        pi.eval()
        stepper = _GraphedEvalStepper(env, runner, [pi], bio_acc=bio_acc, ankle_acc=ankle_acc)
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
            if record_energy:
                bufs["human_energy"] = torch.empty((max_steps, C, 42 if record_energy_features else 2), device=u.device)
            if cmd.shoe_contact is not None:
                bufs["sim_grf_z_n"] = torch.empty((max_steps, C, 2), dtype=cmd.shoe_contact.touch.dtype, device=u.device)
            if cmd.compliant_tendons is not None:
                ct = cmd.compliant_tendons
                bufs["sim_v_fiber"] = torch.empty((max_steps, C, n_act), dtype=ct.step_v_fiber.dtype, device=u.device)
                bufs["sim_f_tendon"] = torch.empty((max_steps, C, n_act), dtype=ct.step_f_tendon.dtype, device=u.device)
                bufs["sim_l_m_norm"] = torch.empty((max_steps, C, n_act), dtype=ct.l_m_norm.dtype, device=u.device)
            if bio_acc is not None:
                for k, v in bio_acc.step_tensors().items():
                    bufs[k] = torch.empty((max_steps, *v.shape), dtype=v.dtype, device=u.device)
            if ankle_acc is not None:
                for k, v in ankle_acc.step_tensors().items():
                    bufs[k] = torch.empty((max_steps, *v.shape), dtype=v.dtype, device=u.device)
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
                if record_energy:
                    bufs["human_energy"][t].copy_(energy_sample(stepper.a_last))
                if "sim_grf_z_n" in bufs:
                    bufs["sim_grf_z_n"][t].copy_(cmd.shoe_contact.touch[:, ::2])
                if "sim_v_fiber" in bufs:
                    ct = cmd.compliant_tendons
                    bufs["sim_v_fiber"][t].copy_(ct.step_v_fiber)
                    bufs["sim_f_tendon"][t].copy_(ct.step_f_tendon)
                    bufs["sim_l_m_norm"][t].copy_(ct.l_m_norm)
            stepper.step()
            if bio_acc is not None and bufs is not None:
                for k, v in bio_acc.step_tensors().items():
                    bufs[k][t].copy_(v)
            if ankle_acc is not None and bufs is not None:
                for k, v in ankle_acc.step_tensors().items():
                    bufs[k][t].copy_(v)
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
            extra = _bio_metadata(u, cmd, t_rec) if bio_acc is not None else {}
            if bio_acc is not None:
                extra["bio_step_valid"] = (bufs["alive"][:t_rec] & ~bufs["bio_step_invalid"][:t_rec]).cpu().numpy()
            if ankle_acc is not None:
                extra.update(_ankle_control_metadata(u, runner, ankle_acc, t_rec))
            np.savez_compressed(
                record, names=np.array(m.names), **{k: v[:t_rec].cpu().numpy() for k, v in bufs.items()},
                **extra,
                ref_qpos=torch.cat((m.root_p, ref_quat, ref_q), -1).cpu().numpy(),
                clip_start=m.clip_start.cpu().numpy(), clip_len=m.clip_len.cpu().numpy(), fps=1.0 / u.step_dt,
            )
        return res

    policy = runner.get_inference_policy() if ankle_acc is None else None
    pi_eager = runner.deployed.eval() if ankle_acc is not None else None
    imp_state_eager = (
        torch.zeros(C, runner.imp_state_dim, device=u.device)
        if (ankle_acc is not None and runner.imp_state_dim and pi_eager.raw_output)
        else None
    )
    gen = torch.Generator(device=u.device).manual_seed(seed)
    ret = torch.zeros(C, device=u.device)
    term_ret = torch.zeros((C, len(runner.reward_names)), device=u.device)
    done_eval = torch.zeros(C, dtype=torch.bool, device=u.device)
    failed = torch.zeros_like(done_eval)
    traj = {"qpos": [], "f": [], "alive": [], "act": []}
    if record_energy:
        traj["human_energy"] = []
        previous_action = torch.zeros_like(u.action_manager.action)
    if record and cmd.shoe_contact is not None:
        traj["sim_grf_z_n"] = []  # right, left; frames match the recorded poses
    if record and cmd.compliant_tendons is not None:
        traj["sim_v_fiber"] = []
        traj["sim_f_tendon"] = []
        traj["sim_l_m_norm"] = []
    if bio_acc is not None:
        for k in bio_acc.step_tensors():
            traj[k] = []
    if ankle_acc is not None:
        for k in ankle_acc.step_tensors():
            traj[k] = []
    acc, n_ok, grf_acc = None, torch.zeros(C, device=u.device), None

    # Temporarily hook substep execution in eager mode when biomechanics or ankle-control tracing is opted in.
    orig_sim_step = u.sim.step
    orig_ct_apply = cmd.compliant_tendons.apply if cmd.compliant_tendons is not None else None
    orig_apply_action = u.action_manager.apply_action
    sub_idx = [0]
    ank_own = ankle_acc if (ankle_acc is not None and bio_acc is None) else None
    hook_substeps = bio_acc is not None or ank_own is not None
    if hook_substeps:
        dec = int(u.cfg.decimation)

        def _wrapped_ct_apply(*args, **kwargs):
            if bio_acc is not None:
                bio_acc.before_tendon_apply()
            if ank_own is not None:
                ank_own.before_tendon_apply()
            out = orig_ct_apply(*args, **kwargs)
            if bio_acc is not None:
                bio_acc.after_tendon_apply()
            if ank_own is not None:
                ank_own.after_tendon_apply()
            return out

        def _wrapped_apply_action(*args, **kwargs):
            out = orig_apply_action(*args, **kwargs)
            if orig_ct_apply is None:
                if bio_acc is not None:
                    bio_acc.before_tendon_apply()
                    bio_acc.after_tendon_apply()
                if ank_own is not None:
                    ank_own.before_tendon_apply()
                    ank_own.after_tendon_apply()
            return out

        def _wrapped_sim_step(*args, **kwargs):
            out = orig_sim_step(*args, **kwargs)
            if bio_acc is not None:
                bio_acc.after_step2(is_last=(sub_idx[0] == dec - 1))
            if ank_own is not None:
                ank_own.after_step2()
            sub_idx[0] += 1
            return out

        if orig_ct_apply is not None:
            cmd.compliant_tendons.apply = _wrapped_ct_apply
        else:
            u.action_manager.apply_action = _wrapped_apply_action
        u.sim.step = _wrapped_sim_step

    try:
        while not bool(done_eval.all()):
            alive = ~done_eval
            if record:
                qpos = u.sim.data.qpos[:, q_adr].clone()
                qpos[:, :3] -= u.scene.env_origins
                # clone: cmd.f is updated in place and .cpu() aliases it on a CPU device
                traj["qpos"].append(qpos.cpu()), traj["f"].append(cmd.f.clone().cpu()), traj["alive"].append(alive.cpu())
                traj["act"].append(u.sim.data.act[:, cmd._act_adr].cpu())  # muscle activations, in the robot's actuator order
                if record_energy:
                    traj["human_energy"].append(energy_sample(previous_action).cpu())
                if "sim_grf_z_n" in traj:
                    traj["sim_grf_z_n"].append(cmd.shoe_contact.touch[:, ::2].cpu().clone())
                if "sim_v_fiber" in traj:
                    traj["sim_v_fiber"].append(cmd.compliant_tendons.step_v_fiber.cpu().clone())
                    traj["sim_f_tendon"].append(cmd.compliant_tendons.step_f_tendon.cpu().clone())
                    traj["sim_l_m_norm"].append(cmd.compliant_tendons.l_m_norm.cpu().clone())
            if ankle_acc is None:
                a = policy(obs)
            else:
                S_ctrl = cmd.read_state()
                f_ctrl = cmd.f.clone()
                if imp_state_eager is not None:
                    fresh = (u.episode_length_buf == 0).unsqueeze(-1)
                    imp_state_eager = torch.where(fresh, 0.0, imp_state_eager)
                if pi_eager.raw_output:
                    a, theta_step = runner.map_action(
                        pi_eager, obs["policy"], obs["goal"], S_ctrl, f_ctrl,
                        imp_state=imp_state_eager, return_imp_state=True,
                    )
                    if imp_state_eager is not None:
                        imp_state_eager = theta_step
                else:
                    a = runner.map_action(pi_eager, obs["policy"], obs["goal"], None, f_ctrl)
                    theta_step = None
                ankle_acc.record_control(S_ctrl, f_ctrl, theta_step)
            if action_noise > 0:  # as the runner collects: noise on the excitations, clipped
                a = (a + action_noise * torch.randn(a.shape, generator=gen, device=a.device)).clamp(0.0, 1.0)
            if bio_acc is not None:
                bio_acc.begin_step()
            if ank_own is not None:
                ank_own.begin_step()
            if hook_substeps:
                sub_idx[0] = 0
            if record_energy:
                previous_action.copy_(a)
            obs, rew, dones, _ = env.step(a)
            if bio_acc is not None:
                bio_acc.finalize_step()
                for k, v in bio_acc.step_tensors().items():
                    traj[k].append(v.cpu().clone())
            if ankle_acc is not None:
                ankle_acc.finalize_step()
                for k, v in ankle_acc.step_tensors().items():
                    traj[k].append(v.cpu().clone())
            ret += torch.where(alive, rew, 0.0)
            step_terms = u.reward_manager._step_reward * runner.reward_scale
            term_ret += torch.where(alive[:, None], step_terms, 0.0)
            ok = (alive & ~dones.bool()).float()  # states reached without a termination (the error metrics' frames)
            acc, n_ok, grf_acc = _accumulate_step(acc, n_ok, grf_acc, cmd, ok)
            failed |= u.reset_terminated & alive
            done_eval |= dones.bool()
            reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(reset_ids) > 0:  # finished clips restart but no longer count
                if bio_acc is not None:
                    bio_acc.reset_envs(dones.bool())
                obs = TensorDict(u.reset(env_ids=reset_ids)[0], batch_size=[C])
    finally:
        if hook_substeps:
            u.sim.step = orig_sim_step
            if orig_ct_apply is not None:
                cmd.compliant_tendons.apply = orig_ct_apply
            else:
                u.action_manager.apply_action = orig_apply_action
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
        stacked = {k: torch.stack(v).numpy() for k, v in traj.items()}
        extra = _bio_metadata(u, cmd, len(traj["alive"])) if bio_acc is not None else {}
        if bio_acc is not None:
            extra["bio_step_valid"] = stacked["alive"] & ~stacked["bio_step_invalid"]
        if ankle_acc is not None:
            extra.update(_ankle_control_metadata(u, runner, ankle_acc, len(traj["alive"])))
        np.savez_compressed(record, names=np.array(m.names), **stacked, **extra,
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
    ap.add_argument("--record-biomechanics", action="store_true", help="opt-in v44.1 joint-work, CoP, and synchronous substep tendon trace recording (requires --record)")
    ap.add_argument("--record-ankle-control", action="store_true", help="opt-in v44.2C synchronized bilateral ankle-control & corridor trace recording (requires --record)")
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
        res = evaluate(env, runner, args.record, args.action_noise, args.seed, use_graph=not args.no_graph,
                       record_biomechanics=args.record_biomechanics,
                       record_ankle_control=args.record_ankle_control)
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

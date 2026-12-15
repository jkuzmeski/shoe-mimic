"""v44.3 Paired Continuation Orchestrator, Disposable Pilot Verifier, and Trajectory Evaluator.

Implements Codex's v44.3 protocol from ``docs/shoemimic-digital-twin-review.md``:
  1. Disposable resume-and-reload pilot verifier (``pilot``) checking live & averaged policy weights,
     critic, world model, optimizer states, learning rates, iteration & ``sim_steps`` delta, replay
     refill, nonzero gradients, no stale CUDA graphs, reload persistence, and arm A vs B isolation.
  2. Paired A (control) vs B (intervention) continuation command builder & runner (``build-commands``,
     ``train``) launching both arms from the exact same source checkpoint into sibling directories
     ``logs/subjects/<runner>/v44.3-control`` and ``logs/subjects/<runner>/v44.3-<tag>``.
  3. Trajectory evaluation & reporting (``evaluate``, ``report``) at 8k, 8.25k, 8.5k, 8.75k, 9k
     computing final ``B - A``, adaptation effect ``(B_after - B_frozen) - (A_after - A_frozen)``,
     held-out vs all-clip vs swap splits, ``+/-1 pp`` hits, MAE, separation, failures, trial spread,
     checkpoint spread, and ``sim_steps`` delta comparison.
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_metabolics import decompose_counterfactual_2x2
from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner, _norm_cfg_value, sha256_file

DEFAULT_TRAJECTORY_ITERS: tuple[int, ...] = (8000, 8250, 8500, 8750, 9000)
DEFAULT_LAST_K = 3
DEFAULT_SEED = 42
DEFAULT_BUDGET_ITERS = 1000
DEFAULT_SAVE_EVERY = 250
DEFAULT_CAL_TAG = "v42"
DEFAULT_PRESET = "v43_corridor"
ARM_IDENTITY_KEYS = frozenset({"run_name", "resume_overrides"})
DISALLOWED_INTERVENTION_FLAGS = frozenset({"--out", "--resume-checkpoint", "--seed", "--iterations", "--save-every"})

SCALAR_ENDPOINTS: tuple[str, ...] = (
    "fr3_power_w_kg",
    "dev3_power_w_kg",
    "power_delta_pct",
    "power_drift_corrected_delta_pct",
    "bhargava_power_delta_pct",
    "cot_ref_delta_pct",
    "cot_sim_delta_pct",
    "mpjpe_mm",
    "fz_rmse_n",
    "norm_return",
    "fr3_speed_drift_pct",
    "dev3_speed_drift_pct",
    "n_failed",
    "n_speed_drift_flagged",
    "mech_pct",
    "kin_pct",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ckpt_name(iteration: int) -> str:
    return f"model_{int(iteration):06d}.pt"


def _parse_iters(text: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in text.split(",") if tok.strip())
    if not vals:
        raise ValueError("Expected at least one iteration number")
    return vals


def _format_ps_command(argv: list[str]) -> str:
    parts = []
    for tok in argv:
        if any(c in tok for c in (" ", "\t", '"', "'")):
            parts.append('"' + tok.replace('"', '\\"') + '"')
        else:
            parts.append(tok)
    return " ".join(parts)


def _state_dict_equal(sd_a: dict, sd_b: dict) -> tuple[bool, float]:
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False, float("inf")
    max_diff = 0.0
    for k, va in sd_a.items():
        vb = sd_b[k]
        if torch.is_tensor(va) and torch.is_tensor(vb):
            if va.shape != vb.shape or va.dtype != vb.dtype:
                return False, float("inf")
            if va.numel() == 0:
                continue
            d = float((va.detach().cpu() - vb.detach().cpu()).abs().max().item())
            max_diff = max(max_diff, d)
            if not torch.equal(va.detach().cpu(), vb.detach().cpu()):
                return False, max_diff
        elif va != vb:
            return False, float("inf")
    return True, max_diff


def _params_snapshot(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in mod.named_parameters()}


def _state_dict_max_abs_delta(sd_before: dict, sd_after: dict) -> float:
    max_delta = 0.0
    for k, vb in sd_before.items():
        va = sd_after.get(k)
        if torch.is_tensor(vb) and torch.is_tensor(va) and vb.is_floating_point() and vb.numel() > 0:
            d = float((va.detach().cpu() - vb.detach().cpu()).abs().max().item())
            max_delta = max(max_delta, d)
    return max_delta


def _state_dict_all_finite(sd: dict) -> bool:
    for v in sd.values():
        if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()):
            return False
    return True


def _opt_state_equal(opt_sd_a: dict, opt_sd_b: dict) -> bool:
    if set(opt_sd_a.keys()) != set(opt_sd_b.keys()):
        return False
    if "muon" in opt_sd_a and "adam" in opt_sd_a:
        return _opt_state_equal(opt_sd_a["muon"], opt_sd_b["muon"]) and _opt_state_equal(
            opt_sd_a["adam"], opt_sd_b["adam"]
        )
    sa, sb = opt_sd_a.get("state", {}), opt_sd_b.get("state", {})
    if set(sa.keys()) != set(sb.keys()):
        return False
    for pid, entry_a in sa.items():
        entry_b = sb[pid]
        if set(entry_a.keys()) != set(entry_b.keys()):
            return False
        for k, va in entry_a.items():
            vb = entry_b[k]
            if torch.is_tensor(va) and torch.is_tensor(vb):
                if not torch.equal(va.detach().cpu(), vb.detach().cpu()):
                    return False
            elif va != vb:
                return False
    return True


def _opt_state_empty(opt_sd: dict) -> bool:
    if "muon" in opt_sd and "adam" in opt_sd:
        return _opt_state_empty(opt_sd["muon"]) and _opt_state_empty(opt_sd["adam"])
    return len(opt_sd.get("state", {})) == 0


def _opt_first_lr(opt_sd: dict) -> float:
    if "muon" in opt_sd and "adam" in opt_sd:
        for sub in (opt_sd["muon"], opt_sd["adam"]):
            if sub.get("param_groups"):
                return float(sub["param_groups"][0]["lr"])
    return float(opt_sd["param_groups"][0]["lr"])


def _opt_lrs(opt) -> list[float]:
    return [float(g["lr"]) for g in opt.param_groups]


def _expected_save_iters(start_it: int, iterations: int, save_every: int) -> list[int]:
    end_it = start_it + iterations
    out = [it for it in range(start_it + 1, end_it + 1) if it % save_every == 0 or it == end_it]
    return sorted(set(out))


def _trial_id_from_clip(clip_name: str) -> str:
    stem = Path(clip_name).stem
    m = re.search(r"(?:fr3|dev3|dev)[_-]?(\d+)", stem, re.IGNORECASE)
    if m:
        return m.group(1)
    m2 = re.search(r"_(\d+)$", stem)
    return m2.group(1) if m2 else stem


# ---------------------------------------------------------------------------
# (a) Disposable Resume-and-Reload Pilot Verifier
# ---------------------------------------------------------------------------
def _verify_single_pilot_arm(
    env,
    source_ckpt: Path,
    src_ck: dict,
    src_sha: str,
    arm_dir: Path,
    agent_cfg: dict,
    overrides: dict[str, object],
    *,
    iterations: int,
    save_every: int,
    device: str,
    seed: int,
    probe_batch: tuple[torch.Tensor, torch.Tensor, tuple, torch.Tensor],
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(agent_cfg)
    cfg["resume"] = True
    cfg["resume_overrides"] = dict(overrides)
    cfg["run_name"] = arm_dir.name
    cfg["max_iterations"] = int(iterations)
    cfg["save_interval"] = int(save_every)
    cfg["log_interval"] = 1
    cfg["seed"] = int(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.unwrapped.reset()

    runner = SuperMimicRunner(env, cfg, log_dir=str(arm_dir), device=device)
    compiled_before_load = bool(runner._compiled)
    runner.load(str(source_ckpt))

    prov_path = arm_dir / "resume-provenance.json"
    prov_exists = prov_path.is_file()
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_exists else {}

    src_it = int(src_ck["iteration"])
    src_sim_steps = int(src_ck["sim_steps"])

    # Post-load exact state checks before any gradient step.
    pi_live_match, _ = _state_dict_equal(runner.pi.state_dict(), src_ck.get("pi_live", src_ck["pi"]))
    pi_dep_match, _ = _state_dict_equal(runner.deployed.state_dict(), src_ck["pi"])
    pi_avg_match = True
    if runner.pi_avg is not None and src_ck.get("pi_avg") is not None:
        pi_avg_match, _ = _state_dict_equal(runner.pi_avg.state_dict(), src_ck["pi_avg"])
    wm_match, _ = _state_dict_equal(runner.wm.state_dict(), src_ck["wm"])
    wm_imag_match, _ = _state_dict_equal(runner.wm_imag.state_dict(), runner.wm.state_dict())
    critic_match, _ = _state_dict_equal(runner.critic.state_dict(), src_ck["critic"])

    opt_wm_match = _opt_state_equal(runner.opt_wm.state_dict(), src_ck["opt_wm"])
    opt_v_match = _opt_state_equal(runner.opt_v.state_dict(), src_ck["opt_v"])
    if runner.cfg.resume_reset_pi_opt:
        opt_pi_ok = _opt_state_empty(runner.opt_pi.state_dict())
    else:
        opt_pi_ok = _opt_state_equal(runner.opt_pi.state_dict(), src_ck["opt_pi"])

    post_load_lrs = {
        "wm": _opt_lrs(runner.opt_wm),
        "pi": _opt_lrs(runner.opt_pi),
        "v": _opt_lrs(runner.opt_v),
    }
    lr_tensors_ok = True
    if runner.cfg.cuda_graph:
        lr_tensors_ok = all(
            torch.is_tensor(g["lr"])
            for o in (runner.opt_wm, runner.opt_pi, runner.opt_v)
            for g in o.param_groups
        )
    expected_pi_lr = runner.lr_at(src_it) * runner._current_pi_lr_mult(src_it)
    if runner.cfg.resume_pi_lr_mult is not None or runner.cfg.resume_reset_pi_opt:
        post_load_pi_lr_ok = abs(post_load_lrs["pi"][0] - expected_pi_lr) <= 1e-6 * max(expected_pi_lr, 1.0)
    else:
        src_pi_lr = _opt_first_lr(src_ck["opt_pi"])
        post_load_pi_lr_ok = abs(post_load_lrs["pi"][0] - src_pi_lr) <= 1e-6 * max(src_pi_lr, 1.0)

    no_stale_graphs_post_load = (runner.graphs is None) and (runner.collector is None)
    compiled_after_load = bool(runner._compiled) == bool(runner.cfg.compile and str(device).startswith("cuda"))

    # Capture pre-training mapped action on fixed probe batch (checks collection/eval path).
    obs_p, goal_p, S_p, f_p = probe_batch
    with torch.no_grad():
        action_pre = runner.map_action(runner.pi, obs_p, goal_p, S_p, f_p).detach().cpu()

    pi_before = _params_snapshot(runner.pi)
    pi_dep_before = _params_snapshot(runner.deployed)
    wm_before = _params_snapshot(runner.wm)
    critic_before = _params_snapshot(runner.critic)

    # Run short disposable continuation.
    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=iterations)
    elapsed_s = time.perf_counter() - t0

    # Check replay refill, iteration, sim_steps, save cadence, gradients, and finite learning.
    min_warmup = max(runner.cfg.warmup_steps, runner.cfg.wm_window + runner.hist + 1)
    replay_refilled = runner.buffer is not None and int(runner.buffer.size) >= min_warmup
    iter_advanced = int(runner.it) == src_it + iterations
    delta_sim_steps = int(runner.sim_steps) - src_sim_steps
    expected_saves = _expected_save_iters(src_it, iterations, save_every)
    saved_paths = [arm_dir / _ckpt_name(it) for it in expected_saves]
    save_cadence_ok = all(p.is_file() for p in saved_paths)

    policy_should_update = any(
        runner._policy_update_enabled(it) for it in range(src_it, src_it + iterations)
    )
    wm_delta = _state_dict_max_abs_delta(wm_before, _params_snapshot(runner.wm))
    pi_delta = _state_dict_max_abs_delta(pi_before, _params_snapshot(runner.pi))
    pi_dep_delta = _state_dict_max_abs_delta(pi_dep_before, _params_snapshot(runner.deployed))
    critic_delta = _state_dict_max_abs_delta(critic_before, _params_snapshot(runner.critic))

    all_finite = (
        _state_dict_all_finite(runner.wm.state_dict())
        and _state_dict_all_finite(runner.pi.state_dict())
        and _state_dict_all_finite(runner.deployed.state_dict())
        and _state_dict_all_finite(runner.critic.state_dict())
        and int(runner.nonfinite) == 0
    )

    log_csv = arm_dir / "train_log.csv"
    log_rows = list(csv.DictReader(log_csv.open("r", encoding="utf-8"))) if log_csv.is_file() else []
    pi_gradnorms = [
        float(r["pi_gradnorm"])
        for r in log_rows
        if r.get("pi_gradnorm") not in (None, "", "nan") and math.isfinite(float(r["pi_gradnorm"]))
    ]
    nonzero_grad = (any(g > 0.0 for g in pi_gradnorms) if policy_should_update else True)
    nonzero_learning = (
        wm_delta > 0.0
        and (
            (pi_delta > 0.0 and pi_dep_delta > 0.0 and critic_delta > 0.0)
            if policy_should_update
            else (pi_delta == 0.0 and critic_delta == 0.0)
        )
    )

    cuda_graph_ok = True
    if runner.cfg.cuda_graph and str(device).startswith("cuda"):
        cuda_graph_ok = (
            runner.graphs is not None
            and runner.graphs["wm"].calls > 0
            and (runner.graphs["policy"].calls > 0 if policy_should_update else True)
        )

    final_ckpt = saved_paths[-1]
    final_ck = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    overrides_in_runner = all(
        _norm_cfg_value(getattr(runner.cfg, k)) == _norm_cfg_value(v) for k, v in overrides.items()
    )
    overrides_in_saved_ckpt = all(
        _norm_cfg_value(final_ck["cfg"].get(k)) == _norm_cfg_value(v) for k, v in overrides.items()
    )

    # Reload final saved checkpoint into a fresh runner (full load + actor-only eval load).
    fresh_cfg = copy.deepcopy(agent_cfg)
    fresh_cfg["resume"] = False
    fresh_cfg["resume_overrides"] = {}
    fresh_full = SuperMimicRunner(env, fresh_cfg, log_dir=None, device=device)
    fresh_full.load(str(final_ckpt))
    reload_full_pi_ok, _ = _state_dict_equal(fresh_full.pi.state_dict(), runner.pi.state_dict())
    reload_full_dep_ok, _ = _state_dict_equal(fresh_full.deployed.state_dict(), runner.deployed.state_dict())
    reload_full_wm_ok, _ = _state_dict_equal(fresh_full.wm.state_dict(), runner.wm.state_dict())
    reload_full_critic_ok, _ = _state_dict_equal(fresh_full.critic.state_dict(), runner.critic.state_dict())
    reload_overrides_ok = all(
        _norm_cfg_value(getattr(fresh_full.cfg, k)) == _norm_cfg_value(v) for k, v in overrides.items()
    )
    if runner.impedance is not None and fresh_full.impedance is not None:
        reload_overrides_ok = (
            reload_overrides_ok
            and abs(fresh_full.impedance.recruitment_knee_target - runner.impedance.recruitment_knee_target) == 0.0
            and abs(fresh_full.impedance.recruitment_bi_multiplier - runner.impedance.recruitment_bi_multiplier) == 0.0
            and torch.equal(fresh_full.impedance.reg_vec.cpu(), runner.impedance.reg_vec.cpu())
            and torch.equal(fresh_full.impedance.a_pref.cpu(), runner.impedance.a_pref.cpu())
        )

    fresh_eval = SuperMimicRunner(env, fresh_cfg, log_dir=None, device=device)
    fresh_eval.load(str(final_ckpt), load_cfg={"actor": True})
    reload_eval_dep_ok, _ = _state_dict_equal(fresh_eval.deployed.state_dict(), runner.deployed.state_dict())
    reload_eval_overrides_ok = all(
        _norm_cfg_value(getattr(fresh_eval.cfg, k)) == _norm_cfg_value(v)
        for k, v in overrides.items()
        if k in SuperMimicRunner.NET_FIELDS
    )

    checks = {
        "provenance_file_written": prov_exists,
        "source_sha256_matches": prov.get("source_checkpoint_sha256") == src_sha,
        "deferred_compile_before_load": not compiled_before_load,
        "compiled_after_load_matches_cfg": compiled_after_load,
        "pi_live_loaded": pi_live_match,
        "pi_deployed_loaded": pi_dep_match,
        "pi_avg_loaded": pi_avg_match,
        "wm_loaded": wm_match,
        "wm_imag_synced": wm_imag_match,
        "critic_loaded": critic_match,
        "opt_wm_loaded": opt_wm_match,
        "opt_pi_ok": opt_pi_ok,
        "opt_v_loaded": opt_v_match,
        "post_load_pi_lr_ok": post_load_pi_lr_ok,
        "lr_tensors_ok": lr_tensors_ok,
        "no_stale_graphs_post_load": no_stale_graphs_post_load,
        "replay_refilled": replay_refilled,
        "iteration_advanced": iter_advanced,
        "delta_sim_steps_positive": delta_sim_steps > 0,
        "save_cadence_ok": save_cadence_ok,
        "all_weights_finite": all_finite,
        "nonzero_grad": nonzero_grad,
        "nonzero_learning": nonzero_learning,
        "cuda_graph_ok": cuda_graph_ok,
        "overrides_in_runner": overrides_in_runner,
        "overrides_in_saved_ckpt": overrides_in_saved_ckpt,
        "reload_full_weights_ok": (
            reload_full_pi_ok and reload_full_dep_ok and reload_full_wm_ok and reload_full_critic_ok
        ),
        "reload_full_overrides_ok": reload_overrides_ok,
        "reload_eval_ok": reload_eval_dep_ok and reload_eval_overrides_ok,
    }
    return {
        "arm_dir": str(arm_dir.resolve()),
        "passed": all(checks.values()),
        "checks": checks,
        "source_iteration": src_it,
        "final_iteration": int(runner.it),
        "source_sim_steps": src_sim_steps,
        "final_sim_steps": int(runner.sim_steps),
        "delta_sim_steps": delta_sim_steps,
        "expected_saves": expected_saves,
        "elapsed_s": elapsed_s,
        "post_load_lrs": post_load_lrs,
        "weight_deltas": {
            "wm": wm_delta,
            "pi_live": pi_delta,
            "pi_deployed": pi_dep_delta,
            "critic": critic_delta,
        },
        "pi_gradnorms": pi_gradnorms,
        "effective_cfg": asdict(runner.cfg),
        "provenance": prov,
        "_action_pre": action_pre,
    }


def run_resume_reload_pilot(
    env,
    source_checkpoint: Path,
    work_dir: Path,
    base_agent_cfg: dict,
    intervention_overrides: dict[str, object],
    *,
    iterations: int = 4,
    save_every: int = 2,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run disposable paired resume-and-reload pilot for arm A (control) and arm B (intervention)."""
    src_path = Path(source_checkpoint).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src_path)
    src_ck = torch.load(src_path, map_location="cpu", weights_only=False)

    # Build a deterministic probe state/obs batch to verify arm A == source and arm B reflects intervention.
    torch.manual_seed(seed)
    env.unwrapped.reset()
    obs_dict = env.get_observations()
    cmd = env.unwrapped.command_manager.get_term(base_agent_cfg.get("command_name", "motion"))
    probe_batch = (
        obs_dict["policy"].clone(),
        obs_dict["goal"].clone(),
        tuple(t.clone() for t in cmd.read_state()),
        cmd.f.clone(),
    )

    # Reference unmodified action directly from source checkpoint.
    ref_runner = SuperMimicRunner(env, copy.deepcopy(base_agent_cfg), log_dir=None, device=device)
    ref_runner.load(str(src_path), load_cfg={"actor": True})
    ref_runner.pi.load_state_dict(src_ck.get("pi_live", src_ck["pi"]))
    with torch.no_grad():
        ref_action = ref_runner.map_action(ref_runner.pi, *probe_batch).detach().cpu()

    arm_a = _verify_single_pilot_arm(
        env, src_path, src_ck, src_sha, work_dir / "pilot-a-control",
        base_agent_cfg, {}, iterations=iterations, save_every=save_every,
        device=device, seed=seed, probe_batch=probe_batch,
    )
    arm_b = _verify_single_pilot_arm(
        env, src_path, src_ck, src_sha, work_dir / "pilot-b-intervention",
        base_agent_cfg, intervention_overrides, iterations=iterations, save_every=save_every,
        device=device, seed=seed, probe_batch=probe_batch,
    )

    action_a = arm_a.pop("_action_pre")
    action_b = arm_b.pop("_action_pre")
    control_matches_source_action = torch.equal(action_a, ref_action)
    action_b_vs_a_max_diff = float((action_b - action_a).abs().max().item())

    # Isolation check: confirm ONLY the intended intervention differs between arm A and arm B configs.
    cfg_a, cfg_b = arm_a["effective_cfg"], arm_b["effective_cfg"]
    ab_diff: dict[str, dict[str, object]] = {}
    for k in sorted(set(cfg_a) | set(cfg_b)):
        if k in ARM_IDENTITY_KEYS:
            continue
        va, vb = _norm_cfg_value(cfg_a.get(k)), _norm_cfg_value(cfg_b.get(k))
        if va != vb:
            ab_diff[k] = {"arm_a": va, "arm_b": vb}

    intended_keys = set(intervention_overrides.keys())
    unexpected_ab_diffs = sorted(set(ab_diff.keys()) - intended_keys)
    expected_changed = {
        k for k, v in intervention_overrides.items()
        if _norm_cfg_value(cfg_a.get(k)) != _norm_cfg_value(v)
    }
    missing_intended_diffs = sorted(expected_changed - set(ab_diff.keys()))
    only_intended_differs = (not unexpected_ab_diffs) and (not missing_intended_diffs)

    paired_checks = {
        "arm_a_passed": arm_a["passed"],
        "arm_b_passed": arm_b["passed"],
        "same_source_sha256": (
            arm_a["provenance"].get("source_checkpoint_sha256")
            == arm_b["provenance"].get("source_checkpoint_sha256")
            == src_sha
        ),
        "sim_steps_delta_matched": arm_a["delta_sim_steps"] == arm_b["delta_sim_steps"],
        "control_matches_source_action": control_matches_source_action,
        "only_intended_intervention_differs": only_intended_differs,
    }
    report = {
        "passed": all(paired_checks.values()),
        "source_checkpoint": str(src_path),
        "source_checkpoint_sha256": src_sha,
        "intervention_overrides": {k: _norm_cfg_value(v) for k, v in sorted(intervention_overrides.items())},
        "paired_checks": paired_checks,
        "arm_a_vs_b_config_diff": ab_diff,
        "unexpected_ab_diffs": unexpected_ab_diffs,
        "missing_intended_diffs": missing_intended_diffs,
        "action_b_vs_a_max_diff": action_b_vs_a_max_diff,
        "arm_a": {k: v for k, v in arm_a.items() if k != "effective_cfg"},
        "arm_b": {k: v for k, v in arm_b.items() if k != "effective_cfg"},
    }
    (work_dir / "pilot-verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# (b) Paired A (Control) vs B (Intervention) Launch Command Builder & Runner
# ---------------------------------------------------------------------------
def build_paired_commands(
    subject: str,
    tag: str,
    intervention_args: list[str],
    *,
    subject_dir: Path | None = None,
    source_checkpoint: Path | None = None,
    out_a: Path | None = None,
    out_b: Path | None = None,
    iterations: int = DEFAULT_BUDGET_ITERS,
    save_every: int = DEFAULT_SAVE_EVERY,
    seed: int = DEFAULT_SEED,
    cal_tag: str = DEFAULT_CAL_TAG,
    preset: str = DEFAULT_PRESET,
    envs: int | None = None,
    resume_wm_warmup_iters: int = 0,
    resume_pi_lr_mult: float | None = None,
    resume_reset_pi_opt: bool = False,
    no_compile: bool = False,
    no_overlap: bool = False,
    python_prefix: tuple[str, ...] = ("uv", "run", "python"),
) -> dict[str, Any]:
    """Build exact paired A (control) vs B (intervention) launch commands sharing a sibling parent dir."""
    if not tag or not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError(f"Invalid intervention tag {tag!r}; use alphanumerics, '.', '_', or '-'")
    for tok in intervention_args:
        flag = tok.split("=", 1)[0]
        if flag in DISALLOWED_INTERVENTION_FLAGS:
            raise ValueError(f"Intervention args must not override paired control flag {flag!r}")

    subj_dir = (subject_dir or (ROOT / "data" / "subjects" / subject)).resolve()
    src_ckpt = (
        source_checkpoint or (ROOT / "logs" / "subjects" / subject / "v43-corridor-8k" / "model_008000.pt")
    ).resolve()
    parent_dir = src_ckpt.parent.parent
    dir_a = (out_a or (parent_dir / "v44.3-control")).resolve()
    dir_b = (out_b or (parent_dir / f"v44.3-{tag}")).resolve()

    if dir_a.parent != parent_dir or dir_b.parent != parent_dir:
        raise ValueError(
            f"Paired outputs must be siblings of {src_ckpt.parent}: got {dir_a} and {dir_b}"
        )
    if dir_a == src_ckpt.parent or dir_b == src_ckpt.parent:
        raise ValueError("Paired output directories must be distinct from the source checkpoint directory")
    if dir_a == dir_b:
        raise ValueError("Arm A and Arm B output directories must be distinct")

    common = [
        *python_prefix,
        "scripts/train_multi_shoe.py",
        "--subject-dir", str(subj_dir),
        "--cal-tag", str(cal_tag),
        "--disable-clip-phase",
        "--balance-shoes",
        "--preset", str(preset),
        "--resume-checkpoint", str(src_ckpt),
        "--iterations", str(int(iterations)),
        "--save-every", str(int(save_every)),
        "--seed", str(int(seed)),
    ]
    if envs is not None:
        common.extend(["--envs", str(int(envs))])
    if resume_wm_warmup_iters > 0:
        common.extend(["--resume-wm-warmup-iters", str(int(resume_wm_warmup_iters))])
    if resume_pi_lr_mult is not None:
        common.extend(["--resume-pi-lr-mult", str(float(resume_pi_lr_mult))])
    if resume_reset_pi_opt:
        common.append("--resume-reset-pi-opt")
    if no_compile:
        common.append("--no-compile")
    if no_overlap:
        common.append("--no-overlap")

    cmd_a = [*common, "--out", str(dir_a)]
    cmd_b = [*common, *intervention_args, "--out", str(dir_b)]

    return {
        "subject": subject,
        "tag": tag,
        "source_checkpoint": str(src_ckpt),
        "source_checkpoint_sha256": sha256_file(src_ckpt) if src_ckpt.is_file() else None,
        "out_a": str(dir_a),
        "out_b": str(dir_b),
        "iterations": int(iterations),
        "save_every": int(save_every),
        "seed": int(seed),
        "intervention_args": list(intervention_args),
        "stage2_controls": {
            "resume_wm_warmup_iters": int(resume_wm_warmup_iters),
            "resume_pi_lr_mult": resume_pi_lr_mult,
            "resume_reset_pi_opt": bool(resume_reset_pi_opt),
        },
        "arm_a_argv": cmd_a,
        "arm_b_argv": cmd_b,
        "arm_a_cmd": _format_ps_command(cmd_a),
        "arm_b_cmd": _format_ps_command(cmd_b),
    }


def _read_arm_sim_steps(run_dir: Path, source_ckpt: Path | None = None) -> dict[str, Any]:
    prov_path = run_dir / "resume-provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    src_steps = prov.get("source_sim_steps")
    src_it = prov.get("source_iteration")
    src_wall = prov.get("source_wall_time")
    if src_steps is None and source_ckpt is not None and source_ckpt.is_file():
        ck = torch.load(source_ckpt, map_location="cpu", weights_only=False)
        src_steps = int(ck["sim_steps"])
        src_it = int(ck["iteration"])
        src_wall = float(ck["wall_time"])

    final_steps = final_it = final_wall = None
    ckpts = sorted(run_dir.glob("model_*.pt"))
    if ckpts:
        ck_last = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        final_steps = int(ck_last["sim_steps"])
        final_it = int(ck_last["iteration"])
        final_wall = float(ck_last["wall_time"])
    else:
        log_csv = run_dir / "train_log.csv"
        if log_csv.is_file():
            rows = list(csv.DictReader(log_csv.open("r", encoding="utf-8")))
            if rows:
                final_steps = int(float(rows[-1]["sim_steps"]))
                final_it = int(float(rows[-1]["iteration"]))
                final_wall = float(rows[-1]["wall_h"]) * 3600.0

    delta_steps = (final_steps - src_steps) if (final_steps is not None and src_steps is not None) else None
    delta_wall = (final_wall - src_wall) if (final_wall is not None and src_wall is not None) else None
    return {
        "source_iteration": src_it,
        "final_iteration": final_it,
        "source_sim_steps": src_steps,
        "final_sim_steps": final_steps,
        "delta_sim_steps": delta_steps,
        "delta_wall_s": delta_wall,
        "source_checkpoint_sha256": prov.get("source_checkpoint_sha256"),
    }


def run_paired_training(spec: dict[str, Any], *, execute: bool = False, manifest_out: Path | None = None) -> dict[str, Any]:
    """Print or execute paired A (control) and B (intervention) continuation runs."""
    result = dict(spec)
    result["executed"] = bool(execute)
    env = os.environ.copy()
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if execute:
        src = Path(spec["source_checkpoint"])
        if not src.is_file():
            raise FileNotFoundError(f"Source checkpoint does not exist: {src}")
        timings: dict[str, float] = {}
        for arm_key, argv_key in (("arm_a", "arm_a_argv"), ("arm_b", "arm_b_argv")):
            t0 = time.perf_counter()
            subprocess.run(spec[argv_key], cwd=str(ROOT), env=env, check=True)
            timings[f"{arm_key}_elapsed_s"] = time.perf_counter() - t0
        result["timings"] = timings
        stats_a = _read_arm_sim_steps(Path(spec["out_a"]), src)
        stats_b = _read_arm_sim_steps(Path(spec["out_b"]), src)
        result["sim_steps_comparison"] = compare_arm_sim_steps(stats_a, stats_b)
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def compare_arm_sim_steps(stats_a: dict[str, Any], stats_b: dict[str, Any]) -> dict[str, Any]:
    da, db = stats_a.get("delta_sim_steps"), stats_b.get("delta_sim_steps")
    diff = (db - da) if (da is not None and db is not None) else None
    return {
        "arm_a": stats_a,
        "arm_b": stats_b,
        "delta_sim_steps_diff": diff,
        "delta_sim_steps_matched": (diff == 0) if diff is not None else None,
        "same_source_sha256": (
            stats_a.get("source_checkpoint_sha256") == stats_b.get("source_checkpoint_sha256")
            if (stats_a.get("source_checkpoint_sha256") and stats_b.get("source_checkpoint_sha256"))
            else None
        ),
    }


# ---------------------------------------------------------------------------
# (c) Trajectory Evaluation Command Builder & Paired Report / Adaptation Effect
# ---------------------------------------------------------------------------
def build_eval_commands(
    subject: str,
    source_checkpoint: Path,
    arm_a_dir: Path,
    arm_b_dir: Path,
    intervention_eval_args: list[str],
    *,
    subject_dir: Path | None = None,
    iters: tuple[int, ...] = DEFAULT_TRAJECTORY_ITERS,
    cal_tag: str = DEFAULT_CAL_TAG,
    batches: tuple[str, ...] = ("held_out", "all_clips", "swap"),
    python_prefix: tuple[str, ...] = ("uv", "run", "python"),
) -> list[dict[str, Any]]:
    """Build evaluation commands for frozen (first iter) and adapted checkpoints across batches."""
    subj_dir = (subject_dir or (ROOT / "data" / "subjects" / subject)).resolve()
    src_ckpt = source_checkpoint.resolve()
    frozen_it = min(iters)
    batch_flags = {"held_out": [], "train_clips": ["--eval-train"], "all_clips": ["--eval-all"], "swap": ["--eval-swap"]}
    batch_dir = {"held_out": "eval_ho", "train_clips": "eval_train", "all_clips": "eval_all", "swap": "eval_swap"}

    jobs: list[dict[str, Any]] = []
    for arm, run_dir, frozen_extra in (
        ("A", arm_a_dir.resolve(), []),
        ("B", arm_b_dir.resolve(), list(intervention_eval_args)),
    ):
        for it in iters:
            is_frozen = it == frozen_it
            ckpt = src_ckpt if is_frozen else (run_dir / _ckpt_name(it))
            extra = frozen_extra if is_frozen else []
            for batch in batches:
                if batch not in batch_flags:
                    raise ValueError(f"Unknown eval batch {batch!r}")
                out_dir = run_dir / batch_dir[batch] / _ckpt_name(it).removesuffix(".pt")
                argv = [
                    *python_prefix,
                    "scripts/train_multi_shoe.py",
                    "--subject-dir", str(subj_dir),
                    "--cal-tag", str(cal_tag),
                    "--disable-clip-phase",
                    "--eval-checkpoint", str(ckpt),
                    *batch_flags[batch],
                    *extra,
                    "--out", str(out_dir),
                ]
                analyze_argv = [
                    *python_prefix,
                    "scripts/analyze_metabolics.py",
                    "--rollout", str(out_dir / "holdout-rollout.npz"),
                    "--out", str(out_dir / "metabolics"),
                ]
                jobs.append({
                    "arm": arm,
                    "iteration": int(it),
                    "frozen": is_frozen,
                    "batch": batch,
                    "checkpoint": str(ckpt),
                    "out_dir": str(out_dir),
                    "argv": argv,
                    "cmd": _format_ps_command(argv),
                    "analyze_argv": analyze_argv,
                    "analyze_cmd": _format_ps_command(analyze_argv),
                })
    return jobs


def compute_trial_spread(
    metab_report: dict[str, Any],
    *,
    model_key: str = "umberger2010_uchida2016",
    metric: str = "gross_power_w_kg",
) -> dict[str, Any]:
    """Compute per-trial power breakdown and leave-one-trial-out Dev3-vs-FR3 sensitivity."""
    per_clip = metab_report.get("per_clip") or {}
    by_shoe_trial: dict[str, dict[str, list[float]]] = {"FR3": {}, "Dev3": {}}
    for clip_name, entry in per_clip.items():
        shoe = entry.get("shoe")
        if shoe not in by_shoe_trial:
            continue
        val = (entry.get(model_key) or {}).get(metric)
        if val is None:
            continue
        tid = _trial_id_from_clip(clip_name)
        by_shoe_trial[shoe].setdefault(tid, []).append(float(val))

    fr3_trials = {tid: float(np.mean(vs)) for tid, vs in sorted(by_shoe_trial["FR3"].items())}
    dev3_trials = {tid: float(np.mean(vs)) for tid, vs in sorted(by_shoe_trial["Dev3"].items())}
    if not fr3_trials or not dev3_trials:
        return {"fr3_trials": fr3_trials, "dev3_trials": dev3_trials, "pair_deltas_pct": {}}

    fr3_mean = float(np.mean(list(fr3_trials.values())))
    dev3_mean = float(np.mean(list(dev3_trials.values())))
    pair_deltas = {
        f"Dev3_{dt}_vs_FR3_{ft}": 100.0 * (dv - fv) / fv
        for dt, dv in dev3_trials.items()
        for ft, fv in fr3_trials.items()
        if abs(fv) > 1e-12
    }
    dev3_vs_fr3_mean = {
        f"Dev3_{dt}": 100.0 * (dv - fr3_mean) / fr3_mean
        for dt, dv in dev3_trials.items()
        if abs(fr3_mean) > 1e-12
    }
    loto: dict[str, float] = {}
    if len(dev3_trials) > 1 and abs(fr3_mean) > 1e-12:
        for drop_dt in dev3_trials:
            kept = [v for k, v in dev3_trials.items() if k != drop_dt]
            loto[f"drop_Dev3_{drop_dt}"] = 100.0 * (float(np.mean(kept)) - fr3_mean) / fr3_mean
    if len(fr3_trials) > 1:
        for drop_ft in fr3_trials:
            kept = [v for k, v in fr3_trials.items() if k != drop_ft]
            kf = float(np.mean(kept))
            if abs(kf) > 1e-12:
                loto[f"drop_FR3_{drop_ft}"] = 100.0 * (dev3_mean - kf) / kf

    vals = list(pair_deltas.values())
    return {
        "fr3_trials": fr3_trials,
        "dev3_trials": dev3_trials,
        "dev3_vs_fr3_mean_pct": dev3_vs_fr3_mean,
        "pair_deltas_pct": pair_deltas,
        "pair_delta_min_pct": float(min(vals)) if vals else None,
        "pair_delta_max_pct": float(max(vals)) if vals else None,
        "pair_delta_sd_pct": float(np.std(vals, ddof=0)) if vals else None,
        "leave_one_trial_out_pct": loto,
    }


def extract_checkpoint_metrics(
    eval_dir: Path,
    *,
    swap_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Extract standardized endpoint metrics from one checkpoint eval directory."""
    metab_path = eval_dir / "metabolics" / "metabolics.json"
    metrics_path = eval_dir / "holdout-metrics.json"
    if not metab_path.is_file():
        return None
    metab = json.loads(metab_path.read_text(encoding="utf-8"))
    holdout = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    ev = holdout.get("evaluation", {})
    by_shoe = metab.get("by_shoe", {})
    comp = metab.get("comparison_dev3_vs_fr3", {})
    uu = comp.get("umberger2010_uchida2016", {})
    bh = comp.get("bhargava2004", {})
    fr3_uu = (by_shoe.get("FR3") or {}).get("umberger2010_uchida2016", {})
    dev3_uu = (by_shoe.get("Dev3") or {}).get("umberger2010_uchida2016", {})

    per_clip_ev = ev.get("per_clip") or {}
    failed_raw = ev.get("failed") if "failed" in ev else ev.get("failed_clips")
    failed_clips = list(failed_raw or [])
    n_failed = int(ev.get("n_failed", len(failed_clips)))
    n_clips = len(per_clip_ev) if per_clip_ev else len(metab.get("per_clip") or {})
    power_delta = uu.get("pct_gross_power_dev3_vs_fr3")
    n_speed_flagged = int(fr3_uu.get("n_speed_drift_flagged", 0)) + int(dev3_uu.get("n_speed_drift_flagged", 0))

    row: dict[str, Any] = {
        "eval_dir": str(eval_dir.resolve()),
        "checkpoint": holdout.get("checkpoint"),
        "fr3_power_w_kg": fr3_uu.get("gross_power_w_kg"),
        "dev3_power_w_kg": dev3_uu.get("gross_power_w_kg"),
        "power_delta_pct": power_delta,
        "power_delta_sign": (
            (1 if power_delta > 0 else (-1 if power_delta < 0 else 0)) if power_delta is not None else None
        ),
        "power_drift_corrected_delta_pct": uu.get("pct_gross_power_drift_corrected_dev3_vs_fr3"),
        "bhargava_power_delta_pct": bh.get("pct_gross_power_dev3_vs_fr3"),
        "cot_ref_delta_pct": uu.get("pct_cot_gross_ref_speed_dev3_vs_fr3"),
        "cot_sim_delta_pct": uu.get("pct_cot_gross_dev3_vs_fr3"),
        "mpjpe_mm": ev.get("mpjpe_mm"),
        "fz_rmse_n": ev.get("fz_rmse_n"),
        "norm_return": ev.get("norm_return"),
        "fr3_speed_drift_pct": fr3_uu.get("speed_drift_pct"),
        "dev3_speed_drift_pct": dev3_uu.get("speed_drift_pct"),
        "n_speed_drift_flagged": n_speed_flagged,
        "n_clips": n_clips,
        "n_failed": n_failed,
        "failed_clips": failed_clips,
        "trial_spread": compute_trial_spread(metab),
        "mech_pct": None,
        "kin_pct": None,
    }
    if swap_dir is not None:
        swap_metab_path = swap_dir / "metabolics" / "metabolics.json"
        if swap_metab_path.is_file():
            swap_metab = json.loads(swap_metab_path.read_text(encoding="utf-8"))
            cf = decompose_counterfactual_2x2(metab, swap_metab, metric="gross_power_w_kg", paired=True)
            row["mech_pct"] = cf["mech_pct"]
            row["kin_pct"] = cf["kin_pct"]
            row["counterfactual"] = cf
    return row


def _aggregate_window(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if not vals:
            out[k] = {"mean": None, "sd": None, "min": None, "max": None}
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return out


def summarize_paired_split(
    arm_a_by_iter: dict[int, dict[str, Any]],
    arm_b_by_iter: dict[int, dict[str, Any]],
    *,
    iters: tuple[int, ...] = DEFAULT_TRAJECTORY_ITERS,
    last_k: int = DEFAULT_LAST_K,
    parvo_pct: float | None = None,
) -> dict[str, Any]:
    """Compute trajectory, final B - A, and adaptation effect ``(B_after - B_frozen) - (A_after - A_frozen)``."""
    ordered = sorted(iters)
    frozen_it = ordered[0]
    post_iters = [it for it in ordered[1:] if it in arm_a_by_iter and it in arm_b_by_iter]
    matched_last_k = post_iters[-last_k:] if len(post_iters) >= last_k else post_iters

    a_frozen = arm_a_by_iter.get(frozen_it)
    b_frozen = arm_b_by_iter.get(frozen_it)
    a_after_rows = [arm_a_by_iter[it] for it in matched_last_k]
    b_after_rows = [arm_b_by_iter[it] for it in matched_last_k]
    a_after_agg = _aggregate_window(a_after_rows, SCALAR_ENDPOINTS)
    b_after_agg = _aggregate_window(b_after_rows, SCALAR_ENDPOINTS)

    trajectory: list[dict[str, Any]] = []
    for it in ordered:
        ra, rb = arm_a_by_iter.get(it), arm_b_by_iter.get(it)
        b_minus_a = {}
        if ra is not None and rb is not None:
            for k in SCALAR_ENDPOINTS:
                if ra.get(k) is not None and rb.get(k) is not None:
                    b_minus_a[k] = float(rb[k]) - float(ra[k])
        trajectory.append({
            "iteration": int(it),
            "frozen": it == frozen_it,
            "arm_a": ra,
            "arm_b": rb,
            "b_minus_a": b_minus_a,
        })

    endpoints: dict[str, dict[str, Any]] = {}
    for k in SCALAR_ENDPOINTS:
        af = None if (a_frozen is None or a_frozen.get(k) is None) else float(a_frozen[k])
        bf = None if (b_frozen is None or b_frozen.get(k) is None) else float(b_frozen[k])
        aa = a_after_agg[k]["mean"]
        ba = b_after_agg[k]["mean"]
        final_diff = (ba - aa) if (ba is not None and aa is not None) else None
        delta_a = (aa - af) if (aa is not None and af is not None) else None
        delta_b = (ba - bf) if (ba is not None and bf is not None) else None
        adapt_eff = (delta_b - delta_a) if (delta_b is not None and delta_a is not None) else None
        endpoints[k] = {
            "A_frozen": af,
            "B_frozen": bf,
            "A_after": aa,
            "B_after": ba,
            "A_after_sd": a_after_agg[k]["sd"],
            "B_after_sd": b_after_agg[k]["sd"],
            "A_after_range": [a_after_agg[k]["min"], a_after_agg[k]["max"]],
            "B_after_range": [b_after_agg[k]["min"], b_after_agg[k]["max"]],
            "final_B_minus_A": final_diff,
            "delta_A": delta_a,
            "delta_B": delta_b,
            "adaptation_effect": adapt_eff,
        }

    scorecard = None
    if parvo_pct is not None:
        ep = endpoints["power_delta_pct"]

        def _err_entry(val: float | None) -> dict[str, Any] | None:
            if val is None:
                return None
            signed = float(val - parvo_pct)
            abs_err = abs(signed)
            return {
                "delta_pct": float(val),
                "signed_err_pp": signed,
                "abs_err_pp": abs_err,
                "within_1pp": abs_err <= 1.0,
            }

        ef_a, ef_b = _err_entry(ep["A_frozen"]), _err_entry(ep["B_frozen"])
        ea_a, ea_b = _err_entry(ep["A_after"]), _err_entry(ep["B_after"])
        scorecard = {
            "parvo_pct": float(parvo_pct),
            "A_frozen": ef_a,
            "B_frozen": ef_b,
            "A_after": ea_a,
            "B_after": ea_b,
            "final_abs_err_B_minus_A": (
                (ea_b["abs_err_pp"] - ea_a["abs_err_pp"]) if (ea_a and ea_b) else None
            ),
            "abs_err_adaptation_effect": (
                ((ea_b["abs_err_pp"] - ef_b["abs_err_pp"]) - (ea_a["abs_err_pp"] - ef_a["abs_err_pp"]))
                if (ef_a and ef_b and ea_a and ea_b)
                else None
            ),
        }

    return {
        "frozen_iteration": int(frozen_it),
        "primary_matched_iterations": [int(i) for i in matched_last_k],
        "n_primary_checkpoints": len(matched_last_k),
        "endpoints": endpoints,
        "scorecard": scorecard,
        "trajectory": trajectory,
        "failures": {
            "A_after_total": int(sum(int(r.get("n_failed", 0)) for r in a_after_rows)),
            "B_after_total": int(sum(int(r.get("n_failed", 0)) for r in b_after_rows)),
            "A_frozen": None if a_frozen is None else int(a_frozen.get("n_failed", 0)),
            "B_frozen": None if b_frozen is None else int(b_frozen.get("n_failed", 0)),
        },
        "trial_spread_last": {
            "A": a_after_rows[-1].get("trial_spread") if a_after_rows else None,
            "B": b_after_rows[-1].get("trial_spread") if b_after_rows else None,
        },
    }


def compute_cross_runner_scorecard(
    runner_splits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute +/-1 pp hit count, MAE, and separation across runners for each condition (split kept separate)."""
    arms = ("A_frozen", "B_frozen", "A_after", "B_after")
    out: dict[str, Any] = {}
    for arm in arms:
        per_runner: dict[str, dict[str, Any]] = {}
        for runner_id, split in sorted(runner_splits.items()):
            sc = (split or {}).get("scorecard") or {}
            entry = sc.get(arm)
            if entry is not None:
                per_runner[runner_id] = {**entry, "parvo_pct": sc["parvo_pct"]}
        if not per_runner:
            out[arm] = None
            continue
        abs_errs = [v["abs_err_pp"] for v in per_runner.values()]
        hits = sum(1 for v in per_runner.values() if v["within_1pp"])
        ordered_by_parvo = sorted(per_runner.items(), key=lambda kv: kv[1]["parvo_pct"])
        sep = parvo_sep = sep_err = None
        if len(ordered_by_parvo) >= 2:
            lo_id, lo_v = ordered_by_parvo[0]
            hi_id, hi_v = ordered_by_parvo[-1]
            sep = float(hi_v["delta_pct"] - lo_v["delta_pct"])
            parvo_sep = float(hi_v["parvo_pct"] - lo_v["parvo_pct"])
            sep_err = float(sep - parvo_sep)
            sep_pair = f"{hi_id} - {lo_id}"
        else:
            sep_pair = None
        out[arm] = {
            "per_runner": per_runner,
            "hits_within_1pp": hits,
            "n_runners": len(per_runner),
            "mae_pp": float(np.mean(abs_errs)),
            "separation_pair": sep_pair,
            "separation_pp": sep,
            "parvo_separation_pp": parvo_sep,
            "separation_err_pp": sep_err,
        }
    return out


def _load_parvo_pct(parvo_json: Path | None) -> float | None:
    if parvo_json is None or not parvo_json.is_file():
        return None
    data = json.loads(parvo_json.read_text(encoding="utf-8"))
    pre = (data.get("sessions") or {}).get("PRE", {}).get("summary", {}).get("power_peronnet_w_kg", {})
    return float(pre["pct_dev3_vs_fr3"]) if "pct_dev3_vs_fr3" in pre else None


def build_paired_report(
    subject: str,
    arm_a_dir: Path,
    arm_b_dir: Path,
    *,
    source_checkpoint: Path | None = None,
    iters: tuple[int, ...] = DEFAULT_TRAJECTORY_ITERS,
    last_k: int = DEFAULT_LAST_K,
    parvo_pct: float | None = None,
    parvo_json: Path | None = None,
) -> dict[str, Any]:
    """Aggregate held-out, all-clip, and swap trajectories for arm A vs arm B into one report."""
    arm_a_dir = Path(arm_a_dir).resolve()
    arm_b_dir = Path(arm_b_dir).resolve()
    if parvo_pct is None:
        parvo_pct = _load_parvo_pct(parvo_json)

    splits: dict[str, Any] = {}
    for split_name, sub_dir, swap_sub in (
        ("held_out", "eval_ho", None),
        ("train_clips", "eval_train", None),
        ("all_clips", "eval_all", "eval_swap"),
    ):
        a_map: dict[int, dict[str, Any]] = {}
        b_map: dict[int, dict[str, Any]] = {}
        for it in iters:
            stem = _ckpt_name(it).removesuffix(".pt")
            ea = extract_checkpoint_metrics(
                arm_a_dir / sub_dir / stem,
                swap_dir=(arm_a_dir / swap_sub / stem) if swap_sub else None,
            )
            eb = extract_checkpoint_metrics(
                arm_b_dir / sub_dir / stem,
                swap_dir=(arm_b_dir / swap_sub / stem) if swap_sub else None,
            )
            if ea is not None:
                a_map[it] = ea
            if eb is not None:
                b_map[it] = eb
        if a_map or b_map:
            splits[split_name] = summarize_paired_split(
                a_map, b_map, iters=iters, last_k=last_k, parvo_pct=parvo_pct
            )

    stats_a = _read_arm_sim_steps(arm_a_dir, source_checkpoint)
    stats_b = _read_arm_sim_steps(arm_b_dir, source_checkpoint)
    return {
        "subject": subject,
        "arm_a_dir": str(arm_a_dir),
        "arm_b_dir": str(arm_b_dir),
        "source_checkpoint": str(source_checkpoint.resolve()) if source_checkpoint else None,
        "iters": [int(i) for i in iters],
        "last_k": int(last_k),
        "parvo_pct": parvo_pct,
        "sim_steps_comparison": compare_arm_sim_steps(stats_a, stats_b),
        "splits": splits,
    }


def format_paired_report_md(report: dict[str, Any]) -> str:
    """Render a concise review-ready Markdown summary keeping held-out and all-clip splits separate."""
    lines = [
        f"# v44.3 Paired Continuation Report · {report['subject']}",
        "",
        f"- **Arm A (control):** `{report['arm_a_dir']}`",
        f"- **Arm B (intervention):** `{report['arm_b_dir']}`",
    ]
    sim_cmp = report.get("sim_steps_comparison") or {}
    da = (sim_cmp.get("arm_a") or {}).get("delta_sim_steps")
    db = (sim_cmp.get("arm_b") or {}).get("delta_sim_steps")
    lines.append(
        f"- **Transition parity (`delta_sim_steps`):** A={da}, B={db}, matched={sim_cmp.get('delta_sim_steps_matched')}"
    )
    if report.get("parvo_pct") is not None:
        lines.append(f"- **PRE reference (post-hoc scorecard only):** `{report['parvo_pct']:+.3f}%`")
    lines.append("")

    def _fmt(v: float | None, fmt: str = "+.3f") -> str:
        return "n/a" if v is None else format(v, fmt)

    for split_name in ("held_out", "train_clips", "all_clips"):
        sp = (report.get("splits") or {}).get(split_name)
        if not sp:
            continue
        lines.append(f"## Split: `{split_name}` (primary matched checkpoints: {sp['primary_matched_iterations']})")
        lines.append("")
        lines.append("| Endpoint | A_frozen | B_frozen | A_after (SD) | B_after (SD) | Final `B - A` | Adaptation `(B_after-B_f)-(A_after-A_f)` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for key in (
            "power_delta_pct",
            "cot_sim_delta_pct",
            "fr3_power_w_kg",
            "dev3_power_w_kg",
            "mech_pct",
            "kin_pct",
            "mpjpe_mm",
            "fz_rmse_n",
            "fr3_speed_drift_pct",
            "dev3_speed_drift_pct",
            "n_failed",
        ):
            ep = sp["endpoints"].get(key)
            if ep is None or all(ep[f] is None for f in ("A_frozen", "B_frozen", "A_after", "B_after")):
                continue
            a_str = f"{_fmt(ep['A_after'], '.3f')} ({_fmt(ep['A_after_sd'], '.3f')})"
            b_str = f"{_fmt(ep['B_after'], '.3f')} ({_fmt(ep['B_after_sd'], '.3f')})"
            lines.append(
                f"| `{key}` | {_fmt(ep['A_frozen'], '.3f')} | {_fmt(ep['B_frozen'], '.3f')} "
                f"| {a_str} | {b_str} | {_fmt(ep['final_B_minus_A'])} | {_fmt(ep['adaptation_effect'])} |"
            )
        lines.append("")
        lines.append("### Trajectory (`power_delta_pct` / `mpjpe_mm` / `fz_rmse_n`)")
        lines.append("")
        lines.append("| Iter | A Δ% | B Δ% | `B - A` (pp) | A mpjpe / fz | B mpjpe / fz | Failures A / B |")
        lines.append("|---:|---:|---:|---:|---|---|---|")
        for row in sp["trajectory"]:
            ra, rb = row["arm_a"] or {}, row["arm_b"] or {}
            lines.append(
                f"| {row['iteration']}{' (frozen)' if row['frozen'] else ''} "
                f"| {_fmt(ra.get('power_delta_pct'))} | {_fmt(rb.get('power_delta_pct'))} "
                f"| {_fmt((row['b_minus_a'] or {}).get('power_delta_pct'))} "
                f"| {_fmt(ra.get('mpjpe_mm'), '.1f')} / {_fmt(ra.get('fz_rmse_n'), '.1f')} "
                f"| {_fmt(rb.get('mpjpe_mm'), '.1f')} / {_fmt(rb.get('fz_rmse_n'), '.1f')} "
                f"| {ra.get('n_failed', 'n/a')} / {rb.get('n_failed', 'n/a')} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. build-commands / train
    for name in ("build-commands", "train"):
        p = sub.add_parser(name, help="Build (or run) paired A-control vs B-intervention continuation commands")
        p.add_argument("--subject", required=True, help="Runner ID (e.g. F06, F11)")
        p.add_argument("--tag", required=True, help="Short tag for arm B output dir v44.3-<tag>")
        p.add_argument("--intervention-args", type=str, default="", help="Quoted CLI flags applied ONLY to arm B")
        p.add_argument("--subject-dir", type=Path, default=None)
        p.add_argument("--source-checkpoint", type=Path, default=None)
        p.add_argument("--out-a", type=Path, default=None)
        p.add_argument("--out-b", type=Path, default=None)
        p.add_argument("--iterations", type=int, default=DEFAULT_BUDGET_ITERS)
        p.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
        p.add_argument("--cal-tag", type=str, default=DEFAULT_CAL_TAG)
        p.add_argument("--preset", type=str, default=DEFAULT_PRESET)
        p.add_argument("--envs", type=int, default=None)
        p.add_argument("--resume-wm-warmup-iters", type=int, default=0)
        p.add_argument("--resume-pi-lr-mult", type=float, default=None)
        p.add_argument("--resume-reset-pi-opt", action="store_true", default=False)
        p.add_argument("--no-compile", action="store_true")
        p.add_argument("--no-overlap", action="store_true")
        p.add_argument("--manifest-out", type=Path, default=None)
        if name == "train":
            p.add_argument("--execute", action="store_true", help="Actually launch both training runs (default: dry-run)")

    # 2. evaluate
    pe = sub.add_parser("evaluate", help="Build (or run) frozen + trajectory evaluations for arms A and B")
    pe.add_argument("--subject", required=True)
    pe.add_argument("--source-checkpoint", type=Path, required=True)
    pe.add_argument("--arm-a", type=Path, required=True)
    pe.add_argument("--arm-b", type=Path, required=True)
    pe.add_argument("--intervention-eval-args", type=str, default="", help="CLI flags for frozen B evaluation at 8k")
    pe.add_argument("--subject-dir", type=Path, default=None)
    pe.add_argument("--iters", type=str, default=",".join(map(str, DEFAULT_TRAJECTORY_ITERS)))
    pe.add_argument("--cal-tag", type=str, default=DEFAULT_CAL_TAG)
    pe.add_argument("--batches", type=str, default="held_out,all_clips,swap")
    pe.add_argument("--execute", action="store_true", help="Execute evaluation commands (default: dry-run)")

    # 3. report
    pr = sub.add_parser("report", help="Compute paired trajectory report, B - A, adaptation effect, and scorecard")
    pr.add_argument("--subject", required=True)
    pr.add_argument("--arm-a", type=Path, required=True)
    pr.add_argument("--arm-b", type=Path, required=True)
    pr.add_argument("--source-checkpoint", type=Path, default=None)
    pr.add_argument("--iters", type=str, default=",".join(map(str, DEFAULT_TRAJECTORY_ITERS)))
    pr.add_argument("--last-k", type=int, default=DEFAULT_LAST_K)
    pr.add_argument("--parvo-pct", type=float, default=None)
    pr.add_argument("--parvo-json", type=Path, default=None)
    pr.add_argument("--out-dir", type=Path, required=True)

    # 4. pilot
    pp = sub.add_parser("pilot", help="Run disposable resume-and-reload verification pilot on a checkpoint")
    pp.add_argument("--source-checkpoint", type=Path, required=True)
    pp.add_argument("--work-dir", type=Path, required=True)
    pp.add_argument("--override-json", type=str, default='{"recruitment_knee_target": 0.1}',
                    help="JSON dict of SuperMimicRunnerCfg overrides for arm B")
    pp.add_argument("--subject-dir", type=Path, default=None)
    pp.add_argument("--cal-tag", type=str, default=DEFAULT_CAL_TAG)
    pp.add_argument("--iterations", type=int, default=4)
    pp.add_argument("--save-every", type=int, default=2)
    pp.add_argument("--envs", type=int, default=4)
    pp.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    pp.add_argument("--seed", type=int, default=DEFAULT_SEED)
    pp.add_argument("--cuda-graph", action="store_true", default=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command in ("build-commands", "train"):
        spec = build_paired_commands(
            args.subject,
            args.tag,
            shlex.split(args.intervention_args),
            subject_dir=args.subject_dir,
            source_checkpoint=args.source_checkpoint,
            out_a=args.out_a,
            out_b=args.out_b,
            iterations=args.iterations,
            save_every=args.save_every,
            seed=args.seed,
            cal_tag=args.cal_tag,
            preset=args.preset,
            envs=args.envs,
            resume_wm_warmup_iters=args.resume_wm_warmup_iters,
            resume_pi_lr_mult=args.resume_pi_lr_mult,
            resume_reset_pi_opt=args.resume_reset_pi_opt,
            no_compile=args.no_compile,
            no_overlap=args.no_overlap,
        )
        execute = bool(getattr(args, "execute", False))
        res = run_paired_training(spec, execute=execute, manifest_out=args.manifest_out)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "evaluate":
        jobs = build_eval_commands(
            args.subject,
            args.source_checkpoint,
            args.arm_a,
            args.arm_b,
            shlex.split(args.intervention_eval_args),
            subject_dir=args.subject_dir,
            iters=_parse_iters(args.iters),
            cal_tag=args.cal_tag,
            batches=tuple(b.strip() for b in args.batches.split(",") if b.strip()),
        )
        if args.execute:
            env = os.environ.copy()
            env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
            for job in jobs:
                subprocess.run(job["argv"], cwd=str(ROOT), env=env, check=True)
                subprocess.run(job["analyze_argv"], cwd=str(ROOT), env=env, check=True)
        print(json.dumps(jobs, indent=2))
        return 0

    if args.command == "report":
        report = build_paired_report(
            args.subject,
            args.arm_a,
            args.arm_b,
            source_checkpoint=args.source_checkpoint,
            iters=_parse_iters(args.iters),
            last_k=args.last_k,
            parvo_pct=args.parvo_pct,
            parvo_json=args.parvo_json,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "v44_3_paired_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md = format_paired_report_md(report)
        (args.out_dir / "v44_3_paired_report.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    if args.command == "pilot":
        import mjlab.tasks  # noqa: F401
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        import train_multi_shoe as tms

        src_ck = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
        overrides = json.loads(args.override_json)
        if not isinstance(overrides, dict):
            raise ValueError("--override-json must decode to a JSON object")
        if args.subject_dir is None:
            raise ValueError("CLI pilot requires --subject-dir to build the training environment")
        sdir = args.subject_dir.resolve()
        subject_scale = json.loads((sdir / "subject_scale.json").read_text(encoding="utf-8"))
        tms._apply_subject_scale_env(subject_scale)
        train_list, _, fr3_cal_p, dev3_cal_p = tms.resolve_subject_paths(sdir, cal_tag=args.cal_tag)
        fr3_cal = json.loads(fr3_cal_p.read_text(encoding="utf-8"))
        dev3_cal = json.loads(dev3_cal_p.read_text(encoding="utf-8"))
        mount = tms.combined_mount(fr3_cal, dev3_cal)

        cfg = tms.TrainConfig.from_task(tms.TASK_METABOLIC)
        motion = cfg.env.commands["motion"]
        motion.motion_file = str(tms.balance_shoe_clips(train_list, args.work_dir))
        motion.include_phase = False
        motion.compile = False
        motion.bin_fix = True
        tms.apply_shoe_mount(motion.shoes, mount)
        cfg.env.scene.num_envs = args.envs
        cfg.env.auto_reset = False

        agent_cfg = dict(src_ck["cfg"])
        agent_cfg.update(
            buffer_steps=32,
            warmup_steps=6,
            wm_batches=1,
            wm_batch=16,
            pi_batch=8,
            horizon=4,
            compile=False,
            cuda_graph=bool(args.cuda_graph and str(args.device).startswith("cuda")),
            collect_graph=bool(args.cuda_graph and str(args.device).startswith("cuda")),
            overlap_collect=False,
            overlap_wm=False,
            empty_cache=False,
            fused_adam=bool(str(args.device).startswith("cuda")),
            no_sync=bool(str(args.device).startswith("cuda")),
        )
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg.env, device=args.device))
        try:
            report = run_resume_reload_pilot(
                env,
                args.source_checkpoint,
                args.work_dir,
                agent_cfg,
                overrides,
                iterations=args.iterations,
                save_every=args.save_every,
                device=args.device,
                seed=args.seed,
            )
        finally:
            env.close()
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

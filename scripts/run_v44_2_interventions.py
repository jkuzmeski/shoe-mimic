"""Standalone v44.2 Frozen-Actor Single-Mechanism Intervention runner & diagnostic CLI.

Implements all four rows of the v44.2 single-mechanism intervention protocol while preserving
exact baseline parity when all interventions are off:

- Row 1 (Force onset / CoP / z-cal): ``audit-zcal`` and ``rebuild-zcal`` check whether existing
  v42 calibration artifacts predate commit ``628033d`` and rebuild dynamic z-calibration on
  training clips only into a separate calibration tag (never overwriting ``v42``).
- Row 2 (Forefoot lever / MTP / k_shoe): ``audit-mtp`` verifies effective human/shoe springs,
  rest angles, torque-angle units/sign, and zero double counting; ``run --factor k_shoe``
  overrides per-shoe bending stiffness cleanly.
- Row 3 (Ankle work / angular velocity / impedance caps): ``decompose-power`` decomposes phase-grid
  ``Delta P = mean_omega * Delta M + mean_M * Delta omega`` (plus stance-duration work split);
  ``run --factor ankle_gain`` enables opt-in ankle gain overrides and ZOH/damping-cap telemetry.
- Row 4 (Plantarflexor tendon eps0 & soleus-vs-gastroc sharing): ``run --factor pf_eps0``
  propagates plantarflexor ``eps0`` consistently across ``CompliantTendonPhysics``,
  ``ImpedanceMuscleMapper``, and ``TorchMetabolicCost``; ``run --factor sol_gas`` applies
  non-compounding bilateral soleus/gastrocnemius regularization multipliers.

Outputs for every variant are saved under ``logs/subjects/<runner>/v44.2-<factor>-<level>/``
with ``effective-settings.json`` and ``baseline-diff.json``, supporting 8k screening followed
by 7k/7.5k confirmation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muscle_supermimic.tasks.tracking.mdp.metabolics import TENDON_STRAIN_AT_FMAX
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    override_shoe_bending_stiffness,
    verify_mtp_spring_config,
)

FACTORS: tuple[str, ...] = ("baseline", "zcal", "k_shoe", "ankle_gain", "pf_eps0", "sol_gas")
STAGES: tuple[str, ...] = ("screen", "confirm", "all3")
ZCAL_FIX_COMMIT: str = "628033d"
SCREEN_ITERS: dict[str, tuple[int, ...]] = {
    "screen": (8000,),
    "confirm": (7000, 7500),
    "all3": (7000, 7500, 8000),
}


def _git_output(args: list[str], *, repo_root: Path = ROOT) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_commit_timestamp(commit: str, *, repo_root: Path = ROOT) -> tuple[int | None, str | None]:
    out = _git_output(["show", "-s", "--format=%ct %cI %H", commit], repo_root=repo_root)
    if not out:
        return None, None
    parts = out.split()
    if len(parts) < 3:
        return None, None
    return int(parts[0]), parts[1]


def _sanitize_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid empty tag from {value!r}")
    return cleaned


def variant_out_dir(logs_root: Path, runner: str, factor: str, level: str) -> Path:
    """Canonical output directory ``<logs_root>/subjects/<runner>/v44.2-<factor>-<level>``."""
    if factor not in FACTORS:
        raise ValueError(f"Unknown factor {factor!r}; expected one of {FACTORS}")
    return Path(logs_root) / "subjects" / runner.upper() / f"v44.2-{_sanitize_tag(factor)}-{_sanitize_tag(level)}"


def resolve_stage_checkpoints(run_dir: Path, stage: str = "screen") -> list[Path]:
    """Select checkpoints for v44.2 screening (8k) or confirmation (7k, 7.5k) or all 3."""
    if stage not in SCREEN_ITERS:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {tuple(SCREEN_ITERS)}")
    run_dir = Path(run_dir).resolve()
    target_iters = SCREEN_ITERS[stage]
    ckpts: list[Path] = []
    missing: list[str] = []
    for it in target_iters:
        cand = run_dir / f"model_{it:06d}.pt"
        if cand.is_file():
            ckpts.append(cand)
        else:
            missing.append(str(cand))
    if missing:
        raise FileNotFoundError(f"Missing stage={stage!r} checkpoint(s) in {run_dir}: {missing}")
    return ckpts


# ---------------------------------------------------------------------------
# Row 1: Dynamic z-calibration audit & training-only rebuild into new tag
# ---------------------------------------------------------------------------


def audit_zcal_artifacts(
    subject_dir: Path,
    *,
    cal_tag: str = "v42",
    fix_commit: str = ZCAL_FIX_COMMIT,
    repo_root: Path = ROOT,
    fix_timestamp_override: int | None = None,
) -> dict[str, Any]:
    """Audit whether existing tagged calibration artifacts predate commit ``628033d`` and check training-only fits."""
    sdir = Path(subject_dir).resolve()
    cal_dir = sdir / f"shoe_calibrations_{cal_tag}"
    train_list = sdir / f"multi-train-{cal_tag}.txt"
    held_list = sdir / f"multi-held-out-{cal_tag}.txt"

    if fix_timestamp_override is not None:
        fix_ts: int | None = int(fix_timestamp_override)
        fix_iso: str | None = dt.datetime.fromtimestamp(fix_ts, tz=dt.timezone.utc).isoformat()
    else:
        fix_ts, fix_iso = _git_commit_timestamp(fix_commit, repo_root=repo_root)

    shoes_audit: dict[str, dict[str, Any]] = {}
    any_predates = False
    any_heldout_leak = False
    for shoe in ("FR3", "Dev3"):
        summary_path = cal_dir / f"{shoe}_summary.json"
        if not summary_path.is_file():
            shoes_audit[shoe] = {"exists": False, "path": str(summary_path)}
            continue
        mtime = float(summary_path.stat().st_mtime)
        mtime_iso = dt.datetime.fromtimestamp(mtime, tz=dt.timezone.utc).isoformat()
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        fit_clips = [str(p) for p in data.get("fit_clips", [])]
        heldout_in_fit = [
            p for p in fit_clips if "/held-out/" in p.replace("\\", "/").lower() or "held_out" in p.lower()
        ]
        predates = bool(fix_ts is not None and mtime < float(fix_ts))
        any_predates |= predates
        any_heldout_leak |= bool(heldout_in_fit)
        metrics = data.get("prescribed_replay_metrics", {})
        shoes_audit[shoe] = {
            "exists": True,
            "path": str(summary_path),
            "mtime_epoch": mtime,
            "mtime_utc": mtime_iso,
            "predates_fix_commit": predates,
            "delta_from_fix_s": round(mtime - float(fix_ts), 2) if fix_ts is not None else None,
            "attachment_mode": data.get("attachment_mode"),
            "motion_root_z_shift_m": data.get("motion_root_z_shift_m"),
            "motion_root_z_shift_mm": (
                round(float(data["motion_root_z_shift_m"]) * 1e3, 3)
                if data.get("motion_root_z_shift_m") is not None
                else None
            ),
            "motion_root_z_shift_by_trial_mm": {
                k: round(float(v) * 1e3, 3) for k, v in (data.get("motion_root_z_shift_by_trial_m") or {}).items()
            },
            "n_fit_clips": len(fit_clips),
            "fit_clips_training_only": len(heldout_in_fit) == 0,
            "heldout_fit_clips": heldout_in_fit,
            "prescribed_replay_metrics": {
                side: {
                    "fz_rmse_after_n": m.get("fz_rmse_after_n"),
                    "td_err_ms": m.get("td_err_ms"),
                    "to_err_ms": m.get("to_err_ms"),
                    "ct_sim_ms": m.get("ct_sim_ms"),
                    "ct_meas_ms": m.get("ct_meas_ms"),
                    "force_invalid_count": m.get("force_invalid_count"),
                    "force_limited_count": m.get("force_limited_count"),
                }
                for side, m in metrics.items()
                if isinstance(m, dict)
            },
        }

    return {
        "subject_dir": str(sdir),
        "cal_tag": cal_tag,
        "fix_commit": fix_commit,
        "fix_commit_timestamp": fix_ts,
        "fix_commit_utc": fix_iso,
        "train_list_exists": train_list.is_file(),
        "held_list_exists": held_list.is_file(),
        "any_predates_fix_commit": any_predates,
        "any_heldout_leak_in_fit": any_heldout_leak,
        "rebuild_recommended": bool(any_predates or any_heldout_leak),
        "shoes": shoes_audit,
    }


def _read_clip_list(path: Path) -> list[Path]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return [Path(ln) for ln in lines]


def _copy_clip_tree_for_tag(
    src_clips: list[Path],
    subject_dir: Path,
    source_tag: str,
    new_tag: str,
) -> list[Path]:
    """Clone source calibrated clips into ``calibrated_<new_tag>/`` without touching ``calibrated_<source_tag>/``."""
    src_root = (subject_dir / f"calibrated_{source_tag}").resolve()
    dst_root = (subject_dir / f"calibrated_{new_tag}").resolve()
    if dst_root == src_root:
        raise ValueError(f"Refusing to overwrite source calibration directory {src_root}")
    out_paths: list[Path] = []
    for src in src_clips:
        src_res = src.resolve()
        try:
            rel = src_res.relative_to(src_root)
        except ValueError:
            # Preserve shoe/split/tag/file tail if clips came from another root.
            parts = src_res.parts
            idx = next((i for i, p in enumerate(parts) if p.lower() in ("fr3", "dev3")), max(len(parts) - 4, 0))
            rel = Path(*parts[idx:])
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_res, dst)
        for suffix in (".grf.json", ".qc.json"):
            sidecar = src_res.with_suffix(suffix)
            if sidecar.is_file():
                shutil.copy2(sidecar, dst.with_suffix(suffix))
        out_paths.append(dst.resolve())
    return out_paths


def rebuild_zcal_for_tag(
    subject_dir: Path,
    *,
    source_tag: str = "v42",
    new_tag: str = "v44_2_zcal",
    canonical_mounts: Path | None = None,
    timing_weight_n_per_ms: float = 25.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Rebuild dynamic z-calibration using ``ingest_subject.align_canonical_shoe_motion`` on training clips only.

    Writes new calibrated clips, calibration JSONs, and manifests under ``new_tag`` while
    leaving ``source_tag`` (e.g. ``v42``) strictly untouched.
    """
    sdir = Path(subject_dir).resolve()
    new_tag = _sanitize_tag(new_tag)
    if new_tag.lower() == source_tag.strip().lower():
        raise ValueError(f"new_tag ({new_tag!r}) must differ from source_tag ({source_tag!r}); never overwrite {source_tag!r}")

    src_train_list = sdir / f"multi-train-{source_tag}.txt"
    src_held_list = sdir / f"multi-held-out-{source_tag}.txt"
    scale_path = sdir / "subject_scale.json"
    for req in (src_train_list, src_held_list, scale_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source file for z-cal rebuild: {req}")

    src_train = _read_clip_list(src_train_list)
    src_held = _read_clip_list(src_held_list)
    dst_cal_dir = sdir / f"shoe_calibrations_{new_tag}"
    dst_train_list = sdir / f"multi-train-{new_tag}.txt"
    dst_held_list = sdir / f"multi-held-out-{new_tag}.txt"

    plan = {
        "subject_dir": str(sdir),
        "source_tag": source_tag,
        "new_tag": new_tag,
        "n_train_clips": len(src_train),
        "n_held_out_clips": len(src_held),
        "allow_heldout_fallback": False,
        "dynamic_column_bed": True,
        "timing_weight_n_per_ms": float(timing_weight_n_per_ms),
        "dst_cal_dir": str(dst_cal_dir),
        "dst_train_list": str(dst_train_list),
        "dst_held_list": str(dst_held_list),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return plan

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import ingest_subject

    canon_path = canonical_mounts or ingest_subject.DEFAULT_CANONICAL_MOUNTS
    canonical_manifest = json.loads(Path(canon_path).read_text(encoding="utf-8"))
    scale_dict = json.loads(scale_path.read_text(encoding="utf-8"))

    dst_train = _copy_clip_tree_for_tag(src_train, sdir, source_tag, new_tag)
    dst_held = _copy_clip_tree_for_tag(src_held, sdir, source_tag, new_tag)

    dst_cal_dir.mkdir(parents=True, exist_ok=True)
    src_cal_dir = sdir / f"shoe_calibrations_{source_tag}"
    shoe_results: dict[str, dict[str, Any]] = {}
    for shoe in ("FR3", "Dev3"):
        tag_sub = f"/{shoe.lower()}/"
        shoe_train = [p for p in dst_train if tag_sub in str(p).replace("\\", "/").lower()]
        shoe_held = [p for p in dst_held if tag_sub in str(p).replace("\\", "/").lower()]
        if not shoe_train:
            raise ValueError(f"No training clips found for {shoe} in {src_train_list}")
        cal_out = dst_cal_dir / f"{shoe}_summary.json"
        new_sum = ingest_subject.align_canonical_shoe_motion(
            scale_dict,
            canonical_manifest["shoes"][shoe],
            shoe,
            shoe_train,
            shoe_train + shoe_held,
            cal_out,
            dynamic_column_bed=True,
            timing_weight_n_per_ms=float(timing_weight_n_per_ms),
            allow_heldout_fallback=False,
        )
        old_cal_path = src_cal_dir / f"{shoe}_summary.json"
        old_sum = json.loads(old_cal_path.read_text(encoding="utf-8")) if old_cal_path.is_file() else {}
        old_z = old_sum.get("motion_root_z_shift_m")
        new_z = new_sum.get("motion_root_z_shift_m")
        old_trials = old_sum.get("motion_root_z_shift_by_trial_m") or {}
        new_trials = new_sum.get("motion_root_z_shift_by_trial_m") or {}
        shoe_results[shoe] = {
            "summary_path": str(cal_out.resolve()),
            "old_root_z_shift_mm": round(float(old_z) * 1e3, 3) if old_z is not None else None,
            "new_root_z_shift_mm": round(float(new_z) * 1e3, 3) if new_z is not None else None,
            "delta_root_z_shift_mm": (
                round((float(new_z) - float(old_z)) * 1e3, 3) if (old_z is not None and new_z is not None) else None
            ),
            "delta_by_trial_mm": {
                tr: round((float(new_trials[tr]) - float(old_trials[tr])) * 1e3, 3)
                for tr in sorted(set(old_trials) & set(new_trials))
            },
            "fit_clips": new_sum.get("fit_clips", []),
            "prescribed_replay_metrics": new_sum.get("prescribed_replay_metrics", {}),
        }

    dst_train_list.write_text("\n".join(str(p) for p in dst_train) + "\n", encoding="utf-8")
    dst_held_list.write_text("\n".join(str(p) for p in dst_held) + "\n", encoding="utf-8")
    plan["shoes"] = shoe_results
    report_path = dst_cal_dir / "zcal_rebuild_report.json"
    report_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    plan["report_path"] = str(report_path.resolve())
    return plan


# ---------------------------------------------------------------------------
# Row 2: Per-shoe bending stiffness CLI parsing
# ---------------------------------------------------------------------------


def parse_k_shoe_overrides(specs: list[str]) -> dict[str, float] | float:
    """Parse ``--k-shoe`` arguments like ``['FR3=6.7', 'Dev3=10.3']`` or ``['8.0']``."""
    if not specs:
        raise ValueError("Expected at least one --k-shoe value (e.g. 'FR3=6.7' 'Dev3=10.3' or '8.0')")
    if len(specs) == 1 and "=" not in specs[0]:
        val = float(specs[0])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"k_shoe must be finite and >= 0, got {specs[0]!r}")
        return val
    out: dict[str, float] = {}
    for item in specs:
        if "=" not in item:
            raise ValueError(f"Mixed scalar and named --k-shoe specs; use SHOE=VALUE (got {item!r})")
        name, raw = item.split("=", 1)
        name = name.strip()
        val = float(raw.strip())
        if not name or not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid --k-shoe entry {item!r}")
        out[name] = val
    return out


# ---------------------------------------------------------------------------
# Row 3: Exact phase-grid Delta power decomposition
# ---------------------------------------------------------------------------


def _resample_to_grid(y: np.ndarray, n_grid: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"Expected 1D curve with >= 2 samples, got shape {arr.shape}")
    if len(arr) == n_grid:
        return arr.copy()
    x_src = np.linspace(0.0, 1.0, len(arr))
    x_dst = np.linspace(0.0, 1.0, n_grid)
    return np.interp(x_dst, x_src, arr)


def decompose_power_delta(
    moment_a: np.ndarray,
    omega_a: np.ndarray,
    moment_b: np.ndarray,
    omega_b: np.ndarray,
    *,
    n_grid: int = 101,
    duration_a_s: float | None = None,
    duration_b_s: float | None = None,
) -> dict[str, Any]:
    """Decompose ``Delta P = P_b - P_a`` on a common phase grid into moment and angular-velocity terms.

    Exact pointwise identity:
        ``Delta P(s) = mean_omega(s) * Delta M(s) + mean_M(s) * Delta omega(s)``
    where ``mean_M = 0.5 * (M_a + M_b)``, ``mean_omega = 0.5 * (omega_a + omega_b)``,
    ``Delta M = M_b - M_a``, and ``Delta omega = omega_b - omega_a``.
    If ``duration_a_s`` and ``duration_b_s`` are supplied, also reports the exact integrated work
    decomposition ``Delta W = mean_T * Delta P_bar + mean_P_bar * Delta T``.
    """
    if n_grid < 4:
        raise ValueError(f"n_grid must be >= 4, got {n_grid}")
    m_a = _resample_to_grid(moment_a, n_grid)
    w_a = _resample_to_grid(omega_a, n_grid)
    m_b = _resample_to_grid(moment_b, n_grid)
    w_b = _resample_to_grid(omega_b, n_grid)
    if not (np.isfinite(m_a).all() and np.isfinite(w_a).all() and np.isfinite(m_b).all() and np.isfinite(w_b).all()):
        raise ValueError("Input moment and angular-velocity curves must be finite")

    phase = np.linspace(0.0, 1.0, n_grid)
    p_a = m_a * w_a
    p_b = m_b * w_b
    delta_p = p_b - p_a

    mean_m = 0.5 * (m_a + m_b)
    mean_w = 0.5 * (w_a + w_b)
    delta_m = m_b - m_a
    delta_w = w_b - w_a

    term_moment = mean_w * delta_m  # mean_omega * delta_M
    term_omega = mean_m * delta_w  # mean_M * delta_omega
    residual = delta_p - (term_moment + term_omega)

    def _window_stats(lo: float, hi: float) -> dict[str, float]:
        mask = (phase >= lo - 1e-12) & (phase <= hi + 1e-12)
        ph = phase[mask]
        dp_int = float(np.trapezoid(delta_p[mask], ph))
        tm_int = float(np.trapezoid(term_moment[mask], ph))
        tw_int = float(np.trapezoid(term_omega[mask], ph))
        pa_pos = float(np.trapezoid(np.maximum(p_a[mask], 0.0), ph))
        pb_pos = float(np.trapezoid(np.maximum(p_b[mask], 0.0), ph))
        pa_neg = float(np.trapezoid(np.minimum(p_a[mask], 0.0), ph))
        pb_neg = float(np.trapezoid(np.minimum(p_b[mask], 0.0), ph))
        denom_l1 = float(np.trapezoid(np.abs(term_moment[mask]) + np.abs(term_omega[mask]), ph))
        return {
            "delta_power_phase_int": dp_int,
            "moment_term_phase_int": tm_int,
            "omega_term_phase_int": tw_int,
            "identity_residual": dp_int - (tm_int + tw_int),
            "delta_pos_power_phase_int": pb_pos - pa_pos,
            "delta_neg_power_phase_int": pb_neg - pa_neg,
            "moment_l1_share": float(np.trapezoid(np.abs(term_moment[mask]), ph) / max(denom_l1, 1e-12)),
            "omega_l1_share": float(np.trapezoid(np.abs(term_omega[mask]), ph) / max(denom_l1, 1e-12)),
            "delta_m_rms": float(np.sqrt(np.mean(delta_m[mask] ** 2))),
            "delta_omega_rms": float(np.sqrt(np.mean(delta_w[mask] ** 2))),
        }

    full = _window_stats(0.0, 1.0)
    thirds = {
        "early_0_33": _window_stats(0.0, 1.0 / 3.0),
        "mid_33_67": _window_stats(1.0 / 3.0, 2.0 / 3.0),
        "late_67_100": _window_stats(2.0 / 3.0, 1.0),
    }

    work_split = None
    if duration_a_s is not None and duration_b_s is not None:
        ta, tb = float(duration_a_s), float(duration_b_s)
        if ta <= 0.0 or tb <= 0.0 or not (np.isfinite(ta) and np.isfinite(tb)):
            raise ValueError(f"Stance durations must be finite and > 0, got ({ta}, {tb})")
        pa_bar = float(np.trapezoid(p_a, phase))
        pb_bar = float(np.trapezoid(p_b, phase))
        wa_net = pa_bar * ta
        wb_net = pb_bar * tb
        mean_t = 0.5 * (ta + tb)
        delta_t = tb - ta
        mean_p = 0.5 * (pa_bar + pb_bar)
        work_moment = mean_t * full["moment_term_phase_int"]
        work_omega = mean_t * full["omega_term_phase_int"]
        work_duration = mean_p * delta_t
        work_split = {
            "duration_a_s": ta,
            "duration_b_s": tb,
            "delta_duration_s": delta_t,
            "work_a_net": wa_net,
            "work_b_net": wb_net,
            "delta_work_net": wb_net - wa_net,
            "moment_work_component": work_moment,
            "omega_work_component": work_omega,
            "duration_work_component": work_duration,
            "identity_residual": (wb_net - wa_net) - (work_moment + work_omega + work_duration),
        }

    return {
        "n_grid": int(n_grid),
        "max_abs_identity_residual": float(np.max(np.abs(residual))),
        "full": full,
        "thirds": thirds,
        "work_duration_decomposition": work_split,
        "curves": {
            "phase": phase.tolist(),
            "p_a": p_a.tolist(),
            "p_b": p_b.tolist(),
            "delta_p": delta_p.tolist(),
            "mean_omega_x_delta_M": term_moment.tolist(),
            "mean_M_x_delta_omega": term_omega.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Variant settings, baseline diffs, and runtime override application
# ---------------------------------------------------------------------------


def build_effective_settings(
    *,
    runner: str,
    factor: str,
    level: str,
    cal_tag: str = "v42",
    stage: str = "screen",
    checkpoints: list[Path] | None = None,
    k_shoe_override: dict[str, float] | float | None = None,
    human_mtp_stiffness_nm_rad: float | None = None,
    ankle_gain_multiplier: float = 1.0,
    ankle_kp_multiplier: float | None = None,
    ankle_kd_multiplier: float | None = None,
    ankle_telemetry: bool = False,
    plantarflexor_eps0: float | None = None,
    soleus_multiplier: float = 1.0,
    gastroc_multiplier: float = 1.0,
    eval_all: bool = False,
    eval_swap: bool = False,
    disable_clip_phase: bool = True,
) -> dict[str, Any]:
    """Validate single-mechanism discipline and build a JSON-serializable effective settings dict."""
    if factor not in FACTORS:
        raise ValueError(f"Unknown factor {factor!r}; expected one of {FACTORS}")

    kp_eff = float(ankle_gain_multiplier if ankle_kp_multiplier is None else ankle_kp_multiplier)
    kd_eff = float(ankle_gain_multiplier if ankle_kd_multiplier is None else ankle_kd_multiplier)
    sol_eff = float(soleus_multiplier)
    gas_eff = float(gastroc_multiplier)

    # Single-factor guard: reject mixing unrelated intervention knobs in one v44.2 variant.
    has_k_shoe = k_shoe_override is not None or human_mtp_stiffness_nm_rad is not None
    has_ankle = kp_eff != 1.0 or kd_eff != 1.0
    has_pf_eps0 = plantarflexor_eps0 is not None
    has_sol_gas = sol_eff != 1.0 or gas_eff != 1.0

    active = {
        "k_shoe": has_k_shoe,
        "ankle_gain": has_ankle,
        "pf_eps0": has_pf_eps0,
        "sol_gas": has_sol_gas,
    }
    disallowed = [name for name, on in active.items() if on and name != factor]
    if disallowed:
        raise ValueError(
            f"v44.2 single-mechanism discipline violated: factor={factor!r} cannot combine overrides for {disallowed}"
        )

    return {
        "schema": "v44.2_effective_settings_1",
        "runner": runner.upper(),
        "factor": factor,
        "level": level,
        "stage": stage,
        "git_rev": _git_output(["rev-parse", "--short", "HEAD"]),
        "checkpoints": [str(Path(c).resolve()) for c in (checkpoints or [])],
        "cal_tag": cal_tag,
        "disable_clip_phase": bool(disable_clip_phase),
        "eval_all": bool(eval_all),
        "eval_swap": bool(eval_swap),
        "allocator_base": {
            "recruitment_knee_target": 0.0,
            "recruitment_bi_multiplier": 1.0,
            "recruitment_soleus_multiplier": sol_eff,
            "recruitment_gastroc_multiplier": gas_eff,
        },
        "mtp_spring": {
            "k_shoe_override_nm_rad": k_shoe_override,
            "human_mtp_stiffness_override_nm_rad": human_mtp_stiffness_nm_rad,
        },
        "ankle_impedance": {
            "ankle_gain_multiplier": float(ankle_gain_multiplier),
            "ankle_kp_multiplier": kp_eff,
            "ankle_kd_multiplier": kd_eff,
            "ankle_telemetry": bool(ankle_telemetry or factor == "ankle_gain"),
        },
        "tendon": {
            "base_eps0": float(TENDON_STRAIN_AT_FMAX),
            "plantarflexor_eps0": None if plantarflexor_eps0 is None else float(plantarflexor_eps0),
        },
    }


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def compute_settings_diff(baseline_settings: dict[str, Any], variant_settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a structured diff of settings keys that changed relative to baseline."""
    ignore = {"factor", "level", "git_rev", "schema"}
    b_flat = _flatten_dict(baseline_settings)
    v_flat = _flatten_dict(variant_settings)
    diff: dict[str, dict[str, Any]] = {}
    for key in sorted(set(b_flat) | set(v_flat)):
        if key in ignore:
            continue
        bv = b_flat.get(key)
        vv = v_flat.get(key)
        if bv != vv:
            diff[key] = {"baseline": bv, "variant": vv}
    return diff


def compute_metrics_diff(baseline_summary: dict[str, Any], variant_summary: dict[str, Any]) -> dict[str, Any]:
    """Compare a v44.2 variant summary against its matched baseline summary."""
    diff: dict[str, Any] = {"scalar_deltas": {}, "per_checkpoint_deltas": {}, "safety_checks": {}}
    for key in ("norm_return_mean", "mpjpe_mm_mean", "fz_rmse_n_mean", "n_failed_total"):
        bv = baseline_summary.get(key)
        vv = variant_summary.get(key)
        if bv is not None and vv is not None:
            diff["scalar_deltas"][key] = {
                "baseline": bv,
                "variant": vv,
                "delta": round(float(vv) - float(bv), 6),
            }

    b_ckpts = baseline_summary.get("checkpoints_detail") or {}
    v_ckpts = variant_summary.get("checkpoints_detail") or {}
    shared = sorted(set(b_ckpts) & set(v_ckpts))
    added_failures = 0
    added_speed_flags = 0
    for ck in shared:
        bc, vc = b_ckpts[ck], v_ckpts[ck]
        entry: dict[str, Any] = {}
        for field in ("norm_return", "mpjpe_mm", "fz_rmse_n", "n_failed", "n_speed_drift_flagged"):
            if field in bc and field in vc and bc[field] is not None and vc[field] is not None:
                delta = float(vc[field]) - float(bc[field])
                entry[field] = {"baseline": bc[field], "variant": vc[field], "delta": round(delta, 6)}
                if field == "n_failed" and delta > 0:
                    added_failures += int(delta)
                if field == "n_speed_drift_flagged" and delta > 0:
                    added_speed_flags += int(delta)
        diff["per_checkpoint_deltas"][ck] = entry

    diff["safety_checks"] = {
        "n_shared_checkpoints": len(shared),
        "added_failures": added_failures,
        "added_speed_drift_flags": added_speed_flags,
        "no_added_failures": added_failures == 0,
        "no_added_speed_flags": added_speed_flags == 0,
    }
    return diff


def apply_v44_2_runtime_overrides(runner: Any, settings: dict[str, Any]) -> dict[str, Any]:
    """Apply active v44.2 runtime overrides after ``runner.load()`` and before ``evaluate()``."""
    applied: dict[str, Any] = {}
    imp = getattr(runner, "impedance", None)
    cmd = getattr(runner, "cmd", None)

    alloc = settings["allocator_base"]
    sol_m = float(alloc["recruitment_soleus_multiplier"])
    gas_m = float(alloc["recruitment_gastroc_multiplier"])
    if imp is not None and (sol_m != 1.0 or gas_m != 1.0):
        applied["soleus_gastroc"] = imp.set_soleus_gastroc_multipliers(
            soleus_multiplier=sol_m,
            gastroc_multiplier=gas_m,
        )

    ank = settings["ankle_impedance"]
    kp_m = float(ank["ankle_kp_multiplier"])
    kd_m = float(ank["ankle_kd_multiplier"])
    if imp is not None and (kp_m != 1.0 or kd_m != 1.0):
        applied["ankle_gain"] = imp.set_ankle_gain_override(
            float(ank["ankle_gain_multiplier"]),
            kp_multiplier=kp_m,
            kd_multiplier=kd_m,
        )
    if imp is not None and bool(ank.get("ankle_telemetry", False)):
        imp.enable_ankle_telemetry(True, reset=True)
        applied["ankle_telemetry_enabled"] = True

    pf_eps0 = settings["tendon"]["plantarflexor_eps0"]
    if pf_eps0 is not None:
        tendon_applied: dict[str, Any] = {}
        if cmd is not None and getattr(cmd, "compliant_tendons", None) is not None:
            tendon_applied["compliant_tendon_physics"] = cmd.compliant_tendons.set_plantarflexor_strain_at_fmax(pf_eps0)
        if imp is not None:
            tendon_applied["impedance_mapper"] = imp.set_plantarflexor_tendon_eps0(pf_eps0)
        if cmd is not None and getattr(cmd, "heads", None) is not None and getattr(cmd.heads, "metabolics", None) is not None:
            tendon_applied["torch_metabolics"] = cmd.heads.metabolics.set_plantarflexor_strain_at_fmax(pf_eps0)
        applied["plantarflexor_eps0"] = tendon_applied

    return applied


def run_frozen_variant(
    *,
    subject_dir: Path,
    run_dir: Path,
    logs_root: Path,
    factor: str,
    level: str,
    cal_tag: str = "v42",
    stage: str = "screen",
    checkpoints: list[Path] | None = None,
    k_shoe_override: dict[str, float] | float | None = None,
    human_mtp_stiffness_nm_rad: float | None = None,
    ankle_gain_multiplier: float = 1.0,
    ankle_kp_multiplier: float | None = None,
    ankle_kd_multiplier: float | None = None,
    ankle_telemetry: bool = False,
    plantarflexor_eps0: float | None = None,
    soleus_multiplier: float = 1.0,
    gastroc_multiplier: float = 1.0,
    eval_all: bool = False,
    eval_swap: bool = False,
    baseline_dir: Path | None = None,
    device: str = "cuda:0",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one v44.2 frozen-actor intervention variant and save settings, metrics, and baseline diff."""
    sdir = Path(subject_dir).resolve()
    runner_name = sdir.name.upper()
    out_dir = variant_out_dir(logs_root, runner_name, factor, level)
    ckpts = [Path(c).resolve() for c in checkpoints] if checkpoints else resolve_stage_checkpoints(run_dir, stage)

    settings = build_effective_settings(
        runner=runner_name,
        factor=factor,
        level=level,
        cal_tag=cal_tag,
        stage=stage,
        checkpoints=ckpts,
        k_shoe_override=k_shoe_override,
        human_mtp_stiffness_nm_rad=human_mtp_stiffness_nm_rad,
        ankle_gain_multiplier=ankle_gain_multiplier,
        ankle_kp_multiplier=ankle_kp_multiplier,
        ankle_kd_multiplier=ankle_kd_multiplier,
        ankle_telemetry=ankle_telemetry,
        plantarflexor_eps0=plantarflexor_eps0,
        soleus_multiplier=soleus_multiplier,
        gastroc_multiplier=gastroc_multiplier,
        eval_all=eval_all,
        eval_swap=eval_swap,
        disable_clip_phase=True,
    )

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_multi_shoe as tms

    train_list, held_list, fr3_cal_path, dev3_cal_path = tms.resolve_subject_paths(sdir, cal_tag=cal_tag)
    fr3_cal = json.loads(fr3_cal_path.read_text(encoding="utf-8"))
    dev3_cal = json.loads(dev3_cal_path.read_text(encoding="utf-8"))
    subject_scale = json.loads((sdir / "subject_scale.json").read_text(encoding="utf-8"))

    mount = tms.swapped_mount(fr3_cal, dev3_cal) if eval_swap else tms.combined_mount(fr3_cal, dev3_cal)
    if k_shoe_override is not None or human_mtp_stiffness_nm_rad is not None:
        mount = override_shoe_bending_stiffness(
            mount,
            {} if k_shoe_override is None else k_shoe_override,
            human_mtp_stiffness_nm_rad=human_mtp_stiffness_nm_rad,
        )
    mtp_audit = verify_mtp_spring_config(mount)
    if not mtp_audit["all_checks_passed"]:
        raise RuntimeError(f"MTP spring verification failed: {mtp_audit}")

    settings["resolved_paths"] = {
        "subject_dir": str(sdir),
        "train_list": str(train_list),
        "held_list": str(held_list),
        "fr3_calibration": str(fr3_cal_path),
        "dev3_calibration": str(dev3_cal_path),
        "out_dir": str(out_dir.resolve()),
    }
    settings["mtp_spring_verification"] = mtp_audit

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "effective-settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    baseline_settings = build_effective_settings(
        runner=runner_name,
        factor="baseline",
        level="control",
        cal_tag="v42",
        stage=stage,
        checkpoints=ckpts,
        eval_all=eval_all,
        eval_swap=eval_swap,
        disable_clip_phase=True,
    )
    settings_diff = compute_settings_diff(baseline_settings, settings)
    diff_payload: dict[str, Any] = {"settings_diff": settings_diff}

    if dry_run:
        (out_dir / "baseline-diff.json").write_text(json.dumps(diff_payload, indent=2) + "\n", encoding="utf-8")
        return {"out_dir": str(out_dir.resolve()), "settings": settings, "baseline_diff": diff_payload, "dry_run": True}

    from analyze_metabolics import analyze_rollout, average_metabolics_reports
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build, evaluate

    clip_list = tms.write_all_clips_list(train_list, held_list, out_dir) if (eval_all or eval_swap) else held_list
    swap_meta: dict[str, Any] = {}
    if eval_swap:
        clip_list, shift_info = tms.prepare_swapped_clips(clip_list, out_dir, fr3_cal, dev3_cal)
        swap_meta = {"eval_swap": True, "swap_datum_adjustment": shift_info}

    scale = SubjectScale.from_dict(subject_scale)
    ckpt_details: dict[str, dict[str, Any]] = {}
    metab_reports: list[dict[str, Any]] = []

    for ckpt in ckpts:
        sub_out = out_dir / ckpt.stem
        sub_out.mkdir(parents=True, exist_ok=True)
        env_yaml = ckpt.parent / "params" / "env.yaml"
        env, runner = build(
            tms.TASK,
            str(clip_list),
            device,
            shoe_mount=mount,
            subject_scale=subject_scale,
            env_yaml=env_yaml,
        )
        try:
            if hasattr(runner.cmd.heads, "include_phase"):
                runner.cmd.heads.include_phase = False
            runner.load(str(ckpt), load_cfg={"actor": True})
            if runner.impedance is not None:
                runner.apply_recruitment_overrides(knee_target=0.0, bi_multiplier=1.0)
            applied_overrides = apply_v44_2_runtime_overrides(runner, settings)
            live_mtp = runner.cmd.shoe_contact.mtp_spring_summary() if runner.cmd.shoe_contact is not None else None
            rollout_path = sub_out / "holdout-rollout.npz"
            ev_summary = evaluate(env, runner, record=str(rollout_path))
            ankle_telem = (
                runner.impedance.ankle_telemetry_summary()
                if (runner.impedance is not None and settings["ankle_impedance"]["ankle_telemetry"])
                else None
            )
        finally:
            env.close()

        metab = analyze_rollout(rollout_path, subject_scale=scale, out_dir=sub_out / "metabolics")
        metab_reports.append(metab)
        n_speed_flags = sum(
            int(shoe_data.get("umberger2010_uchida2016", {}).get("n_speed_drift_flagged", 0))
            for shoe_data in metab.get("by_shoe", {}).values()
        )
        per_ckpt_report = {
            "checkpoint": str(ckpt),
            "applied_overrides": applied_overrides,
            "live_mtp_springs": live_mtp,
            "ankle_telemetry": ankle_telem,
            "evaluation": ev_summary,
            "n_speed_drift_flagged": n_speed_flags,
            **swap_meta,
        }
        (sub_out / "holdout-metrics.json").write_text(json.dumps(per_ckpt_report, indent=2) + "\n", encoding="utf-8")
        ckpt_details[ckpt.stem] = {
            "norm_return": ev_summary.get("norm_return"),
            "mpjpe_mm": ev_summary.get("mpjpe_mm"),
            "fz_rmse_n": ev_summary.get("fz_rmse_n"),
            "n_failed": ev_summary.get("n_failed", 0),
            "failed": ev_summary.get("failed", []),
            "n_speed_drift_flagged": n_speed_flags,
            "ankle_telemetry": ankle_telem,
            "metabolics_comparison": metab.get("comparison_dev3_vs_fr3", {}),
        }

    avg_metab = (
        average_metabolics_reports(metab_reports, out_dir=out_dir / "metabolics")
        if len(metab_reports) > 1
        else metab_reports[0]
    )
    variant_summary = {
        "schema": "v44.2_variant_summary_1",
        "runner": runner_name,
        "factor": factor,
        "level": level,
        "stage": stage,
        "n_checkpoints": len(ckpts),
        "norm_return_mean": float(np.mean([v["norm_return"] for v in ckpt_details.values()])),
        "mpjpe_mm_mean": float(np.mean([v["mpjpe_mm"] for v in ckpt_details.values()])),
        "fz_rmse_n_mean": float(
            np.mean([v["fz_rmse_n"] for v in ckpt_details.values() if v.get("fz_rmse_n") is not None])
        )
        if any(v.get("fz_rmse_n") is not None for v in ckpt_details.values())
        else None,
        "n_failed_total": int(sum(int(v["n_failed"]) for v in ckpt_details.values())),
        "checkpoints_detail": ckpt_details,
        "metabolics": {k: v for k, v in avg_metab.items() if k != "per_clip"},
    }
    (out_dir / "variant-summary.json").write_text(json.dumps(variant_summary, indent=2) + "\n", encoding="utf-8")

    bdir = baseline_dir or (Path(logs_root) / "subjects" / runner_name / "v44.2-baseline-control")
    if bdir.is_dir() and (bdir / "variant-summary.json").is_file() and bdir.resolve() != out_dir.resolve():
        base_sum = json.loads((bdir / "variant-summary.json").read_text(encoding="utf-8"))
        if (bdir / "effective-settings.json").is_file():
            base_set = json.loads((bdir / "effective-settings.json").read_text(encoding="utf-8"))
            diff_payload["settings_diff"] = compute_settings_diff(base_set, settings)
        diff_payload["baseline_dir"] = str(bdir.resolve())
        diff_payload["metrics_diff"] = compute_metrics_diff(base_sum, variant_summary)

    (out_dir / "baseline-diff.json").write_text(json.dumps(diff_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out_dir.resolve()),
        "settings": settings,
        "summary": variant_summary,
        "baseline_diff": diff_payload,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_az = sub.add_parser("audit-zcal", help="Row 1: audit whether v42 calibration predates commit 628033d")
    p_az.add_argument("--subject-dir", type=Path, required=True)
    p_az.add_argument("--cal-tag", type=str, default="v42")
    p_az.add_argument("--fix-commit", type=str, default=ZCAL_FIX_COMMIT)
    p_az.add_argument("--out", type=Path, default=None)

    p_rz = sub.add_parser("rebuild-zcal", help="Row 1: rebuild dynamic z-cal on training clips only into a new tag")
    p_rz.add_argument("--subject-dir", type=Path, required=True)
    p_rz.add_argument("--source-tag", type=str, default="v42")
    p_rz.add_argument("--new-tag", type=str, default="v44_2_zcal")
    p_rz.add_argument("--canonical-mounts", type=Path, default=None)
    p_rz.add_argument("--timing-weight", type=float, default=25.0)
    p_rz.add_argument("--dry-run", action="store_true")

    p_mtp = sub.add_parser("audit-mtp", help="Row 2: verify MTP human/shoe springs, rest angles, units/sign, no double counting")
    p_mtp.add_argument("--subject-dir", type=Path, required=True)
    p_mtp.add_argument("--cal-tag", type=str, default="v42")
    p_mtp.add_argument("--k-shoe", nargs="+", default=None, help="Optional preview override (e.g. FR3=6.7 Dev3=10.3)")
    p_mtp.add_argument("--human-mtp-stiffness", type=float, default=None)
    p_mtp.add_argument("--out", type=Path, default=None)

    p_dp = sub.add_parser("decompose-power", help="Row 3: phase-grid Delta P = mean_omega*Delta M + mean_M*Delta omega")
    p_dp.add_argument("--input-npz", type=Path, required=True, help="NPZ with moment_a, omega_a, moment_b, omega_b")
    p_dp.add_argument("--n-grid", type=int, default=101)
    p_dp.add_argument("--duration-a-s", type=float, default=None)
    p_dp.add_argument("--duration-b-s", type=float, default=None)
    p_dp.add_argument("--out", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run one v44.2 frozen-actor single-mechanism variant")
    p_run.add_argument("--subject-dir", type=Path, required=True)
    p_run.add_argument("--run-dir", type=Path, required=True, help="Trained v43 run dir holding model_*.pt")
    p_run.add_argument("--logs-root", type=Path, default=ROOT / "logs")
    p_run.add_argument("--factor", choices=FACTORS, required=True)
    p_run.add_argument("--level", type=str, required=True, help="Short level label (e.g. control, 0p033, 1p25)")
    p_run.add_argument("--cal-tag", type=str, default="v42")
    p_run.add_argument("--stage", choices=STAGES, default="screen", help="screen=8k, confirm=7k+7.5k, all3=7k+7.5k+8k")
    p_run.add_argument("--checkpoints", type=Path, nargs="+", default=None)
    p_run.add_argument("--k-shoe", nargs="+", default=None, help="Row 2: per-shoe bending stiffness [Nm/rad]")
    p_run.add_argument("--human-mtp-stiffness", type=float, default=None, help="Row 2: human passive MTP stiffness [Nm/rad]")
    p_run.add_argument("--ankle-gain-mult", type=float, default=1.0, help="Row 3: bilateral ankle kp+kd gain multiplier")
    p_run.add_argument("--ankle-kp-mult", type=float, default=None, help="Row 3: bilateral ankle kp multiplier")
    p_run.add_argument("--ankle-kd-mult", type=float, default=None, help="Row 3: bilateral ankle kd multiplier")
    p_run.add_argument("--ankle-telemetry", action="store_true", help="Row 3: enable ankle gain & damping-cap telemetry")
    p_run.add_argument("--pf-eps0", type=float, default=None, help="Row 4: plantarflexor tendon strain at F_max override")
    p_run.add_argument("--soleus-mult", type=float, default=1.0, help="Row 4: bilateral soleus reg multiplier")
    p_run.add_argument("--gastroc-mult", type=float, default=1.0, help="Row 4: bilateral gastrocnemius reg multiplier")
    p_run.add_argument("--eval-all", action="store_true")
    p_run.add_argument("--eval-swap", action="store_true")
    p_run.add_argument("--baseline-dir", type=Path, default=None)
    p_run.add_argument("--device", type=str, default="cuda:0")
    p_run.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "audit-zcal":
        res = audit_zcal_artifacts(args.subject_dir, cal_tag=args.cal_tag, fix_commit=args.fix_commit)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.command == "rebuild-zcal":
        res = rebuild_zcal_for_tag(
            args.subject_dir,
            source_tag=args.source_tag,
            new_tag=args.new_tag,
            canonical_mounts=args.canonical_mounts,
            timing_weight_n_per_ms=args.timing_weight,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
        return

    if args.command == "audit-mtp":
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_multi_shoe as tms

        _, _, fr3_p, dev3_p = tms.resolve_subject_paths(args.subject_dir, cal_tag=args.cal_tag)
        mount = tms.combined_mount(
            json.loads(fr3_p.read_text(encoding="utf-8")),
            json.loads(dev3_p.read_text(encoding="utf-8")),
        )
        if args.k_shoe is not None or args.human_mtp_stiffness is not None:
            k_ov = parse_k_shoe_overrides(args.k_shoe) if args.k_shoe is not None else {}
            mount = override_shoe_bending_stiffness(mount, k_ov, human_mtp_stiffness_nm_rad=args.human_mtp_stiffness)
        res = verify_mtp_spring_config(mount)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.command == "decompose-power":
        with np.load(args.input_npz, allow_pickle=False) as d:
            res = decompose_power_delta(
                d["moment_a"],
                d["omega_a"],
                d["moment_b"],
                d["omega_b"],
                n_grid=args.n_grid,
                duration_a_s=args.duration_a_s if args.duration_a_s is not None else (float(d["duration_a_s"]) if "duration_a_s" in d else None),
                duration_b_s=args.duration_b_s if args.duration_b_s is not None else (float(d["duration_b_s"]) if "duration_b_s" in d else None),
            )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=2))
        return

    if args.command == "run":
        k_ov = parse_k_shoe_overrides(args.k_shoe) if args.k_shoe is not None else None
        res = run_frozen_variant(
            subject_dir=args.subject_dir,
            run_dir=args.run_dir,
            logs_root=args.logs_root,
            factor=args.factor,
            level=args.level,
            cal_tag=args.cal_tag,
            stage=args.stage,
            checkpoints=args.checkpoints,
            k_shoe_override=k_ov,
            human_mtp_stiffness_nm_rad=args.human_mtp_stiffness,
            ankle_gain_multiplier=args.ankle_gain_mult,
            ankle_kp_multiplier=args.ankle_kp_mult,
            ankle_kd_multiplier=args.ankle_kd_mult,
            ankle_telemetry=args.ankle_telemetry,
            plantarflexor_eps0=args.pf_eps0,
            soleus_multiplier=args.soleus_mult,
            gastroc_multiplier=args.gastroc_mult,
            eval_all=args.eval_all,
            eval_swap=args.eval_swap,
            baseline_dir=args.baseline_dir,
            device=args.device,
            dry_run=args.dry_run,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()

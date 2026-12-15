"""Estimate OpenSim-faithful metabolic expenditure and running economy from recorded rollouts.

Reads ``ms-eval --record`` / ``holdout-rollout.npz`` trajectories (``qpos``, ``act``, ``fps``,
optional ``sim_grf_z_n``), computes muscle states via MuJoCo, and evaluates:
  1. Umberger (2010) + Uchida et al. (2016) (OpenSim SOTA for running economy)
  2. Bhargava et al. (2004) (OpenSim / Moco SOTA)

Outputs a structured ``metabolics.json`` report and comparison plots (FR3 vs Dev3 when present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg
from muscle_supermimic.tasks.tracking.mdp.metabolics import (
    SPEED_DRIFT_FLAG_PCT,
    _mujoco_fl,
    bhargava2004,
    detect_stride_window,
    extract_muscle_params,
    muscle_states_from_qpos,
    pennation_cos,
    rajagopal_fp,
    summarize_running_economy,
    umberger2010_uchida2016,
)

MODEL_KEYS = ("umberger2010_uchida2016", "umberger2010", "bhargava2004")


def _load_subject_scale(rollout_path: Path, explicit: Path | None) -> SubjectScale | None:
    if explicit is not None:
        return SubjectScale.from_json(explicit)
    # Auto-detect from holdout-metrics.json -> checkpoint, or parent model_*.pt.
    metrics_json = rollout_path.parent / "holdout-metrics.json"
    candidates: list[Path] = []
    if metrics_json.is_file():
        meta = json.loads(metrics_json.read_text(encoding="utf-8"))
        if "checkpoint" in meta:
            candidates.append(Path(meta["checkpoint"]))
    for parent in (rollout_path.parent, rollout_path.parent.parent):
        candidates.extend(sorted(parent.glob("model_*.pt"), reverse=True))
    for ckpt in candidates:
        if ckpt.is_file():
            data = torch.load(ckpt, map_location="cpu", weights_only=False)
            if data.get("subject_scale"):
                return SubjectScale.from_dict(data["subject_scale"])
    return None


def _shoe_label(clip_name: str) -> str:
    low = clip_name.lower()
    if "dev3" in low:
        return "Dev3"
    if "fr3" in low:
        return "FR3"
    return "other"


def _pct_delta(dev3_val: float, fr3_val: float) -> float:
    return 100.0 * (dev3_val - fr3_val) / fr3_val if abs(fr3_val) > 1e-12 else 0.0


def _compare_shoe_models(fr3: dict, dev3: dict) -> dict:
    """Build Dev3-vs-FR3 comparison metrics for one metabolic model."""
    pct_pow = _pct_delta(dev3["gross_power_w_kg"], fr3["gross_power_w_kg"])
    pct_pow_corr = _pct_delta(
        dev3["gross_power_drift_corrected_w_kg"], fr3["gross_power_drift_corrected_w_kg"]
    )
    pct_cot_sim = _pct_delta(dev3["cot_gross_j_kg_m"], fr3["cot_gross_j_kg_m"])
    pct_cot_net_sim = _pct_delta(dev3["cot_net_j_kg_m"], fr3["cot_net_j_kg_m"])
    pct_cot_ref = _pct_delta(dev3["cot_gross_ref_speed_j_kg_m"], fr3["cot_gross_ref_speed_j_kg_m"])
    pct_cot_net_ref = _pct_delta(dev3["cot_net_ref_speed_j_kg_m"], fr3["cot_net_ref_speed_j_kg_m"])
    pct_cot_corr = _pct_delta(
        dev3["cot_gross_drift_corrected_j_kg_m"], fr3["cot_gross_drift_corrected_j_kg_m"]
    )
    return {
        "delta_gross_power_w_kg": dev3["gross_power_w_kg"] - fr3["gross_power_w_kg"],
        "pct_gross_power_dev3_vs_fr3": pct_pow,
        "delta_gross_power_drift_corrected_w_kg": (
            dev3["gross_power_drift_corrected_w_kg"] - fr3["gross_power_drift_corrected_w_kg"]
        ),
        "pct_gross_power_drift_corrected_dev3_vs_fr3": pct_pow_corr,
        "delta_cot_gross_ref_speed_j_kg_m": (
            dev3["cot_gross_ref_speed_j_kg_m"] - fr3["cot_gross_ref_speed_j_kg_m"]
        ),
        "pct_cot_gross_ref_speed_dev3_vs_fr3": pct_cot_ref,
        "delta_cot_net_ref_speed_j_kg_m": (
            dev3["cot_net_ref_speed_j_kg_m"] - fr3["cot_net_ref_speed_j_kg_m"]
        ),
        "pct_cot_net_ref_speed_dev3_vs_fr3": pct_cot_net_ref,
        "delta_cot_gross_drift_corrected_j_kg_m": (
            dev3["cot_gross_drift_corrected_j_kg_m"] - fr3["cot_gross_drift_corrected_j_kg_m"]
        ),
        "pct_cot_gross_drift_corrected_dev3_vs_fr3": pct_cot_corr,
        "delta_re_ref_speed_ml_o2_kg_km": (
            dev3["running_economy_gross_ref_speed_ml_o2_kg_km"]
            - fr3["running_economy_gross_ref_speed_ml_o2_kg_km"]
        ),
        "delta_cot_gross_j_kg_m": dev3["cot_gross_j_kg_m"] - fr3["cot_gross_j_kg_m"],
        "pct_cot_gross_dev3_vs_fr3": pct_cot_sim,
        "delta_cot_net_j_kg_m": dev3["cot_net_j_kg_m"] - fr3["cot_net_j_kg_m"],
        "pct_cot_net_dev3_vs_fr3": pct_cot_net_sim,
        "delta_re_ml_o2_kg_km": (
            dev3["running_economy_gross_ml_o2_kg_km"] - fr3["running_economy_gross_ml_o2_kg_km"]
        ),
        "delta_speed_mps": dev3["speed_mps"] - fr3["speed_mps"],
        "pct_speed_dev3_vs_fr3": _pct_delta(dev3["speed_mps"], fr3["speed_mps"]),
        "delta_ref_speed_mps": dev3["ref_speed_mps"] - fr3["ref_speed_mps"],
        "pct_ref_speed_dev3_vs_fr3": _pct_delta(dev3["ref_speed_mps"], fr3["ref_speed_mps"]),
        "speed_denominator_artifact_pct": pct_cot_sim - pct_cot_ref,
    }


def compute_startup_trim_frames(t_valid: int, fps: float) -> int:
    """Return startup transient trim in frames: 3.0 s for long clips (>=12 s), 1.0 s for short clips (>=3 s)."""
    if t_valid >= int(round(12.0 * fps)):
        return int(round(3.0 * fps))
    if t_valid >= int(round(3.0 * fps)):
        return int(round(1.0 * fps))
    return 0


def analyze_rollout(
    rollout_path: Path,
    *,
    subject_scale: SubjectScale | None = None,
    out_dir: Path | None = None,
    use_stride_window: bool = True,
    compliant_tendons: bool = True,
    ref_speed_mps: float | None = None,
    speed_drift_flag_pct: float = SPEED_DRIFT_FLAG_PCT,
) -> dict:
    """Run Umberger+Uchida and Bhargava metabolic analyses on every clip in ``rollout_path``."""
    archive = np.load(rollout_path, allow_pickle=True)
    names = [str(n) for n in archive["names"]]
    qpos_all = archive["qpos"]  # (T, C, nq)
    act_all = archive["act"]  # (T, C, nu)
    energy = archive.get("human_energy")
    alive_all = archive["alive"]  # (T, C)
    fps = float(archive["fps"])
    grf_z_all = archive["sim_grf_z_n"] if "sim_grf_z_n" in archive.files else None
    ref_qpos_all = archive["ref_qpos"] if "ref_qpos" in archive.files else None
    f_all = archive["f"] if "f" in archive.files else None
    clip_len_all = archive["clip_len"] if "clip_len" in archive.files else None
    sim_v_fiber_all = archive["sim_v_fiber"] if "sim_v_fiber" in archive.files else None
    sim_f_tendon_all = archive["sim_f_tendon"] if "sim_f_tendon" in archive.files else None
    sim_l_m_norm_all = archive["sim_l_m_norm"] if "sim_l_m_norm" in archive.files else None
    has_sim_tendons = sim_v_fiber_all is not None and sim_f_tendon_all is not None and sim_l_m_norm_all is not None

    # Build unscaled & scaled specs so anatomical l_opt scales with subject geometry.
    unscaled_model = (
        get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=SubjectScale())
        .spec_fn()
        .compile()
    )
    scaled_model = (
        get_mshuman700_cfg(
            locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=subject_scale
        )
        .spec_fn()
        .compile()
    )
    unscaled_span = np.maximum(
        unscaled_model.actuator_lengthrange[:, 1] - unscaled_model.actuator_lengthrange[:, 0], 1e-4
    )
    scaled_span = np.maximum(
        scaled_model.actuator_lengthrange[:, 1] - scaled_model.actuator_lengthrange[:, 0], 1e-4
    )
    length_scale = scaled_span / unscaled_span
    body_mass_kg = subject_scale.mass_kg if (subject_scale and subject_scale.mass_kg > 0) else float(scaled_model.body_mass.sum())
    params = extract_muscle_params(scaled_model, body_mass_kg=body_mass_kg, length_scale=length_scale)

    clips_report: dict[str, dict] = {}
    timeseries: dict[str, dict] = {}
    default_min_valid = max(5, int(0.95 * alive_all.shape[0]))
    for ci, name in enumerate(names):
        valid = alive_all[:, ci].astype(bool)
        T_valid = int(valid.sum())
        expected_len = max(1, int(clip_len_all[ci]) - 1) if clip_len_all is not None else alive_all.shape[0]
        min_valid = max(5, int(0.95 * min(expected_len, alive_all.shape[0]))) if clip_len_all is not None else default_min_valid
        if T_valid < min_valid:
            continue
        qpos = qpos_all[:T_valid, ci]
        act = act_all[:T_valid, ci]
        states = muscle_states_from_qpos(
            scaled_model, qpos, act, fps, params, compliant_tendons=(compliant_tendons and not has_sim_tendons)
        )
        if has_sim_tendons and compliant_tendons:
            # Use exact series-elastic fascicle kinematics and active contractile fiber force
            # F_CE = max(F_T / cos(alpha(lm)) - F_passive, 0) recorded from MuJoCo-Warp physics
            # using the exact Rajagopal/Thelen passive curve matching compliant_tendon._fp_curve
            # (passive titin recoil consumes zero ATP) and recompute fl / f_iso from sim_l_m_norm.
            v_fib = sim_v_fiber_all[:T_valid, ci].astype(np.float64)
            f_ten = sim_f_tendon_all[:T_valid, ci].astype(np.float64)
            lm = sim_l_m_norm_all[:T_valid, ci].astype(np.float64)
            fp_norm = rajagopal_fp(lm)
            cos_a = (
                pennation_cos(lm, params.pennation_angle_rad[None, :])
                if params.pennation_angle_rad is not None
                else np.ones_like(lm)
            )
            f_ce = np.maximum(f_ten / cos_a - params.f_max[None, :] * fp_norm, 0.0)
            fl = _mujoco_fl(lm, 0.5, 1.6)
            states["v_fiber"] = v_fib
            states["v_norm"] = v_fib / np.maximum(params.l_opt[None, :], 1e-6)
            states["l_norm"] = lm
            states["fl"] = fl
            states["f_iso"] = params.f_max[None, :] * states["act"] * fl
            states["f_act"] = f_ce

        umb = umberger2010_uchida2016(
            states, params, use_uchida_recruitment=True, include_negative_mechanical_work=True
        )
        umb_vanilla = umberger2010_uchida2016(
            states, params, use_uchida_recruitment=False, include_negative_mechanical_work=True
        )
        bha = bhargava2004(states, params)

        trim = compute_startup_trim_frames(T_valid, fps)
        if use_stride_window and grf_z_all is not None:
            s_off, e_off, n_strides = detect_stride_window(grf_z_all[trim:T_valid, ci])
            start, end = trim + s_off, trim + e_off
        else:
            start, end, n_strides = trim, T_valid, 0

        root_pos = qpos[:, :3]
        ref_root_pos = (
            ref_qpos_all[f_all[:T_valid, ci], :3]
            if ref_qpos_all is not None and f_all is not None
            else None
        )
        sum_kw = dict(
            start=start,
            end=end,
            n_strides=n_strides,
            ref_root_pos=ref_root_pos,
            ref_speed_mps=ref_speed_mps,
            speed_drift_flag_pct=speed_drift_flag_pct,
        )
        clips_report[name] = {
            "shoe": _shoe_label(name),
            "mean_activation": float(act[start:end].mean()),
            "rms_activation": float(np.sqrt(np.mean(act[start:end] ** 2))),
            "umberger2010_uchida2016": summarize_running_economy(umb, root_pos, fps, params, **sum_kw),
            "umberger2010": summarize_running_economy(umb_vanilla, root_pos, fps, params, **sum_kw),
            "bhargava2004": summarize_running_economy(bha, root_pos, fps, params, **sum_kw),
        }
        if energy is not None:
            reconstructed, correction = energy[start:end, ci, :2].mean(axis=0, dtype=np.float64)
            raw = clips_report[name]["umberger2010_uchida2016"]["gross_power_w_kg"]
            clips_report[name]["human_power_w_kg"] = {
                "S": raw, "R": float(reconstructed), "C_S": float(raw + correction),
                "residual": float(correction), "complete_stride": bool(n_strides),
                "full_motion": T_valid >= 0.95 * expected_len,
            }
        timeseries[name] = {
            "t": np.arange(T_valid) / fps,
            "window": (start, end),
            "umb_gross_w_kg": umb["gross_w"] / body_mass_kg,
            "bha_gross_w_kg": bha["gross_w"] / body_mass_kg,
            "mean_act": act.mean(axis=-1),
        }

    # Aggregate by shoe (e.g. FR3 vs Dev3).
    by_shoe: dict[str, dict] = {}
    shoe_names = sorted({v["shoe"] for v in clips_report.values()})
    scalar_fields = (
        "speed_mps",
        "ref_speed_mps",
        "speed_drift_mps",
        "speed_drift_pct",
        "ke_drift_w_kg",
        "pe_drift_w_kg",
        "mech_drift_w_kg",
        "mech_drift_metab_w_kg",
        "gross_power_w_kg",
        "net_power_w_kg",
        "gross_power_drift_corrected_w_kg",
        "net_power_drift_corrected_w_kg",
        "cot_gross_j_kg_m",
        "cot_net_j_kg_m",
        "cot_gross_ref_speed_j_kg_m",
        "cot_net_ref_speed_j_kg_m",
        "cot_gross_drift_corrected_j_kg_m",
        "cot_net_drift_corrected_j_kg_m",
        "vo2_gross_ml_kg_min",
        "running_economy_gross_ml_o2_kg_km",
        "running_economy_gross_ref_speed_ml_o2_kg_km",
    )
    for shoe in shoe_names:
        entries = [v for v in clips_report.values() if v["shoe"] == shoe]
        shoe_agg: dict = {
            "clips": [k for k, v in clips_report.items() if v["shoe"] == shoe],
            "mean_activation": float(np.mean([e["mean_activation"] for e in entries])),
            "rms_activation": float(np.mean([e["rms_activation"] for e in entries])),
        }
        for model_key in MODEL_KEYS:
            m_entries = [e[model_key] for e in entries]
            groups = sorted(m_entries[0]["by_group_w_kg"].keys())
            agg = {field: float(np.mean([m[field] for m in m_entries])) for field in scalar_fields}
            agg["max_abs_speed_drift_pct"] = float(np.max([abs(m["speed_drift_pct"]) for m in m_entries]))
            agg["n_speed_drift_flagged"] = int(sum(1 for m in m_entries if m["speed_drift_flagged"]))
            agg["components_w_kg"] = {
                comp: float(np.mean([m["components_w_kg"][comp] for m in m_entries]))
                for comp in m_entries[0]["components_w_kg"]
            }
            agg["by_group_w_kg"] = {
                g: float(np.mean([m["by_group_w_kg"][g] for m in m_entries])) for g in groups
            }
            shoe_agg[model_key] = agg
        by_shoe[shoe] = shoe_agg

    comparison: dict = {}
    if "FR3" in by_shoe and "Dev3" in by_shoe:
        for model_key in MODEL_KEYS:
            comparison[model_key] = _compare_shoe_models(
                by_shoe["FR3"][model_key], by_shoe["Dev3"][model_key]
            )

    report = {
        "rollout": str(rollout_path.resolve()),
        "compliant_tendons": compliant_tendons,
        "body_mass_kg": body_mass_kg,
        "total_lower_limb_muscle_mass_kg": float(params.mass.sum()),
        "n_muscles": len(params.names),
        "fps": fps,
        "by_shoe": by_shoe,
        "comparison_dev3_vs_fr3": comparison,
        "per_clip": clips_report,
    }

    if energy is not None:
        paired = {"complete": len(clips_report) == len(names) and all(
            c["human_power_w_kg"]["complete_stride"] and c["human_power_w_kg"]["full_motion"]
            for c in clips_report.values()
        )}
        for channel in ("S", "R", "C_S"):
            means = {shoe: float(np.mean([c["human_power_w_kg"][channel]
                                          for c in clips_report.values() if c["shoe"] == shoe]))
                     for shoe in shoe_names}
            if "Dev3" in means and "FR3" in means and all(np.isfinite(v) and v > 0 for v in means.values()):
                means["delta_pct"] = _pct_delta(means["Dev3"], means["FR3"])
            else:
                paired["complete"] = False
            paired[channel] = means
        report["human_power"] = paired
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metabolics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if timeseries:
            _save_plots(report, timeseries, out_dir)
    return report


def decompose_counterfactual_2x2(
    normal_report: dict,
    swap_report: dict,
    *,
    model_key: str = "umberger2010_uchida2016",
    metric: str = "gross_power_w_kg",
    paired: bool = True,
) -> dict:
    """Exact additive 2x2 decomposition of Dev3-vs-FR3 into mechanical (shoe) and kinematic (clip) effects.

    ``normal_report`` holds ``FR3 clips on FR3 shoe`` (A) and ``Dev3 clips on Dev3 shoe`` (D).
    ``swap_report`` holds ``FR3 clips on Dev3 shoe`` (B, under ``by_shoe['FR3']``) and
    ``Dev3 clips on FR3 shoe`` (C, under ``by_shoe['Dev3']``).
    When ``paired=True`` and both reports include ``per_clip``, averages over the intersection of
    surviving clips per shoe so a clip failing in only one condition cannot bias MECH/KIN.
    By construction ``mech_pct + kin_pct == total_pct == 100 * (D - A) / A``.
    """
    normal_pc = normal_report.get("per_clip")
    swap_pc = swap_report.get("per_clip")
    used_paired = False
    n_fr3: int | None = None
    n_dev3: int | None = None
    if paired and isinstance(normal_pc, dict) and isinstance(swap_pc, dict):
        fr3_shared = sorted(
            k for k in normal_pc if k in swap_pc and normal_pc[k].get("shoe") == "FR3"
        )
        dev3_shared = sorted(
            k for k in normal_pc if k in swap_pc and normal_pc[k].get("shoe") == "Dev3"
        )
        if fr3_shared and dev3_shared:
            a = float(np.mean([normal_pc[k][model_key][metric] for k in fr3_shared]))
            b = float(np.mean([swap_pc[k][model_key][metric] for k in fr3_shared]))
            c = float(np.mean([swap_pc[k][model_key][metric] for k in dev3_shared]))
            d = float(np.mean([normal_pc[k][model_key][metric] for k in dev3_shared]))
            used_paired = True
            n_fr3, n_dev3 = len(fr3_shared), len(dev3_shared)
    if not used_paired:
        a = float(normal_report["by_shoe"]["FR3"][model_key][metric])
        b = float(swap_report["by_shoe"]["FR3"][model_key][metric])
        c = float(swap_report["by_shoe"]["Dev3"][model_key][metric])
        d = float(normal_report["by_shoe"]["Dev3"][model_key][metric])
    denom = a if abs(a) > 1e-12 else 1.0
    mech_pct = 50.0 * ((b - a) + (d - c)) / denom
    kin_pct = 50.0 * ((c - a) + (d - b)) / denom
    total_pct = 100.0 * (d - a) / denom
    interaction_pct = 100.0 * ((d - c) - (b - a)) / denom
    out = {
        "metric": metric,
        "model": model_key,
        "paired": used_paired,
        "mech_pct": mech_pct,
        "kin_pct": kin_pct,
        "total_pct": total_pct,
        "interaction_pct": interaction_pct,
        "cells": {
            "fr3_clips_on_fr3_shoe": a,
            "fr3_clips_on_dev3_shoe": b,
            "dev3_clips_on_fr3_shoe": c,
            "dev3_clips_on_dev3_shoe": d,
        },
    }
    if used_paired:
        out["n_paired_fr3"] = n_fr3
        out["n_paired_dev3"] = n_dev3
    return out


def _average_numeric_tree(items: list[dict]) -> tuple[dict, dict]:
    """Recursively compute elementwise mean and std across dicts with matching numeric leaves."""
    mean_out: dict = {}
    std_out: dict = {}
    shared_keys = [k for k in items[0] if all(k in it for it in items)]
    for k in shared_keys:
        vals = [it[k] for it in items]
        if isinstance(vals[0], dict):
            m, s = _average_numeric_tree(vals)
            mean_out[k] = m
            std_out[k] = s
        elif isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            arr = np.asarray(vals, dtype=np.float64)
            mean_out[k] = float(arr.mean())
            std_out[k] = float(arr.std(ddof=0))
        elif vals[0] == vals[-1]:
            mean_out[k] = vals[0]
    return mean_out, std_out


def average_metabolics_reports(reports: list[dict], *, out_dir: Path | None = None) -> dict:
    """Average multiple checkpoint ``metabolics.json`` reports to reduce RL checkpoint variance."""
    if not reports:
        raise ValueError("average_metabolics_reports requires at least one report")
    by_shoe_mean, by_shoe_std = _average_numeric_tree([r["by_shoe"] for r in reports])
    comp_mean: dict = {}
    comp_std: dict = {}
    if all("FR3" in r.get("by_shoe", {}) and "Dev3" in r.get("by_shoe", {}) for r in reports):
        # Compute comparison on averaged shoe values AND checkpoint-wise std for uncertainty tracking.
        for mk in MODEL_KEYS:
            if mk in by_shoe_mean.get("FR3", {}) and mk in by_shoe_mean.get("Dev3", {}):
                comp_mean[mk] = _compare_shoe_models(by_shoe_mean["FR3"][mk], by_shoe_mean["Dev3"][mk])
        _, comp_std = _average_numeric_tree([r["comparison_dev3_vs_fr3"] for r in reports])

    avg = {
        "n_checkpoints": len(reports),
        "sources": [r.get("rollout", "") for r in reports],
        "compliant_tendons": reports[0].get("compliant_tendons", True),
        "body_mass_kg": reports[0].get("body_mass_kg"),
        "total_lower_limb_muscle_mass_kg": reports[0].get("total_lower_limb_muscle_mass_kg"),
        "n_muscles": reports[0].get("n_muscles"),
        "fps": reports[0].get("fps"),
        "by_shoe": by_shoe_mean,
        "by_shoe_std": by_shoe_std,
        "comparison_dev3_vs_fr3": comp_mean,
        "comparison_dev3_vs_fr3_std": comp_std,
    }
    if any("human_power" in r for r in reports):
        if not all("human_power" in r for r in reports):
            raise ValueError("Mixed 2b and ordinary checkpoint reports")
        paired = [r["human_power"] for r in reports]
        avg["human_power"], avg["human_power_std"] = _average_numeric_tree(paired)
        avg["human_power"]["complete"] = all(p["complete"] for p in paired)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metabolics.json").write_text(json.dumps(avg, indent=2) + "\n", encoding="utf-8")
    return avg


def _load_parvo_summary(parvo_json: Path | dict | None) -> tuple[float | None, float | None]:
    if parvo_json is None:
        return None, None
    data = json.loads(Path(parvo_json).read_text(encoding="utf-8")) if isinstance(parvo_json, (str, Path)) else parvo_json
    pre = (data.get("sessions") or {}).get("PRE", {}).get("summary", {}).get("power_peronnet_w_kg", {})
    fr3 = pre.get("FR3")
    dev3 = pre.get("Dev3")
    parvo_mean = 0.5 * (float(fr3) + float(dev3)) if (fr3 is not None and dev3 is not None) else None
    parvo_pct = float(pre["pct_dev3_vs_fr3"]) if "pct_dev3_vs_fr3" in pre else None
    return parvo_mean, parvo_pct


def build_audit_summary(
    *,
    subject: str,
    run: str,
    all_report: dict,
    all_metrics: dict | None = None,
    swap_report: dict | None = None,
    swap_normal_report: dict | None = None,
    heldout_report: dict | None = None,
    parvo_json: Path | dict | None = None,
    out_path: Path | None = None,
) -> dict:
    """Build canonical ``audit_summary.json`` tracking both treadmill power delta and CoT deltas."""
    parvo_mean, parvo_pct = _load_parvo_summary(parvo_json)
    by_shoe = all_report["by_shoe"]
    fr3_uu = by_shoe["FR3"]["umberger2010_uchida2016"]
    dev3_uu = by_shoe["Dev3"]["umberger2010_uchida2016"]
    comp_uu = all_report["comparison_dev3_vs_fr3"]["umberger2010_uchida2016"]
    comp_bh = all_report["comparison_dev3_vs_fr3"]["bhargava2004"]

    ho_uu = heldout_report["comparison_dev3_vs_fr3"]["umberger2010_uchida2016"] if heldout_report else {}
    ho_bh = heldout_report["comparison_dev3_vs_fr3"]["bhargava2004"] if heldout_report else {}

    power_delta = {
        "all_uu": comp_uu["pct_gross_power_dev3_vs_fr3"],
        "all_bh": comp_bh["pct_gross_power_dev3_vs_fr3"],
        "all_uu_drift_corrected": comp_uu["pct_gross_power_drift_corrected_dev3_vs_fr3"],
        "all_bh_drift_corrected": comp_bh["pct_gross_power_drift_corrected_dev3_vs_fr3"],
        "ho_uu": ho_uu.get("pct_gross_power_dev3_vs_fr3"),
        "ho_bh": ho_bh.get("pct_gross_power_dev3_vs_fr3"),
        "parvo": parvo_pct,
    }
    cot_ref_delta = {
        "all_uu": comp_uu["pct_cot_gross_ref_speed_dev3_vs_fr3"],
        "all_bh": comp_bh["pct_cot_gross_ref_speed_dev3_vs_fr3"],
        "all_uu_drift_corrected": comp_uu["pct_cot_gross_drift_corrected_dev3_vs_fr3"],
        "all_bh_drift_corrected": comp_bh["pct_cot_gross_drift_corrected_dev3_vs_fr3"],
        "ho_uu": ho_uu.get("pct_cot_gross_ref_speed_dev3_vs_fr3"),
        "ho_bh": ho_bh.get("pct_cot_gross_ref_speed_dev3_vs_fr3"),
        "parvo": parvo_pct,
    }
    cot_sim_delta = {
        "all_uu": comp_uu["pct_cot_gross_dev3_vs_fr3"],
        "all_bh": comp_bh["pct_cot_gross_dev3_vs_fr3"],
        "ho_uu": ho_uu.get("pct_cot_gross_dev3_vs_fr3"),
        "ho_bh": ho_bh.get("pct_cot_gross_dev3_vs_fr3"),
        "parvo": parvo_pct,
    }
    if "comparison_dev3_vs_fr3_std" in all_report:
        std_uu = all_report["comparison_dev3_vs_fr3_std"].get("umberger2010_uchida2016", {})
        if "pct_gross_power_dev3_vs_fr3" in std_uu:
            power_delta["all_uu_std"] = std_uu["pct_gross_power_dev3_vs_fr3"]
        if "pct_cot_gross_ref_speed_dev3_vs_fr3" in std_uu:
            cot_ref_delta["all_uu_std"] = std_uu["pct_cot_gross_ref_speed_dev3_vs_fr3"]
        if "pct_cot_gross_dev3_vs_fr3" in std_uu:
            cot_sim_delta["all_uu_std"] = std_uu["pct_cot_gross_dev3_vs_fr3"]

    ev = (all_metrics or {}).get("evaluation", all_metrics or {})
    n_clips = len(ev.get("per_clip", {}))
    n_failed = int(ev.get("n_failed", 0)) if n_clips else 0

    summary: dict = {
        "subject": subject,
        "run": run,
        "n_checkpoints": int(all_report.get("n_checkpoints", 1)),
        "surv": [n_clips - n_failed, n_clips] if n_clips else None,
        "norm_return": ev.get("norm_return"),
        "mpjpe_mm": ev.get("mpjpe_mm"),
        "fz_rmse_n": ev.get("fz_rmse_n"),
        "mean_activation": {
            "fr3": by_shoe["FR3"]["mean_activation"],
            "dev3": by_shoe["Dev3"]["mean_activation"],
            "mean": 0.5 * (by_shoe["FR3"]["mean_activation"] + by_shoe["Dev3"]["mean_activation"]),
        },
        "power_w_kg": {
            "fr3": fr3_uu["gross_power_w_kg"],
            "dev3": dev3_uu["gross_power_w_kg"],
            "mean": 0.5 * (fr3_uu["gross_power_w_kg"] + dev3_uu["gross_power_w_kg"]),
            "fr3_drift_corrected": fr3_uu["gross_power_drift_corrected_w_kg"],
            "dev3_drift_corrected": dev3_uu["gross_power_drift_corrected_w_kg"],
            "parvo_mean": parvo_mean,
        },
        "hamstrings_w_kg": {
            "fr3": fr3_uu["by_group_w_kg"].get("hamstrings"),
            "dev3": dev3_uu["by_group_w_kg"].get("hamstrings"),
        },
        "power_delta_pct": power_delta,
        "cot_ref_speed_delta_pct": cot_ref_delta,
        "cot_delta_pct": cot_sim_delta,
        "shoe_delta_pct": {
            "all_uu": cot_ref_delta["all_uu"],
            "all_bh": cot_ref_delta["all_bh"],
            "all_uu_power": power_delta["all_uu"],
            "all_uu_sim_cot": cot_sim_delta["all_uu"],
            "ho_uu": cot_ref_delta["ho_uu"],
            "ho_bh": cot_ref_delta["ho_bh"],
            "parvo": parvo_pct,
        },
        "speed_drift": {
            "fr3_speed_mps": fr3_uu["speed_mps"],
            "dev3_speed_mps": dev3_uu["speed_mps"],
            "fr3_ref_speed_mps": fr3_uu["ref_speed_mps"],
            "dev3_ref_speed_mps": dev3_uu["ref_speed_mps"],
            "fr3_pct": fr3_uu["speed_drift_pct"],
            "dev3_pct": dev3_uu["speed_drift_pct"],
            "delta_pct": comp_uu["pct_speed_dev3_vs_fr3"],
            "artifact_pct": comp_uu["speed_denominator_artifact_pct"],
            "n_flagged_fr3": fr3_uu.get("n_speed_drift_flagged", 0),
            "n_flagged_dev3": dev3_uu.get("n_speed_drift_flagged", 0),
            "fr3_ke_drift_w_kg": fr3_uu["ke_drift_w_kg"],
            "dev3_ke_drift_w_kg": dev3_uu["ke_drift_w_kg"],
            "fr3_pe_drift_w_kg": fr3_uu["pe_drift_w_kg"],
            "dev3_pe_drift_w_kg": dev3_uu["pe_drift_w_kg"],
        },
    }

    if swap_report is not None:
        cf_normal = swap_normal_report if swap_normal_report is not None else all_report
        cf_pow = decompose_counterfactual_2x2(cf_normal, swap_report, metric="gross_power_w_kg")
        cf_pow_corr = decompose_counterfactual_2x2(
            cf_normal, swap_report, metric="gross_power_drift_corrected_w_kg"
        )
        cf_cot_ref = decompose_counterfactual_2x2(cf_normal, swap_report, metric="cot_gross_ref_speed_j_kg_m")
        cf_cot_sim = decompose_counterfactual_2x2(cf_normal, swap_report, metric="cot_gross_j_kg_m")
        summary["counterfactual"] = {
            "paired": cf_pow["paired"],
            "n_paired_fr3": cf_pow.get("n_paired_fr3"),
            "n_paired_dev3": cf_pow.get("n_paired_dev3"),
            "mech_pct": cf_pow["mech_pct"],
            "kin_pct": cf_pow["kin_pct"],
            "total_pct": cf_pow["total_pct"],
            "power": cf_pow,
            "power_drift_corrected": cf_pow_corr,
            "cot_ref_speed": cf_cot_ref,
            "cot_sim_speed": cf_cot_sim,
        }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _save_plots(report: dict, timeseries: dict, out_dir: Path) -> None:
    by_shoe = report["by_shoe"]
    shoes = [s for s in ("FR3", "Dev3") if s in by_shoe] or list(by_shoe.keys())
    colors = {"FR3": "#1f77b4", "Dev3": "#d62728"}

    # 1. Model comparison: Gross Power, Cost of Transport, Running Economy + Component breakdown.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    models = [("umberger2010_uchida2016", "Umberger10\n+Uchida16"), ("umberger2010", "Umberger10"), ("bhargava2004", "Bhargava04")]
    x = np.arange(len(models))
    width = 0.35

    for idx, (metric, ylabel, title) in enumerate([
        ("gross_power_w_kg", "Gross Metabolic Power [W/kg]", "Metabolic Power"),
        ("cot_gross_ref_speed_j_kg_m", "Belt-Speed CoT [J/(kg*m)]", "Gross CoT (Ref Speed)"),
    ]):
        ax = axes[idx]
        for si, shoe in enumerate(shoes):
            vals = [by_shoe[shoe][mk][metric] for mk, _ in models]
            offset = (si - 0.5 * (len(shoes) - 1)) * width
            bars = ax.bar(x + offset, vals, width, label=shoe, color=colors.get(shoe, None))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in models])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    # Stacked component breakdown for Umberger10+Uchida16.
    ax = axes[2]
    comp_keys = ["basal", "activation_maintenance", "shortening_lengthening", "mechanical_work"]
    comp_labels = ["Basal", "Act + Maint", "Short/Leng", "Mech Work"]
    bottom = np.zeros(len(shoes))
    sx = np.arange(len(shoes))
    for ck, cl in zip(comp_keys, comp_labels):
        vals = np.array([by_shoe[s]["umberger2010_uchida2016"]["components_w_kg"][ck] for s in shoes])
        ax.bar(sx, vals, 0.5, bottom=bottom, label=cl)
        bottom += vals
    ax.set_xticks(sx)
    ax.set_xticklabels(shoes)
    ax.set_ylabel("Power [W/kg]")
    ax.set_title("Umberger10+Uchida16 Breakdown")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "metabolics_summary.png", dpi=150)
    plt.close(fig)

    # 2. Muscle-group contribution breakdown.
    groups = list(by_shoe[shoes[0]]["umberger2010_uchida2016"]["by_group_w_kg"].keys())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    gx = np.arange(len(groups))
    for si, shoe in enumerate(shoes):
        vals = [by_shoe[shoe]["umberger2010_uchida2016"]["by_group_w_kg"][g] for g in groups]
        offset = (si - 0.5 * (len(shoes) - 1)) * width
        ax.bar(gx + offset, vals, width, label=shoe, color=colors.get(shoe, None))
    ax.set_xticks(gx)
    ax.set_xticklabels([g.replace("_", "\n") for g in groups])
    ax.set_ylabel("Metabolic Power [W/kg]")
    ax.set_title("Lower-Limb Muscle Group Metabolic Cost (Umberger10 + Uchida16)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "metabolics_groups.png", dpi=150)
    plt.close(fig)

    # 3. Instantaneous metabolic power time series per clip.
    n_clips = len(timeseries)
    if n_clips > 0:
        fig, axes = plt.subplots(n_clips, 1, figsize=(11, 2.8 * n_clips), squeeze=False)
        for ci, (cname, ts) in enumerate(timeseries.items()):
            ax = axes[ci, 0]
            s, e = ts["window"]
            ax.plot(ts["t"], ts["umb_gross_w_kg"], label="Umberger10+Uchida16", lw=1.2)
            ax.plot(ts["t"], ts["bha_gross_w_kg"], label="Bhargava04", lw=1.2, alpha=0.8)
            ax.axvspan(ts["t"][s], ts["t"][e - 1], color="gray", alpha=0.12, label="Stride window")
            ax.set_ylabel("Gross Power [W/kg]")
            ax.set_title(cname)
            ax.grid(alpha=0.3)
            if ci == 0:
                ax.legend(loc="upper right", fontsize=8)
        axes[-1, 0].set_xlabel("Time [s]")
        fig.tight_layout()
        fig.savefig(out_dir / "metabolics_timeseries.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollout", type=Path, required=True, help="Path to holdout-rollout.npz or ms-eval --record npz")
    ap.add_argument("--subject-scale", type=Path, default=None, help="Optional SubjectScale JSON (auto-detected from checkpoint)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for metabolics.json and plots")
    ap.add_argument("--no-stride-window", action="store_true", help="Average over full clip instead of integer-stride window")
    ap.add_argument("--rigid-tendons", action="store_true", help="Use rigid tendons instead of Rajagopal elastic tendons")
    ap.add_argument("--ref-speed", type=float, default=None, help="Optional explicit treadmill belt speed [m/s]")
    ap.add_argument(
        "--speed-drift-flag-pct",
        type=float,
        default=SPEED_DRIFT_FLAG_PCT,
        help="Threshold [%%] for flagging horizontal speed drift (default: 1.0)",
    )
    ap.add_argument("--swap-rollout", type=Path, default=None, help="Optional eval_swap rollout for 2x2 counterfactual")
    ap.add_argument("--heldout-rollout", type=Path, default=None, help="Optional held-out rollout for audit_summary.json")
    ap.add_argument("--parvo-json", type=Path, default=None, help="Optional experimental_metabolics.json for audit_summary.json")
    ap.add_argument("--audit-out", type=Path, default=None, help="Optional path to write audit_summary.json")
    ap.add_argument("--subject", type=str, default="", help="Subject ID for audit_summary.json")
    ap.add_argument("--run", type=str, default="", help="Run name for audit_summary.json")
    args = ap.parse_args()

    scale = _load_subject_scale(args.rollout, args.subject_scale)
    out_dir = args.out or (args.rollout.parent / ("metabolics_rigid" if args.rigid_tendons else "metabolics"))
    report = analyze_rollout(
        args.rollout,
        subject_scale=scale,
        out_dir=out_dir,
        use_stride_window=not args.no_stride_window,
        compliant_tendons=not args.rigid_tendons,
        ref_speed_mps=args.ref_speed,
        speed_drift_flag_pct=args.speed_drift_flag_pct,
    )
    swap_report = None
    if args.swap_rollout is not None:
        swap_out = args.swap_rollout.parent / ("metabolics_rigid" if args.rigid_tendons else "metabolics")
        swap_report = analyze_rollout(
            args.swap_rollout,
            subject_scale=scale,
            out_dir=swap_out,
            use_stride_window=not args.no_stride_window,
            compliant_tendons=not args.rigid_tendons,
            ref_speed_mps=args.ref_speed,
            speed_drift_flag_pct=args.speed_drift_flag_pct,
        )
    heldout_report = None
    if args.heldout_rollout is not None:
        ho_out = args.heldout_rollout.parent / ("metabolics_rigid" if args.rigid_tendons else "metabolics")
        heldout_report = analyze_rollout(
            args.heldout_rollout,
            subject_scale=scale,
            out_dir=ho_out,
            use_stride_window=not args.no_stride_window,
            compliant_tendons=not args.rigid_tendons,
            ref_speed_mps=args.ref_speed,
            speed_drift_flag_pct=args.speed_drift_flag_pct,
        )
    if args.audit_out is not None:
        metrics_path = args.rollout.parent / "holdout-metrics.json"
        all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
        audit = build_audit_summary(
            subject=args.subject or args.rollout.parent.parent.parent.name,
            run=args.run or args.rollout.parent.parent.name,
            all_report=report,
            all_metrics=all_metrics,
            swap_report=swap_report,
            heldout_report=heldout_report,
            parvo_json=args.parvo_json,
            out_path=args.audit_out,
        )
        print(json.dumps(audit, indent=2))
        print(f"\nSaved audit summary to {args.audit_out}")
    else:
        print(json.dumps({k: v for k, v in report.items() if k != "per_clip"}, indent=2))
        print(f"\nSaved report and plots to {out_dir}")


if __name__ == "__main__":
    main()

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
    bhargava2004,
    detect_stride_window,
    extract_muscle_params,
    muscle_states_from_qpos,
    pennation_cos,
    summarize_running_economy,
    umberger2010_uchida2016,
)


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


def analyze_rollout(
    rollout_path: Path,
    *,
    subject_scale: SubjectScale | None = None,
    out_dir: Path | None = None,
    use_stride_window: bool = True,
    compliant_tendons: bool = True,
) -> dict:
    """Run Umberger+Uchida and Bhargava metabolic analyses on every clip in ``rollout_path``."""
    archive = np.load(rollout_path, allow_pickle=True)
    names = [str(n) for n in archive["names"]]
    qpos_all = archive["qpos"]  # (T, C, nq)
    act_all = archive["act"]  # (T, C, nu)
    alive_all = archive["alive"]  # (T, C)
    fps = float(archive["fps"])
    grf_z_all = archive["sim_grf_z_n"] if "sim_grf_z_n" in archive.files else None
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
    min_valid = max(5, int(0.95 * alive_all.shape[0]))
    for ci, name in enumerate(names):
        valid = alive_all[:, ci].astype(bool)
        T_valid = int(valid.sum())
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
            # (passive titin recoil consumes zero ATP).
            v_fib = sim_v_fiber_all[:T_valid, ci].astype(np.float64)
            f_ten = sim_f_tendon_all[:T_valid, ci].astype(np.float64)
            lm = sim_l_m_norm_all[:T_valid, ci].astype(np.float64)
            x_p = (lm - 1.0) / 0.3
            fp_norm = np.where(lm <= 1.0, 0.0, np.where(lm <= 1.3, 0.5 * x_p * x_p, 0.5 + (lm - 1.3) / 0.3))
            cos_a = (
                pennation_cos(lm, params.pennation_angle_rad[None, :])
                if params.pennation_angle_rad is not None
                else np.ones_like(lm)
            )
            f_ce = np.maximum(f_ten / cos_a - params.f_max[None, :] * fp_norm, 0.0)
            states["v_fiber"] = v_fib
            states["v_norm"] = v_fib / np.maximum(params.l_opt[None, :], 1e-6)
            states["l_norm"] = lm
            states["f_act"] = f_ce

        umb = umberger2010_uchida2016(
            states, params, use_uchida_recruitment=True, include_negative_mechanical_work=True
        )
        umb_vanilla = umberger2010_uchida2016(
            states, params, use_uchida_recruitment=False, include_negative_mechanical_work=True
        )
        bha = bhargava2004(states, params)

        trim = int(1.0 * fps) if T_valid >= int(3.0 * fps) else 0
        if use_stride_window and grf_z_all is not None:
            s_off, e_off, n_strides = detect_stride_window(grf_z_all[trim:T_valid, ci])
            start, end = trim + s_off, trim + e_off
        else:
            start, end, n_strides = trim, T_valid, 0

        root_pos = qpos[:, :3]
        clips_report[name] = {
            "shoe": _shoe_label(name),
            "mean_activation": float(act[start:end].mean()),
            "rms_activation": float(np.sqrt(np.mean(act[start:end] ** 2))),
            "umberger2010_uchida2016": summarize_running_economy(
                umb, root_pos, fps, params, start=start, end=end, n_strides=n_strides
            ),
            "umberger2010": summarize_running_economy(
                umb_vanilla, root_pos, fps, params, start=start, end=end, n_strides=n_strides
            ),
            "bhargava2004": summarize_running_economy(
                bha, root_pos, fps, params, start=start, end=end, n_strides=n_strides
            ),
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
    for shoe in shoe_names:
        entries = [v for v in clips_report.values() if v["shoe"] == shoe]
        shoe_agg: dict = {
            "clips": [k for k, v in clips_report.items() if v["shoe"] == shoe],
            "mean_activation": float(np.mean([e["mean_activation"] for e in entries])),
            "rms_activation": float(np.mean([e["rms_activation"] for e in entries])),
        }
        for model_key in ("umberger2010_uchida2016", "umberger2010", "bhargava2004"):
            m_entries = [e[model_key] for e in entries]
            groups = sorted(m_entries[0]["by_group_w_kg"].keys())
            shoe_agg[model_key] = {
                "speed_mps": float(np.mean([m["speed_mps"] for m in m_entries])),
                "gross_power_w_kg": float(np.mean([m["gross_power_w_kg"] for m in m_entries])),
                "net_power_w_kg": float(np.mean([m["net_power_w_kg"] for m in m_entries])),
                "cot_gross_j_kg_m": float(np.mean([m["cot_gross_j_kg_m"] for m in m_entries])),
                "cot_net_j_kg_m": float(np.mean([m["cot_net_j_kg_m"] for m in m_entries])),
                "vo2_gross_ml_kg_min": float(np.mean([m["vo2_gross_ml_kg_min"] for m in m_entries])),
                "running_economy_gross_ml_o2_kg_km": float(
                    np.mean([m["running_economy_gross_ml_o2_kg_km"] for m in m_entries])
                ),
                "components_w_kg": {
                    comp: float(np.mean([m["components_w_kg"][comp] for m in m_entries]))
                    for comp in m_entries[0]["components_w_kg"]
                },
                "by_group_w_kg": {
                    g: float(np.mean([m["by_group_w_kg"][g] for m in m_entries])) for g in groups
                },
            }
        by_shoe[shoe] = shoe_agg

    comparison: dict = {}
    if "FR3" in by_shoe and "Dev3" in by_shoe:
        for model_key in ("umberger2010_uchida2016", "umberger2010", "bhargava2004"):
            fr3 = by_shoe["FR3"][model_key]
            dev3 = by_shoe["Dev3"][model_key]
            comparison[model_key] = {
                "delta_gross_power_w_kg": dev3["gross_power_w_kg"] - fr3["gross_power_w_kg"],
                "pct_gross_power_dev3_vs_fr3": 100.0 * (dev3["gross_power_w_kg"] - fr3["gross_power_w_kg"]) / fr3["gross_power_w_kg"],
                "delta_cot_gross_j_kg_m": dev3["cot_gross_j_kg_m"] - fr3["cot_gross_j_kg_m"],
                "pct_cot_gross_dev3_vs_fr3": 100.0 * (dev3["cot_gross_j_kg_m"] - fr3["cot_gross_j_kg_m"]) / fr3["cot_gross_j_kg_m"],
                "delta_cot_net_j_kg_m": dev3["cot_net_j_kg_m"] - fr3["cot_net_j_kg_m"],
                "pct_cot_net_dev3_vs_fr3": 100.0 * (dev3["cot_net_j_kg_m"] - fr3["cot_net_j_kg_m"]) / fr3["cot_net_j_kg_m"],
                "delta_re_ml_o2_kg_km": dev3["running_economy_gross_ml_o2_kg_km"] - fr3["running_economy_gross_ml_o2_kg_km"],
            }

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

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metabolics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _save_plots(report, timeseries, out_dir)
    return report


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
        ("cot_gross_j_kg_m", "Cost of Transport [J/(kg*m)]", "Gross Cost of Transport"),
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
    args = ap.parse_args()

    scale = _load_subject_scale(args.rollout, args.subject_scale)
    out_dir = args.out or (args.rollout.parent / ("metabolics_rigid" if args.rigid_tendons else "metabolics"))
    report = analyze_rollout(
        args.rollout,
        subject_scale=scale,
        out_dir=out_dir,
        use_stride_window=not args.no_stride_window,
        compliant_tendons=not args.rigid_tendons,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "per_clip"}, indent=2))
    print(f"\nSaved report and plots to {out_dir}")


if __name__ == "__main__":
    main()

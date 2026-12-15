"""v44.2C Controller & Physical-Shoe Swap Audit CLI and reusable library.

Implements three subcommands supporting ``docs/shoemimic-digital-twin-review.md`` (v44.2C):

1. ``swap`` — Reconcile the physical shoe swap (``Dev3_shoe - FR3_shoe`` on identical reference
   motion) using actual MuJoCo joint coordinates across both legs, 0.5 s startup trim, 100 N and
   200 N thresholds, BOTH stance definitions (each rollout's own stance AND frames loaded in both
   rollouts), signed mean + RMS ankle/knee/hip/MTP shifts, ``root_z`` sag, forward speed, and
   metabolic breakdown. Reproduces Codex's ``swap.csv`` results on ``eval_{all,swap}``.
2. ``trace-ankle`` — Analyze and plot synchronized bilateral ankle-control traces recorded with
   ``evaluate.py --record-ankle-control`` (with optional live replay), plotting FR3, Dev3,
   ``Delta = Dev3 - FR3``, and F06 vs F11 overlays (``D = Delta_F11 - Delta_F06``), and directly
   quantifying whether the 4-deg ``v43_corridor`` deadzone permits excessive midstance
   dorsiflexion before corrective ``q_eq`` / ``kp`` responds.
3. ``scorecard`` — Compute the standardized runner-by-shoe interaction table (``Delta_F06``,
   ``Delta_F11``, ``D = Delta_F11 - Delta_F06``, signed interaction error ``D_sim - D_measured``,
   individual errors, and shared excess scored separately) across checkpoints, thresholds, and
   any v44.2 intervention variant, with pluggable validated v44.2A/B measured targets.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SIDE_NAMES: tuple[str, ...] = ("right", "left")
SWAP_JOINT_NAMES: tuple[str, ...] = ("hip_flexion", "knee_angle", "ankle_angle", "mtp_angle")
METAB_GROUPS: tuple[str, ...] = (
    "plantarflexors",
    "dorsiflexors",
    "quadriceps",
    "hamstrings",
    "gluteals",
    "hip_flexors",
    "adductors",
)
METAB_COMPONENTS: tuple[str, ...] = (
    "activation_maintenance",
    "shortening_lengthening",
    "mechanical_work",
)
DEFAULT_SWAP_THRESHOLDS_N: tuple[float, ...] = (100.0, 200.0)
DEFAULT_CORRIDOR_TOL_DEG: float = 4.0
DEFAULT_CHECKPOINTS: tuple[str, ...] = ("007000", "007500", "008000")
GRAVITY_MPS2: float = 9.81

HUMAN_METABOLIC_REFERENCE: dict[str, float] = {
    "F06_dev3_vs_fr3_pct": 0.219,
    "F11_dev3_vs_fr3_pct": 4.383,
    "separation_pp": 4.164,
}

# Headline outcomes matching docs/shoemimic-digital-twin-review.md lines 1190-1195.
SCORECARD_HEADLINE_METRICS: tuple[tuple[str, str, float, int], ...] = (
    ("ankle_angle_stance_pos_j_kg", "Ankle positive work, stance (J/kg)", 1.0, 3),
    ("ankle_angle_stance_t3_pos_j_kg", "Ankle positive work, final third (J/kg)", 1.0, 3),
    ("ankle_angle_stance_t2_pos_j_kg", "Ankle positive work, middle third (J/kg)", 1.0, 3),
    ("knee_angle_stance_pos_j_kg", "Knee positive work, stance (J/kg)", 1.0, 3),
    ("cop_ankle_ap_mean_m", "Mean fore-aft CoP relative to ankle (mm)", 1000.0, 1),
)

SCORECARD_EXTENDED_METRICS: tuple[tuple[str, str, float, int], ...] = (
    ("stance_duration_s", "Stance duration (ms)", 1000.0, 1),
    ("peak_fz_n", "Peak vertical GRF (N)", 1.0, 1),
    ("ankle_angle_stance_neg_j_kg", "Ankle negative work, stance (J/kg)", 1.0, 3),
    ("knee_angle_stance_neg_j_kg", "Knee negative work, stance (J/kg)", 1.0, 3),
    ("hip_flexion_stance_pos_j_kg", "Hip positive work, stance (J/kg)", 1.0, 3),
    ("ext_ankle_moment_peak_nm_kg", "Peak external ankle moment (Nm/kg)", 1.0, 3),
    ("grp_soleus_fiber_pos_j_kg", "Soleus positive fiber work (J/kg)", 1.0, 3),
    ("grp_soleus_tendon_store_j_kg", "Soleus tendon elastic store (J/kg)", 1.0, 3),
    ("grp_gasmed_fiber_pos_j_kg", "Gasmed positive fiber work (J/kg)", 1.0, 3),
    ("grp_gaslat_fiber_pos_j_kg", "Gaslat positive fiber work (J/kg)", 1.0, 3),
)


# ---------------------------------------------------------------------------
# Shared utilities & MuJoCo coordinate resolution
# ---------------------------------------------------------------------------


def clip_shoe_label(clip_name: str) -> str:
    low = str(clip_name).lower()
    if low.startswith("fr") or "fr3" in low:
        return "FR3"
    if low.startswith("dev") or "dev3" in low:
        return "Dev3"
    return "other"


def clip_split_label(clip_name: str) -> str:
    low = str(clip_name).replace("\\", "/").lower()
    if "held-out" in low or "held_out" in low:
        return "held-out"
    if "train" in low:
        return "train"
    return "other"


def clip_trial_label(clip_name: str) -> str:
    return Path(str(clip_name).replace("\\", "/")).stem


def _safe_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _nanmean(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        seen: list[str] = []
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.append(k)
        fieldnames = seen
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


@functools.lru_cache(maxsize=4)
def resolve_mujoco_qpos_indices(nq: int = 37) -> dict[str, Any]:
    """Resolve sagittal joint qpos column indices from the compiled MuJoCo MS-Human-700 model."""
    try:
        from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec

        m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
        if int(m.nq) == int(nq):
            joints: dict[str, tuple[int, int]] = {}
            for base in SWAP_JOINT_NAMES:
                r_adr = int(m.jnt_qposadr[m.joint(f"{base}_r").id])
                l_adr = int(m.jnt_qposadr[m.joint(f"{base}_l").id])
                joints[base] = (r_adr, l_adr)
            return {"nq": int(m.nq), "root_xy": (0, 1), "root_z": 2, "joints": joints, "source": "mujoco_model"}
    except Exception:
        pass
    # Canonical 37-DOF locomotion + digital-shoe fallback (exact match to compiled model).
    if int(nq) >= 34:
        return {
            "nq": int(nq),
            "root_xy": (0, 1),
            "root_z": 2,
            "joints": {
                "hip_flexion": (7, 22),
                "knee_angle": (13, 28),
                "ankle_angle": (16, 31),
                "mtp_angle": (18, 33),
            },
            "source": "canonical_37dof_fallback",
        }
    raise ValueError(f"Cannot resolve locomotion qpos indices for nq={nq}")


# ---------------------------------------------------------------------------
# Subcommand 1: Reconciled physical shoe swap (Dev3_shoe - FR3_shoe)
# ---------------------------------------------------------------------------


def _horizontal_speed_mps(qpos_xy: np.ndarray, valid_mask: np.ndarray, fps: float) -> float:
    """Mean horizontal speed [m/s] over consecutive valid frames."""
    both = valid_mask[:-1] & valid_mask[1:]
    if not np.any(both):
        return float("nan")
    dxy = np.diff(qpos_xy, axis=0)[both]
    speeds = np.hypot(dxy[:, 0], dxy[:, 1]) * float(fps)
    return float(np.mean(speeds))


def _extract_metabolic_swap_row(
    clip_name: str,
    subject: str,
    checkpoint: str,
    sign: float,
    metab_normal: dict[str, Any] | None,
    metab_swap: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if metab_normal is None or metab_swap is None:
        return None
    pc_a = (metab_normal.get("per_clip") or {}).get(clip_name)
    pc_b = (metab_swap.get("per_clip") or {}).get(clip_name)
    if not pc_a or not pc_b:
        return None
    ua = pc_a.get("umberger2010_uchida2016")
    ub = pc_b.get("umberger2010_uchida2016")
    if not ua or not ub:
        return None

    # sign == +1 => FR3 clip: normal=FR3_shoe, swap=Dev3_shoe => Dev3 - FR3 = b - a.
    # sign == -1 => Dev3 clip: normal=Dev3_shoe, swap=FR3_shoe => Dev3 - FR3 = a - b.
    u_fr3, u_dev3 = (ua, ub) if sign > 0 else (ub, ua)
    row: dict[str, Any] = {
        "subject": subject,
        "checkpoint": checkpoint,
        "clip": clip_name,
        "split": clip_split_label(clip_name),
        "ref_shoe": clip_shoe_label(clip_name),
        "n_strides_fr3_shoe": int(u_fr3.get("n_strides", 0)),
        "n_strides_dev3_shoe": int(u_dev3.get("n_strides", 0)),
    }
    scalar_fields = (
        ("gross_power_w_kg", "gross_power_w_kg"),
        ("net_power_w_kg", "net_power_w_kg"),
        ("gross_power_drift_corrected_w_kg", "gross_power_dc_w_kg"),
        ("cot_gross_j_kg_m", "cot_gross_j_kg_m"),
        ("cot_gross_ref_speed_j_kg_m", "cot_gross_ref_j_kg_m"),
        ("cot_gross_drift_corrected_j_kg_m", "cot_gross_dc_j_kg_m"),
        ("speed_mps", "metab_speed_mps"),
    )
    for src_k, dst_k in scalar_fields:
        v_fr3 = _safe_float(u_fr3.get(src_k))
        v_dev3 = _safe_float(u_dev3.get(src_k))
        delta = v_dev3 - v_fr3
        row[f"{dst_k}_fr3_shoe"] = v_fr3
        row[f"{dst_k}_dev3_shoe"] = v_dev3
        row[f"delta_{dst_k}"] = delta
        if dst_k in ("gross_power_w_kg", "cot_gross_j_kg_m", "cot_gross_ref_j_kg_m", "cot_gross_dc_j_kg_m"):
            row[f"pct_{dst_k}"] = 100.0 * delta / v_fr3 if abs(v_fr3) > 1e-12 else float("nan")

    g_fr3 = u_fr3.get("by_group_w_kg") or {}
    g_dev3 = u_dev3.get("by_group_w_kg") or {}
    for grp in METAB_GROUPS:
        vf = _safe_float(g_fr3.get(grp))
        vd = _safe_float(g_dev3.get(grp))
        row[f"delta_grp_{grp}_w_kg"] = vd - vf

    c_fr3 = u_fr3.get("components_w_kg") or {}
    c_dev3 = u_dev3.get("components_w_kg") or {}
    for comp in METAB_COMPONENTS:
        vf = _safe_float(c_fr3.get(comp))
        vd = _safe_float(c_dev3.get(comp))
        row[f"delta_comp_{comp}_w_kg"] = vd - vf

    bh_a = pc_a.get("bhargava2004")
    bh_b = pc_b.get("bhargava2004")
    if bh_a and bh_b:
        b_fr3, b_dev3 = (bh_a, bh_b) if sign > 0 else (bh_b, bh_a)
        bf = _safe_float(b_fr3.get("gross_power_w_kg"))
        bd = _safe_float(b_dev3.get("gross_power_w_kg"))
        row["delta_bhargava_gross_power_w_kg"] = bd - bf
        row["pct_bhargava_gross_power"] = 100.0 * (bd - bf) / bf if abs(bf) > 1e-12 else float("nan")
    return row


def reconcile_swap_pair(
    normal_npz: Path,
    swap_npz: Path,
    *,
    subject: str,
    checkpoint: str,
    thresholds_n: tuple[float, ...] = DEFAULT_SWAP_THRESHOLDS_N,
    trim_s: float = 0.5,
    min_common: int = 10,
    normal_metab_json: Path | None = None,
    swap_metab_json: Path | None = None,
    qpos_indices: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconcile normal vs shoe-swapped rollouts on identical reference trajectories.

    Every signed contrast is expressed as ``Dev3_shoe - FR3_shoe`` on the same reference motion.
    Computes BOTH stance definitions: each rollout's own stance AND frames loaded in both rollouts.
    """
    with np.load(normal_npz, allow_pickle=True) as a, np.load(swap_npz, allow_pickle=True) as b:
        names_a = [str(x) for x in a["names"]]
        names_b = [str(x) for x in b["names"]]
        if names_a != names_b:
            raise ValueError(f"Clip name mismatch between {normal_npz} and {swap_npz}: {names_a} vs {names_b}")

        qpos_a = np.asarray(a["qpos"], dtype=np.float64)
        qpos_b = np.asarray(b["qpos"], dtype=np.float64)
        alive_a = np.asarray(a["alive"], dtype=bool)
        alive_b = np.asarray(b["alive"], dtype=bool)
        grf_a = np.asarray(a["sim_grf_z_n"], dtype=np.float64)
        grf_b = np.asarray(b["sim_grf_z_n"], dtype=np.float64)
        ref_a = np.asarray(a["ref_qpos"], dtype=np.float64)
        ref_b = np.asarray(b["ref_qpos"], dtype=np.float64)
        fps = float(a["fps"])

    qidx = qpos_indices or resolve_mujoco_qpos_indices(qpos_a.shape[-1])
    joint_map: dict[str, tuple[int, int]] = qidx["joints"]
    z_col = int(qidx["root_z"])
    xy_cols = list(qidx["root_xy"])

    # Verify identical reference joint trajectories across normal and swapped archives.
    ref_cols = [c for jn in ("hip_flexion", "knee_angle", "ankle_angle") for c in joint_map[jn]]
    ref_diff_deg = float(np.max(np.abs(np.rad2deg(ref_a[:, ref_cols] - ref_b[:, ref_cols]))))
    if not np.allclose(ref_a[:, ref_cols], ref_b[:, ref_cols], atol=1e-5, rtol=1e-5):
        raise ValueError(
            f"Reference joint angles differ between normal and swap archives (max diff {ref_diff_deg:.4f} deg)"
        )

    metab_a = json.loads(Path(normal_metab_json).read_text(encoding="utf-8")) if normal_metab_json and Path(normal_metab_json).is_file() else None
    metab_b = json.loads(Path(swap_metab_json).read_text(encoding="utf-8")) if swap_metab_json and Path(swap_metab_json).is_file() else None

    t_len = min(qpos_a.shape[0], qpos_b.shape[0])
    trim_frames = int(round(float(trim_s) * fps))
    t_idx = np.arange(t_len)
    post_trim = t_idx >= trim_frames

    per_clip_rows: list[dict[str, Any]] = []
    metab_rows: list[dict[str, Any]] = []

    for i, clip_name in enumerate(names_a):
        ref_shoe = clip_shoe_label(clip_name)
        if ref_shoe not in ("FR3", "Dev3"):
            continue
        sign = 1.0 if ref_shoe == "FR3" else -1.0
        split = clip_split_label(clip_name)

        va = alive_a[:t_len, i] & post_trim
        vb = alive_b[:t_len, i] & post_trim
        v_common = va & vb
        speed_a = _horizontal_speed_mps(qpos_a[:t_len, i, xy_cols], va, fps)
        speed_b = _horizontal_speed_mps(qpos_b[:t_len, i, xy_cols], vb, fps)
        speed_a_common = _horizontal_speed_mps(qpos_a[:t_len, i, xy_cols], v_common, fps)
        speed_b_common = _horizontal_speed_mps(qpos_b[:t_len, i, xy_cols], v_common, fps)
        delta_speed_own = sign * (speed_b - speed_a)
        delta_speed_common = sign * (speed_b_common - speed_a_common)
        delta_root_z_alive_mm = (
            sign * (float(qpos_b[:t_len, i, z_col][v_common].mean()) - float(qpos_a[:t_len, i, z_col][v_common].mean())) * 1000.0
            if np.any(v_common)
            else float("nan")
        )

        mrow = _extract_metabolic_swap_row(clip_name, subject, checkpoint, sign, metab_a, metab_b)
        if mrow is not None:
            metab_rows.append(mrow)

        for th in thresholds_n:
            for j, side in enumerate(SIDE_NAMES):
                ia = np.flatnonzero(va & (grf_a[:t_len, i, j] > th))
                ib = np.flatnonzero(vb & (grf_b[:t_len, i, j] > th))
                common = np.intersect1d(ia, ib)
                if len(common) < min_common:
                    continue
                row: dict[str, Any] = {
                    "subject": subject,
                    "checkpoint": checkpoint,
                    "clip": clip_name,
                    "split": split,
                    "ref_shoe": ref_shoe,
                    "side": side,
                    "threshold_n": float(th),
                    "n_own_normal": int(len(ia)),
                    "n_own_swap": int(len(ib)),
                    "n_common": int(len(common)),
                    "delta_stance_frames": float(sign * (len(ib) - len(ia))),
                    "delta_speed_own_mps": delta_speed_own,
                    "delta_speed_common_mps": delta_speed_common,
                    "delta_root_z_alive_mm": delta_root_z_alive_mm,
                }
                for jname in SWAP_JOINT_NAMES:
                    col = joint_map[jname][j]
                    qa = np.rad2deg(qpos_a[:t_len, i, col])
                    qb = np.rad2deg(qpos_b[:t_len, i, col])
                    own_d = float(sign * (qb[ib].mean() - qa[ia].mean()))
                    diff = sign * (qb[common] - qa[common])
                    row[f"own_{jname}_deg"] = own_d
                    row[f"matched_{jname}_deg"] = float(diff.mean())
                    row[f"rms_{jname}_deg"] = float(np.sqrt(np.mean(diff**2)))

                za = qpos_a[:t_len, i, z_col] * 1000.0
                zb = qpos_b[:t_len, i, z_col] * 1000.0
                z_diff = sign * (zb[common] - za[common])
                row["own_root_z_mm"] = float(sign * (zb[ib].mean() - za[ia].mean()))
                row["matched_root_z_mm"] = float(z_diff.mean())
                row["rms_root_z_mm"] = float(np.sqrt(np.mean(z_diff**2)))
                per_clip_rows.append(row)

    meta = {
        "subject": subject,
        "checkpoint": checkpoint,
        "normal_npz": str(normal_npz),
        "swap_npz": str(swap_npz),
        "fps": fps,
        "trim_s": float(trim_s),
        "trim_frames": trim_frames,
        "qpos_index_source": qidx["source"],
        "joint_qpos_cols": joint_map,
        "ref_max_abs_diff_deg": ref_diff_deg,
        "has_metabolics": bool(metab_rows),
    }
    return per_clip_rows, metab_rows, meta


def aggregate_swap_summary(
    per_clip_rows: list[dict[str, Any]],
    metab_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate per-clip swap contrasts by subject, checkpoint (+ checkpoint_mean), split, threshold, and side."""
    if not per_clip_rows:
        return [], []
    numeric_cols = [
        k
        for k in per_clip_rows[0]
        if k not in ("subject", "checkpoint", "clip", "split", "ref_shoe", "side", "threshold_n")
    ]
    subjects = sorted({r["subject"] for r in per_clip_rows})
    thresholds = sorted({float(r["threshold_n"]) for r in per_clip_rows})
    summary_rows: list[dict[str, Any]] = []

    for subj in subjects:
        s_rows = [r for r in per_clip_rows if r["subject"] == subj]
        ckpts = sorted({r["checkpoint"] for r in s_rows})
        for th in thresholds:
            for split in ("held-out", "train", "all"):
                for side in ("both", "right", "left"):
                    ck_agg: list[dict[str, Any]] = []
                    for ck in ckpts:
                        sub = [
                            r
                            for r in s_rows
                            if r["checkpoint"] == ck
                            and float(r["threshold_n"]) == th
                            and (split == "all" or r["split"] == split)
                            and (side == "both" or r["side"] == side)
                        ]
                        if not sub:
                            continue
                        agg: dict[str, Any] = {
                            "subject": subj,
                            "checkpoint": ck,
                            "split": split,
                            "side": side,
                            "threshold_n": th,
                            "n_rows": len(sub),
                        }
                        for col in numeric_cols:
                            agg[col] = _nanmean([_safe_float(r.get(col)) for r in sub])
                        summary_rows.append(agg)
                        ck_agg.append(agg)
                    if len(ck_agg) >= 2:
                        mean_row: dict[str, Any] = {
                            "subject": subj,
                            "checkpoint": "checkpoint_mean",
                            "split": split,
                            "side": side,
                            "threshold_n": th,
                            "n_rows": int(round(float(np.mean([r["n_rows"] for r in ck_agg])))),
                        }
                        for col in numeric_cols:
                            mean_row[col] = _nanmean([_safe_float(r.get(col)) for r in ck_agg])
                        summary_rows.append(mean_row)

    metab_summary: list[dict[str, Any]] = []
    if metab_rows:
        m_num = [k for k in metab_rows[0] if k not in ("subject", "checkpoint", "clip", "split", "ref_shoe")]
        for subj in sorted({r["subject"] for r in metab_rows}):
            s_m = [r for r in metab_rows if r["subject"] == subj]
            ckpts = sorted({r["checkpoint"] for r in s_m})
            for split in ("held-out", "train", "all"):
                ck_m: list[dict[str, Any]] = []
                for ck in ckpts:
                    sub = [r for r in s_m if r["checkpoint"] == ck and (split == "all" or r["split"] == split)]
                    if not sub:
                        continue
                    agg = {"subject": subj, "checkpoint": ck, "split": split, "n_clips": len(sub)}
                    for col in m_num:
                        agg[col] = _nanmean([_safe_float(r.get(col)) for r in sub])
                    metab_summary.append(agg)
                    ck_m.append(agg)
                if len(ck_m) >= 2:
                    mean_m = {
                        "subject": subj,
                        "checkpoint": "checkpoint_mean",
                        "split": split,
                        "n_clips": int(round(float(np.mean([r["n_clips"] for r in ck_m])))),
                    }
                    for col in m_num:
                        mean_m[col] = _nanmean([_safe_float(r.get(col)) for r in ck_m])
                    metab_summary.append(mean_m)
    return summary_rows, metab_summary


def plot_swap_reconciliation(
    summary_rows: list[dict[str, Any]],
    metab_summary: list[dict[str, Any]],
    out_png: Path,
    *,
    checkpoint: str = "008000",
    threshold_n: float = 100.0,
) -> Path:
    """Plot own-stance vs jointly-loaded stance shifts, RMS differences, root_z sag, and metabolics."""
    subjects = sorted({r["subject"] for r in summary_rows})
    pick = {}
    for s in subjects:
        cands = [
            r
            for r in summary_rows
            if r["subject"] == s
            and r["split"] == "held-out"
            and r["side"] == "both"
            and float(r["threshold_n"]) == float(threshold_n)
            and r["checkpoint"] == checkpoint
        ]
        if not cands:
            cands = [
                r
                for r in summary_rows
                if r["subject"] == s and r["side"] == "both" and float(r["threshold_n"]) == float(threshold_n)
            ]
        if cands:
            pick[s] = cands[-1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    joints = ("hip_flexion", "knee_angle", "ankle_angle")
    j_labels = ("Hip", "Knee", "Ankle")
    x = np.arange(len(joints))
    w = 0.18

    # Panel 1: Signed own-stance vs jointly-loaded stance shift (deg)
    ax = axes[0, 0]
    for si, s in enumerate(subjects):
        if s not in pick:
            continue
        r = pick[s]
        own_v = [r[f"own_{j}_deg"] for j in joints]
        mat_v = [r[f"matched_{j}_deg"] for j in joints]
        off = (si - 0.5 * (len(subjects) - 1)) * 2.1 * w
        ax.bar(x + off - 0.5 * w, own_v, width=w, label=f"{s} own stance")
        ax.bar(x + off + 0.5 * w, mat_v, width=w, hatch="//", label=f"{s} jointly loaded")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, j_labels)
    ax.set_ylabel("Dev3_shoe - FR3_shoe (deg)")
    ax.set_title(f"Signed Stance Shift (ck {checkpoint}, {threshold_n:.0f} N)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Jointly-loaded RMS difference (deg)
    ax = axes[0, 1]
    for si, s in enumerate(subjects):
        if s not in pick:
            continue
        r = pick[s]
        rms_v = [r[f"rms_{j}_deg"] for j in joints]
        off = (si - 0.5 * (len(subjects) - 1)) * w * 1.4
        ax.bar(x + off, rms_v, width=w * 1.3, label=s)
    ax.set_xticks(x, j_labels)
    ax.set_ylabel("RMS difference (deg)")
    ax.set_title("Jointly-Loaded RMS Adaptation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Root-z sag (mm) & forward speed delta
    ax = axes[1, 0]
    xs = np.arange(len(subjects))
    own_z = [pick[s]["own_root_z_mm"] if s in pick else float("nan") for s in subjects]
    mat_z = [pick[s]["matched_root_z_mm"] if s in pick else float("nan") for s in subjects]
    ax.bar(xs - 0.16, own_z, width=0.3, label="Own stance root_z (mm)")
    ax.bar(xs + 0.16, mat_z, width=0.3, hatch="//", label="Jointly loaded root_z (mm)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xs, subjects)
    ax.set_ylabel("Dev3_shoe - FR3_shoe (mm)")
    ax.set_title("Root-Z Sag on Physical Shoe Swap")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Metabolic group breakdown (W/kg)
    ax = axes[1, 1]
    if metab_summary:
        xg = np.arange(len(METAB_GROUPS))
        for si, s in enumerate(subjects):
            mc = [
                r
                for r in metab_summary
                if r["subject"] == s and r["split"] == "held-out" and r["checkpoint"] == checkpoint
            ]
            if not mc:
                mc = [r for r in metab_summary if r["subject"] == s]
            if not mc:
                continue
            r = mc[-1]
            vals = [_safe_float(r.get(f"delta_grp_{g}_w_kg")) for g in METAB_GROUPS]
            off = (si - 0.5 * (len(subjects) - 1)) * 0.35
            ax.bar(xg + off, vals, width=0.32, label=f"{s} (gross {r.get('pct_gross_power_w_kg', float('nan')):+.2f}%)")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(xg, [g.replace("_", "\n") for g in METAB_GROUPS], fontsize=8)
        ax.set_ylabel("Delta metabolic power (W/kg)")
        ax.set_title("Metabolic Breakdown (Dev3_shoe - FR3_shoe)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No metabolics.json files available", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def run_swap_reconciliation(
    *,
    logs_root: Path | None = None,
    subjects: tuple[str, ...] = ("F06", "F11"),
    checkpoints: tuple[str, ...] = DEFAULT_CHECKPOINTS,
    run_subdir: str = "v43-corridor-8k",
    normal_npz: Path | None = None,
    swap_npz: Path | None = None,
    thresholds_n: tuple[float, ...] = DEFAULT_SWAP_THRESHOLDS_N,
    trim_s: float = 0.5,
    min_common: int = 10,
    out_dir: Path,
) -> dict[str, Any]:
    """Run full physical-shoe swap reconciliation across subjects/checkpoints or an explicit pair."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    all_metab: list[dict[str, Any]] = []
    pair_meta: list[dict[str, Any]] = []

    if normal_npz is not None and swap_npz is not None:
        subj = subjects[0] if subjects else "custom"
        ck = checkpoints[0] if checkpoints else "custom"
        nm = normal_npz.parent / "metabolics" / "metabolics.json"
        sm = swap_npz.parent / "metabolics" / "metabolics.json"
        rows, mrows, meta = reconcile_swap_pair(
            normal_npz,
            swap_npz,
            subject=subj,
            checkpoint=ck,
            thresholds_n=thresholds_n,
            trim_s=trim_s,
            min_common=min_common,
            normal_metab_json=nm if nm.is_file() else None,
            swap_metab_json=sm if sm.is_file() else None,
        )
        all_rows.extend(rows)
        all_metab.extend(mrows)
        pair_meta.append(meta)
    else:
        base_logs = Path(logs_root) if logs_root is not None else (ROOT / "logs")
        for s in subjects:
            for ck in checkpoints:
                ck_tag = ck if ck.startswith("model_") else f"model_{ck}"
                ck_short = ck_tag.replace("model_", "")
                p_norm = base_logs / "subjects" / s / run_subdir / "eval_all" / ck_tag / "holdout-rollout.npz"
                p_swap = base_logs / "subjects" / s / run_subdir / "eval_swap" / ck_tag / "holdout-rollout.npz"
                if not (p_norm.is_file() and p_swap.is_file()):
                    continue
                nm = p_norm.parent / "metabolics" / "metabolics.json"
                sm = p_swap.parent / "metabolics" / "metabolics.json"
                rows, mrows, meta = reconcile_swap_pair(
                    p_norm,
                    p_swap,
                    subject=s,
                    checkpoint=ck_short,
                    thresholds_n=thresholds_n,
                    trim_s=trim_s,
                    min_common=min_common,
                    normal_metab_json=nm if nm.is_file() else None,
                    swap_metab_json=sm if sm.is_file() else None,
                )
                all_rows.extend(rows)
                all_metab.extend(mrows)
                pair_meta.append(meta)

    if not all_rows:
        raise FileNotFoundError("No valid normal/swap rollout pairs found for swap reconciliation")

    summary_rows, metab_summary = aggregate_swap_summary(all_rows, all_metab)
    _write_csv(out_dir / "swap_per_clip.csv", all_rows)
    _write_csv(out_dir / "swap_summary.csv", summary_rows)
    if all_metab:
        _write_csv(out_dir / "swap_metabolics_per_clip.csv", all_metab)
        _write_csv(out_dir / "swap_metabolics_summary.csv", metab_summary)

    ck_plot = "008000" if any(r["checkpoint"] == "008000" for r in summary_rows) else summary_rows[-1]["checkpoint"]
    plot_path = plot_swap_reconciliation(
        summary_rows,
        metab_summary,
        out_dir / "swap_reconciliation.png",
        checkpoint=ck_plot,
        threshold_n=thresholds_n[0],
    )
    report = {
        "pairs": pair_meta,
        "n_per_clip_rows": len(all_rows),
        "summary_rows": summary_rows,
        "metabolic_summary": metab_summary,
        "plot": str(plot_path),
    }
    (out_dir / "swap_summary.json").write_text(json.dumps(_json_clean(report), indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Subcommand 2: Synchronized ankle-control & 4-deg corridor trace analysis
# ---------------------------------------------------------------------------


def segment_stance_intervals(
    fz_n: np.ndarray,
    alive: np.ndarray,
    *,
    threshold_n: float = 100.0,
    trim_frames: int = 50,
    min_frames: int = 6,
    max_frames: int = 60,
) -> list[tuple[int, int]]:
    """Detect clean contact intervals [start, end) where ``alive`` and ``fz > threshold_n``."""
    T = len(fz_n)
    on = alive.astype(bool) & (np.asarray(fz_n, dtype=np.float64) > float(threshold_n))
    intervals: list[tuple[int, int]] = []
    t = max(int(trim_frames), 0)
    # Skip if already in contact at trim boundary (incomplete stance).
    while t < T and on[t]:
        t += 1
    while t < T:
        if not on[t]:
            t += 1
            continue
        start = t
        while t < T and on[t]:
            t += 1
        end = t
        # Require clean liftoff while still alive (not truncated at clip end/death).
        if end < T and bool(alive[end]) and min_frames <= (end - start) <= max_frames:
            intervals.append((start, end))
    return intervals


def _interp_101(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate a 1D stance waveform onto 101 phase points (0..100%)."""
    n = len(arr)
    if n == 1:
        return np.full(101, float(arr[0]), dtype=np.float64)
    x_src = np.linspace(0.0, 100.0, n)
    x_dst = np.linspace(0.0, 100.0, 101)
    return np.interp(x_dst, x_src, np.asarray(arr, dtype=np.float64))


def quantify_corridor_midstance(
    curves_101: dict[str, np.ndarray],
    *,
    corridor_tol_deg: float = DEFAULT_CORRIDOR_TOL_DEG,
    kp0_nm_rad: float | None = None,
) -> dict[str, Any]:
    """Directly quantify whether the 4-deg corridor permits excessive midstance dorsiflexion before response."""
    phi = np.linspace(0.0, 100.0, 101)
    mid = (phi >= 33.0) & (phi <= 67.0)
    early = phi < 33.0
    push = phi > 67.0

    q_sim = np.asarray(curves_101["q_sim_deg"], dtype=np.float64)
    q_ref = np.asarray(curves_101["q_ref_deg"], dtype=np.float64)
    q_err = np.asarray(curves_101["q_err_deg"], dtype=np.float64)
    q_abs = np.asarray(curves_101["q_abs_err_deg"], dtype=np.float64)
    excess = np.asarray(curves_101["corridor_excess_deg"], dtype=np.float64)
    in_corr = np.asarray(curves_101["in_corridor"], dtype=np.float64)
    delta_q = np.asarray(curves_101["delta_q_deg"], dtype=np.float64)
    kp = np.asarray(curves_101["kp_nm_rad"], dtype=np.float64)
    kd = np.asarray(curves_101["kd_nms_rad"], dtype=np.float64)
    kd_cap = np.asarray(curves_101["kd_cap_hit"], dtype=np.float64)
    kp_zoh = np.asarray(curves_101["kp_zoh_hit"], dtype=np.float64)
    kp_cap = np.asarray(curves_101["kp_cap_hit"], dtype=np.float64)
    tau_des = np.asarray(curves_101["tau_des_nm_kg"], dtype=np.float64)
    tau_mus = np.asarray(curves_101["tau_muscle_nm_kg"], dtype=np.float64)
    p_net = np.asarray(curves_101["power_net_w_kg"], dtype=np.float64)

    mid_err = q_err[mid]
    mid_phi = phi[mid]
    peak_mid_idx = int(np.argmax(mid_err))
    peak_mid_df_err = float(mid_err[peak_mid_idx])
    peak_mid_phase = float(mid_phi[peak_mid_idx])

    # Dorsiflexion corridor exit: first stance phase where q_sim - q_ref > +corridor_tol_deg.
    exit_idx = np.flatnonzero(q_err > float(corridor_tol_deg))
    first_df_exit_pct = float(phi[exit_idx[0]]) if exit_idx.size else float("nan")

    # Corrective plantarflexion equilibrium onset: first stance phase where delta_q < -1.0 deg.
    corr_idx = np.flatnonzero(np.isfinite(delta_q) & (delta_q < -1.0))
    first_corr_qeq_pct = float(phi[corr_idx[0]]) if corr_idx.size else float("nan")

    # Stiffness ramp onset: first stance phase where kp > 1.25 * kp0 (or peak kp phase).
    kp_finite = np.isfinite(kp)
    peak_kp_pct = float(phi[int(np.nanargmax(kp))]) if np.any(kp_finite) else float("nan")
    kp_ramp_pct = float("nan")
    if kp0_nm_rad is not None and math.isfinite(kp0_nm_rad) and np.any(kp_finite):
        ramp_idx = np.flatnonzero(kp > 1.25 * float(kp0_nm_rad))
        if ramp_idx.size:
            kp_ramp_pct = float(phi[ramp_idx[0]])

    # Mean positive dorsiflexion error on midstance samples still inside the corridor.
    in_mid_mask = mid & (in_corr >= 0.5)
    uncorr_mid_df = float(np.mean(np.maximum(q_err[in_mid_mask], 0.0))) if np.any(in_mid_mask) else 0.0
    in_corr_mid_frac = float(np.mean(in_corr[mid]))
    in_corr_stance_frac = float(np.mean(in_corr))
    lag_vs_peak = first_corr_qeq_pct - peak_mid_phase if math.isfinite(first_corr_qeq_pct) else float("nan")

    # Desired vs realized torque tracking gap during midstance.
    gap = tau_des - tau_mus
    gap_mid = gap[mid]
    gap_mid_rms = float(np.sqrt(np.nanmean(gap_mid**2))) if np.any(np.isfinite(gap_mid)) else float("nan")

    # Diagnostic conclusion: does the 4-deg corridor permit substantial midstance DF before correction?
    # True if midstance DF overshoot is >= 1.5 deg while >=50% of midstance remains inside corridor OR
    # peak midstance DF overshoot occurs before corrective plantarflexion delta_q activates (lag > 0 or absent).
    permits_excess_df = bool(
        (peak_mid_df_err >= 2.0 and in_corr_mid_frac >= 0.50)
        or (uncorr_mid_df >= 1.5 and (not math.isfinite(first_corr_qeq_pct) or lag_vs_peak > 0.0))
    )

    return {
        "corridor_tol_deg": float(corridor_tol_deg),
        "in_corridor_frac_stance": in_corr_stance_frac,
        "in_corridor_frac_early": float(np.mean(in_corr[early])),
        "in_corridor_frac_midstance": in_corr_mid_frac,
        "in_corridor_frac_pushoff": float(np.mean(in_corr[push])),
        "midstance_q_sim_peak_deg": float(np.max(q_sim[mid])),
        "midstance_q_ref_peak_deg": float(np.max(q_ref[mid])),
        "midstance_df_err_mean_deg": float(np.mean(mid_err)),
        "midstance_df_err_peak_deg": peak_mid_df_err,
        "midstance_df_err_peak_phase_pct": peak_mid_phase,
        "midstance_abs_err_mean_deg": float(np.mean(q_abs[mid])),
        "midstance_corridor_excess_mean_deg": float(np.mean(excess[mid])),
        "midstance_corridor_excess_peak_deg": float(np.max(excess[mid])),
        "corridor_uncorrected_midstance_df_deg": uncorr_mid_df,
        "midstance_delta_q_mean_deg": float(np.nanmean(delta_q[mid])) if np.any(np.isfinite(delta_q[mid])) else float("nan"),
        "midstance_delta_q_min_deg": float(np.nanmin(delta_q[mid])) if np.any(np.isfinite(delta_q[mid])) else float("nan"),
        "first_df_corridor_exit_phase_pct": first_df_exit_pct,
        "first_corrective_qeq_phase_pct": first_corr_qeq_pct,
        "qeq_response_lag_vs_peak_df_pct": lag_vs_peak,
        "kp_ramp_phase_pct": kp_ramp_pct,
        "peak_kp_phase_pct": peak_kp_pct,
        "midstance_kp_mean_nm_rad": float(np.nanmean(kp[mid])) if np.any(np.isfinite(kp[mid])) else float("nan"),
        "midstance_kd_mean_nms_rad": float(np.nanmean(kd[mid])) if np.any(np.isfinite(kd[mid])) else float("nan"),
        "stance_kd_cap_occupancy": float(np.mean(kd_cap)),
        "midstance_kd_cap_occupancy": float(np.mean(kd_cap[mid])),
        "stance_kp_zoh_occupancy": float(np.mean(kp_zoh)),
        "midstance_kp_zoh_occupancy": float(np.mean(kp_zoh[mid])),
        "stance_kp_cap_occupancy": float(np.mean(kp_cap)),
        "midstance_tau_des_mean_nm_kg": float(np.nanmean(tau_des[mid])) if np.any(np.isfinite(tau_des[mid])) else float("nan"),
        "midstance_tau_muscle_mean_nm_kg": float(np.mean(tau_mus[mid])),
        "midstance_tau_gap_rms_nm_kg": gap_mid_rms,
        "midstance_power_net_mean_w_kg": float(np.mean(p_net[mid])),
        "corridor_permits_excess_midstance_df": permits_excess_df,
    }


def analyze_ankle_control_npz(
    npz_path: Path,
    *,
    runner: str,
    split: str = "held-out",
    threshold_n: float = 100.0,
    trim_s: float = 0.5,
    min_stance_s: float = 0.10,
    max_stance_s: float = 0.45,
    corridor_tol_deg: float | None = None,
) -> dict[str, Any]:
    """Load an ``evaluate.py --record-ankle-control`` NPZ and compute phase curves, Delta, and corridor audit."""
    with np.load(npz_path, allow_pickle=True) as d:
        if "ank_q_sim_rad" not in d.files:
            raise ValueError(f"{npz_path} does not contain ank_* traces (re-run evaluate.py with --record-ankle-control)")
        names = [str(x) for x in d["names"]]
        alive = np.asarray(d["alive"], dtype=bool)
        fps = float(d["fps"])
        mass_kg = float(d["ank_body_mass_kg"]) if "ank_body_mass_kg" in d.files else 70.0
        tol_deg = (
            float(corridor_tol_deg)
            if corridor_tol_deg is not None
            else float(np.rad2deg(float(d["ank_corridor_tol_rad"])))
            if "ank_corridor_tol_rad" in d.files
            else DEFAULT_CORRIDOR_TOL_DEG
        )
        kp0 = np.asarray(d["ank_kp0_nm_rad"], dtype=np.float64) if "ank_kp0_nm_rad" in d.files else np.full(2, np.nan)
        kp_zoh = np.asarray(d["ank_kp_zoh_max_nm_rad"], dtype=np.float64) if "ank_kp_zoh_max_nm_rad" in d.files else np.full(2, np.nan)
        kd_max = np.asarray(d["ank_kd_runtime_max_nms_rad"], dtype=np.float64) if "ank_kd_runtime_max_nms_rad" in d.files else np.full(2, np.nan)

        q_ref = np.rad2deg(np.asarray(d["ank_q_ref_rad"], dtype=np.float64))
        qd_ref = np.rad2deg(np.asarray(d["ank_qd_ref_rad_s"], dtype=np.float64))
        q_sim = np.rad2deg(np.asarray(d["ank_q_sim_rad"], dtype=np.float64))
        qd_sim = np.rad2deg(np.asarray(d["ank_qd_sim_rad_s"], dtype=np.float64))
        q_eq = np.rad2deg(np.asarray(d["ank_q_eq_rad"], dtype=np.float64))
        delta_q = np.rad2deg(np.asarray(d["ank_delta_q_rad"], dtype=np.float64))
        q_err = np.rad2deg(np.asarray(d["ank_q_err_rad"], dtype=np.float64))
        q_abs = np.rad2deg(np.asarray(d["ank_q_abs_err_rad"], dtype=np.float64))
        excess = np.maximum(q_abs - tol_deg, 0.0)
        in_corr = (q_abs <= tol_deg).astype(np.float64)

        kp = np.asarray(d["ank_kp_nm_rad"], dtype=np.float64)
        kd = np.asarray(d["ank_kd_nms_rad"], dtype=np.float64)
        kd_cap = np.asarray(d["ank_kd_cap_hit"], dtype=np.float64)
        kp_zoh_hit = np.asarray(d["ank_kp_zoh_hit"], dtype=np.float64)
        kp_cap = np.asarray(d["ank_kp_cap_hit"], dtype=np.float64)

        tau_des = np.asarray(d["ank_tau_des_nm"], dtype=np.float64) / mass_kg
        tau_des_stiff = np.asarray(d["ank_tau_des_stiff_nm"], dtype=np.float64) / mass_kg
        tau_des_damp = np.asarray(d["ank_tau_des_damp_nm"], dtype=np.float64) / mass_kg
        tau_mus = np.asarray(d["ank_tau_muscle_nm"], dtype=np.float64) / mass_kg
        tau_pas = np.asarray(d["ank_tau_passive_nm"], dtype=np.float64) / mass_kg
        tau_net = np.asarray(d["ank_tau_net_nm"], dtype=np.float64) / mass_kg
        ext_mom = np.asarray(d["ank_ext_moment_nm"], dtype=np.float64) / mass_kg
        grf_z = np.asarray(d["ank_grf_xyz_n"], dtype=np.float64)[..., 2]
        p_net = np.asarray(d["ank_power_net_w"], dtype=np.float64) / mass_kg
        p_mus = np.asarray(d["ank_power_muscle_w"], dtype=np.float64) / mass_kg

    channels: dict[str, np.ndarray] = {
        "q_ref_deg": q_ref,
        "qd_ref_deg_s": qd_ref,
        "q_sim_deg": q_sim,
        "qd_sim_deg_s": qd_sim,
        "q_eq_deg": q_eq,
        "delta_q_deg": delta_q,
        "q_err_deg": q_err,
        "q_abs_err_deg": q_abs,
        "corridor_excess_deg": excess,
        "in_corridor": in_corr,
        "kp_nm_rad": kp,
        "kd_nms_rad": kd,
        "kd_cap_hit": kd_cap,
        "kp_zoh_hit": kp_zoh_hit,
        "kp_cap_hit": kp_cap,
        "tau_des_nm_kg": tau_des,
        "tau_des_stiff_nm_kg": tau_des_stiff,
        "tau_des_damp_nm_kg": tau_des_damp,
        "tau_muscle_nm_kg": tau_mus,
        "tau_passive_nm_kg": tau_pas,
        "tau_net_nm_kg": tau_net,
        "ext_moment_nm_kg": ext_mom,
        "tau_gap_nm_kg": tau_des - tau_mus,
        "grf_z_n": grf_z,
        "grf_z_bw": grf_z / (mass_kg * GRAVITY_MPS2),
        "power_net_w_kg": p_net,
        "power_muscle_w_kg": p_mus,
    }

    trim_frames = int(round(float(trim_s) * fps))
    min_frames = max(3, int(round(float(min_stance_s) * fps)))
    max_frames = max(min_frames + 1, int(round(float(max_stance_s) * fps)))

    sides_out: dict[str, Any] = {}
    corridor_rows: list[dict[str, Any]] = []
    for si, side in enumerate(SIDE_NAMES):
        by_shoe_trials: dict[str, list[dict[str, np.ndarray]]] = {"FR3": [], "Dev3": []}
        trial_counts: dict[str, list[dict[str, Any]]] = {"FR3": [], "Dev3": []}
        for ci, cname in enumerate(names):
            c_split = clip_split_label(cname)
            if split != "all" and c_split != split:
                continue
            shoe = clip_shoe_label(cname)
            if shoe not in by_shoe_trials:
                continue
            intervals = segment_stance_intervals(
                grf_z[:, ci, si],
                alive[:, ci],
                threshold_n=threshold_n,
                trim_frames=trim_frames,
                min_frames=min_frames,
                max_frames=max_frames,
            )
            if not intervals:
                continue
            trial_curves: dict[str, np.ndarray] = {}
            for k, arr in channels.items():
                segs = [_interp_101(arr[s:e, ci, si]) for s, e in intervals]
                trial_curves[k] = np.mean(segs, axis=0)
            by_shoe_trials[shoe].append(trial_curves)
            trial_counts[shoe].append(
                {
                    "clip": cname,
                    "trial": clip_trial_label(cname),
                    "n_stances": len(intervals),
                    "mean_stance_ms": float(np.mean([(e - s) * 1000.0 / fps for s, e in intervals])),
                }
            )

        shoe_curves: dict[str, dict[str, np.ndarray]] = {}
        corridor_by_shoe: dict[str, dict[str, Any]] = {}
        for shoe in ("FR3", "Dev3"):
            if not by_shoe_trials[shoe]:
                continue
            avg_c = {k: np.mean([tc[k] for tc in by_shoe_trials[shoe]], axis=0) for k in channels}
            shoe_curves[shoe] = avg_c
            ca = quantify_corridor_midstance(avg_c, corridor_tol_deg=tol_deg, kp0_nm_rad=float(kp0[si]))
            corridor_by_shoe[shoe] = ca
            corridor_rows.append(
                {
                    "runner": runner,
                    "split": split,
                    "side": side,
                    "shoe": shoe,
                    "threshold_n": float(threshold_n),
                    "n_trials": len(by_shoe_trials[shoe]),
                    "n_stances": int(sum(t["n_stances"] for t in trial_counts[shoe])),
                    **ca,
                }
            )

        delta_curves: dict[str, np.ndarray] | None = None
        if "FR3" in shoe_curves and "Dev3" in shoe_curves:
            delta_curves = {k: shoe_curves["Dev3"][k] - shoe_curves["FR3"][k] for k in channels}
        sides_out[side] = {
            "trials": trial_counts,
            "curves": shoe_curves,
            "delta": delta_curves,
            "corridor": corridor_by_shoe,
            "kp0_nm_rad": float(kp0[si]),
            "kp_zoh_max_nm_rad": float(kp_zoh[si]),
            "kd_runtime_max_nms_rad": float(kd_max[si]),
        }

    return {
        "runner": runner,
        "npz_path": str(npz_path),
        "split": split,
        "threshold_n": float(threshold_n),
        "fps": fps,
        "body_mass_kg": mass_kg,
        "corridor_tol_deg": tol_deg,
        "sides": sides_out,
        "corridor_rows": corridor_rows,
    }


def compare_runners_ankle_control(f06_res: dict[str, Any], f11_res: dict[str, Any]) -> dict[str, Any]:
    """Compute F11 - F06 runner-by-shoe interaction curves ``D(phi) = Delta_F11(phi) - Delta_F06(phi)``."""
    phi = np.linspace(0.0, 100.0, 101)
    phase_points = (0, 15, 33, 50, 67, 85, 100)
    out: dict[str, Any] = {"sides": {}}
    for side in SIDE_NAMES:
        d6 = f06_res["sides"][side]["delta"]
        d11 = f11_res["sides"][side]["delta"]
        if d6 is None or d11 is None:
            out["sides"][side] = {"available": False}
            continue
        D = {k: d11[k] - d6[k] for k in d6 if k in d11}
        # Identify first stance phase where |D_q_sim - D_q_ref| exceeds 1 deg or where D_q_sim converges while D_q_ref separates.
        ref_sep = np.abs(D["q_ref_deg"])
        sim_sep = np.abs(D["q_sim_deg"])
        conv_idx = np.flatnonzero((ref_sep >= 1.5) & (sim_sep < 0.5 * ref_sep))
        first_conv_pct = float(phi[conv_idx[0]]) if conv_idx.size else float("nan")
        checkpoints = {}
        for p in phase_points:
            checkpoints[f"p{p:03d}"] = {
                "D_q_ref_deg": float(D["q_ref_deg"][p]),
                "D_q_sim_deg": float(D["q_sim_deg"][p]),
                "D_q_eq_deg": float(D["q_eq_deg"][p]),
                "D_qd_sim_deg_s": float(D["qd_sim_deg_s"][p]),
                "D_kp_nm_rad": float(D["kp_nm_rad"][p]),
                "D_kd_nms_rad": float(D["kd_nms_rad"][p]),
                "D_tau_des_nm_kg": float(D["tau_des_nm_kg"][p]),
                "D_tau_muscle_nm_kg": float(D["tau_muscle_nm_kg"][p]),
                "D_ext_moment_nm_kg": float(D["ext_moment_nm_kg"][p]),
                "D_power_net_w_kg": float(D["power_net_w_kg"][p]),
            }
        out["sides"][side] = {
            "available": True,
            "D_curves": D,
            "first_sim_convergence_phase_pct": first_conv_pct,
            "phase_checkpoints": checkpoints,
        }
    return out


def plot_runner_ankle_control(runner_res: dict[str, Any], side: str, out_png: Path) -> Path | None:
    """Plot synchronized FR3, Dev3, and Delta = Dev3 - FR3 ankle control traces for one runner & side."""
    sdata = runner_res["sides"][side]
    curves = sdata["curves"]
    delta = sdata["delta"]
    if not curves:
        return None
    phi = np.linspace(0.0, 100.0, 101)
    tol = float(runner_res["corridor_tol_deg"])

    fig, axes = plt.subplots(4, 2, figsize=(13, 13), sharex=True, constrained_layout=True)
    colors = {"FR3": "#1f77b4", "Dev3": "#d62728"}

    # (0,0) Angles: q_ref, q_sim, q_eq + 4-deg corridor band around FR3 q_ref
    ax = axes[0, 0]
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["q_sim_deg"], color=col, lw=2.0, label=f"{shoe} q_sim")
        ax.plot(phi, c["q_ref_deg"], color=col, lw=1.2, ls="--", label=f"{shoe} q_ref")
        if np.any(np.isfinite(c["q_eq_deg"])):
            ax.plot(phi, c["q_eq_deg"], color=col, lw=1.2, ls=":", label=f"{shoe} q_eq")
    if "FR3" in curves:
        qr = curves["FR3"]["q_ref_deg"]
        ax.fill_between(phi, qr - tol, qr + tol, color="gray", alpha=0.14, label=f"+/-{tol:.0f} deg corridor")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(f"{runner_res['runner']} ({side}) Ankle Angles & q_eq")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (0,1) Corridor residual (q_sim - q_ref) & delta_q = q_eq - q_ref_next
    ax = axes[0, 1]
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["q_err_deg"], color=col, lw=2.0, label=f"{shoe} q_sim - q_ref")
        if np.any(np.isfinite(c["delta_q_deg"])):
            ax.plot(phi, c["delta_q_deg"], color=col, lw=1.3, ls="--", label=f"{shoe} delta_q")
    ax.axhline(+tol, color="k", ls=":", lw=1.0, label=f"+/-{tol:.0f} deg corridor")
    ax.axhline(-tol, color="k", ls=":", lw=1.0)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.axvspan(33.0, 67.0, color="gold", alpha=0.10)
    ax.set_ylabel("Error / Offset (deg)")
    ax.set_title("Corridor Residual & Equilibrium Offset")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (1,0) Angular velocity
    ax = axes[1, 0]
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["qd_sim_deg_s"], color=col, lw=2.0, label=f"{shoe} qd_sim")
        ax.plot(phi, c["qd_ref_deg_s"], color=col, lw=1.2, ls="--", label=f"{shoe} qd_ref")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylabel("Velocity (deg/s)")
    ax.set_title("Ankle Angular Velocity")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (1,1) Learned kp, kd & damping-cap occupancy
    ax = axes[1, 1]
    ax2 = ax.twinx()
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["kp_nm_rad"], color=col, lw=1.8, label=f"{shoe} kp")
        ax2.plot(phi, c["kd_nms_rad"], color=col, lw=1.4, ls="--", label=f"{shoe} kd")
        ax2.fill_between(phi, 0.0, c["kd_cap_hit"] * (sdata["kd_runtime_max_nms_rad"] if math.isfinite(sdata["kd_runtime_max_nms_rad"]) else 1.0), color=col, alpha=0.08)
    if math.isfinite(sdata["kd_runtime_max_nms_rad"]):
        ax2.axhline(sdata["kd_runtime_max_nms_rad"], color="k", ls=":", lw=1.0, label="kd_runtime_max")
    ax.set_ylabel("kp (Nm/rad)")
    ax2.set_ylabel("kd (Nm*s/rad)")
    ax.set_title("Learned Stiffness kp, Damping kd & Cap Occupancy")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

    # (2,0) Desired vs realized muscle, passive & external moments
    ax = axes[2, 0]
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["tau_des_nm_kg"], color=col, lw=1.8, ls="--", label=f"{shoe} tau_des")
        ax.plot(phi, c["tau_muscle_nm_kg"], color=col, lw=2.0, label=f"{shoe} tau_muscle")
        ax.plot(phi, c["ext_moment_nm_kg"], color=col, lw=1.1, ls=":", label=f"{shoe} ext_mom")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylabel("Moment (Nm/kg)")
    ax.set_title("Desired Impedance vs Realized Muscle & External Moment")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (2,1) GRF & Ankle Power
    ax = axes[2, 1]
    axp = ax.twinx()
    for shoe in ("FR3", "Dev3"):
        if shoe not in curves:
            continue
        c = curves[shoe]
        col = colors[shoe]
        ax.plot(phi, c["power_net_w_kg"], color=col, lw=2.0, label=f"{shoe} Power")
        axp.plot(phi, c["grf_z_bw"], color=col, lw=1.2, ls="--", label=f"{shoe} Fz (BW)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylabel("Ankle Power (W/kg)")
    axp.set_ylabel("Vertical GRF (BW)")
    ax.set_title("Ankle Power & Vertical GRF")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axp.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

    # (3,0) Delta (Dev3 - FR3): angles & q_eq
    ax = axes[3, 0]
    if delta is not None:
        ax.plot(phi, delta["q_ref_deg"], color="k", ls="--", lw=1.5, label="Delta q_ref")
        ax.plot(phi, delta["q_sim_deg"], color="#2ca02c", lw=2.0, label="Delta q_sim")
        if np.any(np.isfinite(delta["q_eq_deg"])):
            ax.plot(phi, delta["q_eq_deg"], color="#9467bd", lw=1.5, ls=":", label="Delta q_eq")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel("Stance Phase (%)")
    ax.set_ylabel("Dev3 - FR3 (deg)")
    ax.set_title("Shoe Contrast Delta: Angles & q_eq")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # (3,1) Delta (Dev3 - FR3): moments & power
    ax = axes[3, 1]
    if delta is not None:
        ax.plot(phi, delta["tau_des_nm_kg"], color="#9467bd", ls="--", lw=1.5, label="Delta tau_des (Nm/kg)")
        ax.plot(phi, delta["tau_muscle_nm_kg"], color="#2ca02c", lw=2.0, label="Delta tau_muscle (Nm/kg)")
        ax.plot(phi, delta["ext_moment_nm_kg"], color="#ff7f0e", lw=1.4, label="Delta ext_mom (Nm/kg)")
        ax.plot(phi, 0.2 * delta["power_net_w_kg"], color="#d62728", ls=":", lw=1.6, label="0.2 * Delta Power (W/kg)")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xlabel("Stance Phase (%)")
    ax.set_ylabel("Dev3 - FR3")
    ax.set_title("Shoe Contrast Delta: Moments & Power")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def plot_f06_vs_f11_overlay(
    f06_res: dict[str, Any],
    f11_res: dict[str, Any],
    comp: dict[str, Any],
    side: str,
    out_png: Path,
) -> Path | None:
    """Overlay Delta_F06, Delta_F11, and D = Delta_F11 - Delta_F06 across synchronized ankle channels."""
    sc = comp["sides"][side]
    if not sc.get("available"):
        return None
    phi = np.linspace(0.0, 100.0, 101)
    d6 = f06_res["sides"][side]["delta"]
    d11 = f11_res["sides"][side]["delta"]
    D = sc["D_curves"]

    panels = [
        ("q_sim_deg", "q_ref_deg", "Ankle Angle (deg)"),
        ("q_eq_deg", "delta_q_deg", "Equilibrium q_eq (deg)"),
        ("qd_sim_deg_s", None, "Ankle Velocity (deg/s)"),
        ("kp_nm_rad", None, "Learned kp (Nm/rad)"),
        ("tau_muscle_nm_kg", "tau_des_nm_kg", "Muscle vs Desired Moment (Nm/kg)"),
        ("power_net_w_kg", None, "Ankle Net Power (W/kg)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, constrained_layout=True)
    for ax, (key, ref_key, title) in zip(axes.flat, panels, strict=True):
        ax.plot(phi, d6[key], color="#1f77b4", lw=1.8, label="Delta F06")
        ax.plot(phi, d11[key], color="#d62728", lw=1.8, label="Delta F11")
        ax.plot(phi, D[key], color="k", lw=2.2, label="D = F11 - F06")
        if ref_key is not None and ref_key in D:
            ax.plot(phi, D[ref_key], color="gray", ls="--", lw=1.3, label=f"D ({ref_key})")
        ax.axhline(0.0, color="k", lw=0.7)
        ax.axvspan(33.0, 67.0, color="gold", alpha=0.08)
        ax.set_title(f"{title} ({side})")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Stance Phase (%)")
    axes[-1, 1].set_xlabel("Stance Phase (%)")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def replay_with_ankle_control(
    *,
    checkpoint: Path,
    motion_file: Path,
    out_npz: Path,
    task: str = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP",
    shoe_calibration: Path | None = None,
    subject_scale: Path | None = None,
    env_yaml: Path | None = None,
    device: str = "cuda:0",
    use_graph: bool = True,
    record_biomechanics: bool = False,
) -> dict[str, Any]:
    """Replay a checkpoint with ``evaluate.py --record-ankle-control`` into ``out_npz``."""
    import torch
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build, evaluate

    cal = json.loads(Path(shoe_calibration).read_text(encoding="utf-8")) if shoe_calibration else None
    mount = cal["shoe_mount"] if cal else None
    scale_src: dict | Path | None = subject_scale or (cal.get("subject_scale") if cal else None)
    if scale_src is None:
        scale_src = torch.load(checkpoint, map_location="cpu", weights_only=False).get("subject_scale")
    if env_yaml is None:
        cand = Path(checkpoint).resolve().parent / "params" / "env.yaml"
        if cand.is_file():
            env_yaml = cand
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    env, runner = build(
        task,
        str(motion_file),
        device,
        copies=1,
        shoe_mount=mount,
        subject_scale=scale_src,
        env_yaml=env_yaml,
    )
    try:
        runner.load(str(checkpoint), load_cfg={"actor": True})
        return evaluate(
            env,
            runner,
            record=str(out_npz),
            use_graph=use_graph,
            record_biomechanics=record_biomechanics,
            record_ankle_control=True,
        )
    finally:
        env.close()


def run_trace_ankle(
    *,
    f06_npz: Path | None = None,
    f11_npz: Path | None = None,
    out_dir: Path,
    split: str = "held-out",
    threshold_n: float = 100.0,
    trim_s: float = 0.5,
    min_stance_s: float = 0.10,
    max_stance_s: float = 0.45,
    corridor_tol_deg: float | None = None,
) -> dict[str, Any]:
    """Analyze synchronized ankle-control NPZ(s), emit corridor audit CSV/JSON, curves NPZ, and PNGs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runners: dict[str, dict[str, Any]] = {}
    corridor_rows: list[dict[str, Any]] = []
    plots: list[str] = []
    npz_export: dict[str, np.ndarray] = {"phase_pct": np.linspace(0.0, 100.0, 101)}

    for label, path in (("F06", f06_npz), ("F11", f11_npz)):
        if path is None:
            continue
        res = analyze_ankle_control_npz(
            path,
            runner=label,
            split=split,
            threshold_n=threshold_n,
            trim_s=trim_s,
            min_stance_s=min_stance_s,
            max_stance_s=max_stance_s,
            corridor_tol_deg=corridor_tol_deg,
        )
        runners[label] = res
        corridor_rows.extend(res["corridor_rows"])
        for side in SIDE_NAMES:
            p = plot_runner_ankle_control(res, side, out_dir / f"ankle_control_{label}_{side}.png")
            if p is not None:
                plots.append(str(p))
            sdata = res["sides"][side]
            for shoe, cdict in sdata["curves"].items():
                for k, arr in cdict.items():
                    npz_export[f"{label}__{side}__{shoe}__{k}"] = arr
            if sdata["delta"] is not None:
                for k, arr in sdata["delta"].items():
                    npz_export[f"{label}__{side}__delta__{k}"] = arr

    comparison: dict[str, Any] | None = None
    if "F06" in runners and "F11" in runners:
        comparison = compare_runners_ankle_control(runners["F06"], runners["F11"])
        for side in SIDE_NAMES:
            p = plot_f06_vs_f11_overlay(
                runners["F06"], runners["F11"], comparison, side, out_dir / f"ankle_control_f06_vs_f11_{side}.png"
            )
            if p is not None:
                plots.append(str(p))
            sc = comparison["sides"][side]
            if sc.get("available"):
                for k, arr in sc["D_curves"].items():
                    npz_export[f"D__{side}__{k}"] = arr

    _write_csv(out_dir / "corridor_audit.csv", corridor_rows)
    np.savez_compressed(out_dir / "ankle_control_phase_curves.npz", **npz_export)

    summary = {
        "split": split,
        "threshold_n": float(threshold_n),
        "runners": {
            k: {
                "npz_path": v["npz_path"],
                "body_mass_kg": v["body_mass_kg"],
                "corridor_tol_deg": v["corridor_tol_deg"],
                "sides": {
                    side: {
                        "trials": v["sides"][side]["trials"],
                        "corridor": v["sides"][side]["corridor"],
                    }
                    for side in SIDE_NAMES
                },
            }
            for k, v in runners.items()
        },
        "comparison_f11_minus_f06": (
            {
                side: {k: v for k, v in sc.items() if k != "D_curves"}
                for side, sc in comparison["sides"].items()
            }
            if comparison is not None
            else None
        ),
        "plots": plots,
    }
    (out_dir / "ankle_control_summary.json").write_text(json.dumps(_json_clean(summary), indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 3: Standardized runner-by-shoe interaction scorecard
# ---------------------------------------------------------------------------


def _load_checkpoint_summary_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _index_summary_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, float, str], dict[str, Any]]:
    idx: dict[tuple[str, str, float, str], dict[str, Any]] = {}
    for r in rows:
        key = (str(r["split"]), str(r["side"]), float(r["threshold_n"]), str(r["checkpoint"]))
        idx[key] = r
    return idx


def _resolve_target_override(
    targets_override: dict[str, Any] | None,
    *,
    metric: str,
    split: str,
    side: str,
    threshold_n: float,
    scale: float,
) -> dict[str, float] | None:
    """Resolve optional validated v44.2A/B measured target override for one (metric, split, side, threshold)."""
    if not targets_override:
        return None
    # Support nested key "{split}|{side}|{int(th)}" or flat "targets" dict.
    scoped = targets_override.get("by_slice") or {}
    slice_key = f"{split}|{side}|{int(round(threshold_n))}"
    tmap = scoped.get(slice_key) or targets_override.get("targets") or targets_override
    entry = tmap.get(metric)
    if not isinstance(entry, dict):
        return None
    # Override values can already be in display units (e.g. mm for CoP) if "in_display_units": True, else native CSV units.
    mult = 1.0 if entry.get("in_display_units", False) else float(scale)
    f06_d = _safe_float(entry.get("F06_delta")) * mult if "F06_delta" in entry else float("nan")
    f11_d = _safe_float(entry.get("F11_delta")) * mult if "F11_delta" in entry else float("nan")
    d_val = _safe_float(entry.get("D")) * mult if "D" in entry else (f11_d - f06_d)
    d_range = entry.get("D_range")
    d_lo = _safe_float(d_range[0]) * mult if isinstance(d_range, (list, tuple)) and len(d_range) == 2 else float("nan")
    d_hi = _safe_float(d_range[1]) * mult if isinstance(d_range, (list, tuple)) and len(d_range) == 2 else float("nan")
    return {
        "F06_delta": f06_d,
        "F11_delta": f11_d,
        "D": d_val,
        "D_lo": d_lo,
        "D_hi": d_hi,
    }


def compute_interaction_scorecard(
    variants: dict[str, tuple[Path, Path]],
    *,
    metrics: tuple[tuple[str, str, float, int], ...] = SCORECARD_HEADLINE_METRICS + SCORECARD_EXTENDED_METRICS,
    splits: tuple[str, ...] = ("held-out", "train"),
    sides: tuple[str, ...] = ("right", "left"),
    thresholds_n: tuple[float, ...] = DEFAULT_SWAP_THRESHOLDS_N,
    checkpoints: tuple[str, ...] = ("model_007000", "model_007500", "model_008000", "checkpoint_mean"),
    targets_override: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute standardized runner-by-shoe interaction rows and cross-checkpoint consistency."""
    rows_out: list[dict[str, Any]] = []
    consistency_out: list[dict[str, Any]] = []

    for variant_name, (f06_csv, f11_csv) in variants.items():
        idx6 = _index_summary_rows(_load_checkpoint_summary_csv(f06_csv))
        idx11 = _index_summary_rows(_load_checkpoint_summary_csv(f11_csv))
        for split in splits:
            for side in sides:
                for th in thresholds_n:
                    h6 = idx6.get((split, side, float(th), "human"))
                    h11 = idx11.get((split, side, float(th), "human"))
                    for metric, label, scale, _decimals in metrics:
                        ov = _resolve_target_override(
                            targets_override,
                            metric=metric,
                            split=split,
                            side=side,
                            threshold_n=float(th),
                            scale=scale,
                        )
                        ck_D_sims: dict[str, float] = {}
                        for ck in checkpoints:
                            s6 = idx6.get((split, side, float(th), ck))
                            s11 = idx11.get((split, side, float(th), ck))
                            if s6 is None or s11 is None:
                                continue
                            s6_d = _safe_float(s6.get(f"{metric}__delta")) * scale
                            s11_d = _safe_float(s11.get(f"{metric}__delta")) * scale
                            if not (math.isfinite(s6_d) and math.isfinite(s11_d)):
                                continue

                            if ov is not None:
                                m6_d = ov["F06_delta"]
                                m11_d = ov["F11_delta"]
                                D_meas = ov["D"]
                                d_lo, d_hi = ov["D_lo"], ov["D_hi"]
                                target_src = "override"
                            else:
                                m6_d = _safe_float(h6.get(f"{metric}__delta")) * scale if h6 else float("nan")
                                m11_d = _safe_float(h11.get(f"{metric}__delta")) * scale if h11 else float("nan")
                                D_meas = m11_d - m6_d
                                d_lo = d_hi = float("nan")
                                target_src = "checkpoint_summary_human"

                            D_sim = s11_d - s6_d
                            err_f06 = s6_d - m6_d
                            err_f11 = s11_d - m11_d
                            D_err = D_sim - D_meas

                            # Shared excess (absolute level shift vs human, scored separately from Delta & D).
                            s6_fr3 = _safe_float(s6.get(f"{metric}__FR3")) * scale
                            s6_dev3 = _safe_float(s6.get(f"{metric}__Dev3")) * scale
                            s11_fr3 = _safe_float(s11.get(f"{metric}__FR3")) * scale
                            s11_dev3 = _safe_float(s11.get(f"{metric}__Dev3")) * scale
                            m6_fr3 = _safe_float(h6.get(f"{metric}__FR3")) * scale if h6 else float("nan")
                            m6_dev3 = _safe_float(h6.get(f"{metric}__Dev3")) * scale if h6 else float("nan")
                            m11_fr3 = _safe_float(h11.get(f"{metric}__FR3")) * scale if h11 else float("nan")
                            m11_dev3 = _safe_float(h11.get(f"{metric}__Dev3")) * scale if h11 else float("nan")
                            excess_vals = [s6_fr3 - m6_fr3, s6_dev3 - m6_dev3, s11_fr3 - m11_fr3, s11_dev3 - m11_dev3]
                            shared_excess = _nanmean(excess_vals)

                            in_range = (
                                bool(d_lo <= D_sim <= d_hi)
                                if (math.isfinite(d_lo) and math.isfinite(d_hi))
                                else None
                            )
                            rows_out.append(
                                {
                                    "variant": variant_name,
                                    "split": split,
                                    "side": side,
                                    "threshold_n": float(th),
                                    "checkpoint": ck,
                                    "metric": metric,
                                    "label": label,
                                    "scale": float(scale),
                                    "target_source": target_src,
                                    "delta_f06_meas": m6_d,
                                    "delta_f06_sim": s6_d,
                                    "err_f06": err_f06,
                                    "delta_f11_meas": m11_d,
                                    "delta_f11_sim": s11_d,
                                    "err_f11": err_f11,
                                    "D_meas": D_meas,
                                    "D_sim": D_sim,
                                    "D_err": D_err,
                                    "abs_D_err": abs(D_err) if math.isfinite(D_err) else float("nan"),
                                    "mean_abs_indiv_err": (
                                        0.5 * (abs(err_f06) + abs(err_f11))
                                        if (math.isfinite(err_f06) and math.isfinite(err_f11))
                                        else float("nan")
                                    ),
                                    "shared_excess_mean": shared_excess,
                                    "target_D_lo": d_lo,
                                    "target_D_hi": d_hi,
                                    "in_target_range": in_range,
                                }
                            )
                            if ck.startswith("model_"):
                                ck_D_sims[ck] = D_sim
                        if ck_D_sims:
                            vals = list(ck_D_sims.values())
                            signs = {1 if v > 0 else (-1 if v < 0 else 0) for v in vals}
                            consistency_out.append(
                                {
                                    "variant": variant_name,
                                    "split": split,
                                    "side": side,
                                    "threshold_n": float(th),
                                    "metric": metric,
                                    "label": label,
                                    "n_checkpoints": len(vals),
                                    "ck_D_sim_mean": float(np.mean(vals)),
                                    "ck_D_sim_std": float(np.std(vals)),
                                    "ck_D_sim_min": float(np.min(vals)),
                                    "ck_D_sim_max": float(np.max(vals)),
                                    "sign_consistent": len(signs) == 1 and 0 not in signs,
                                    "ck_D_values_json": json.dumps({k: round(v, 5) for k, v in ck_D_sims.items()}),
                                }
                            )
    return rows_out, consistency_out


def render_scorecard_markdown(
    scorecard_rows: list[dict[str, Any]],
    consistency_rows: list[dict[str, Any]],
    *,
    split: str = "held-out",
    side: str = "right",
    threshold_n: float = 100.0,
    checkpoint: str = "checkpoint_mean",
) -> str:
    """Render standardized Markdown interaction tables matching docs/shoemimic-digital-twin-review.md."""
    headline_order = {m: (i, dec) for i, (m, _, _, dec) in enumerate(SCORECARD_HEADLINE_METRICS)}
    variants = list(dict.fromkeys(r["variant"] for r in scorecard_rows))
    cons_map = {
        (r["variant"], r["split"], r["side"], float(r["threshold_n"]), r["metric"]): r
        for r in consistency_rows
    }
    lines = [
        f"# v44.2 Runner-by-Shoe Interaction Scorecard ({split}, {side}, {threshold_n:.0f} N, {checkpoint})",
        "",
        "Convention: `Delta = Dev3 - FR3`, `D = Delta_F11 - Delta_F06`, signed error `D_err = D_sim - D_meas`.",
        f"Metabolic reference (PRE held outside tuning): F06 +{HUMAN_METABOLIC_REFERENCE['F06_dev3_vs_fr3_pct']:.3f}%, "
        f"F11 +{HUMAN_METABOLIC_REFERENCE['F11_dev3_vs_fr3_pct']:.3f}%, separation +{HUMAN_METABOLIC_REFERENCE['separation_pp']:.3f} pp.",
        "",
    ]

    def _fmt(v: float, dec: int) -> str:
        return "nan" if not math.isfinite(v) else f"{v:+.{dec}f}"

    for var in variants:
        sub = [
            r
            for r in scorecard_rows
            if r["variant"] == var
            and r["split"] == split
            and r["side"] == side
            and float(r["threshold_n"]) == float(threshold_n)
            and r["checkpoint"] == checkpoint
            and r["metric"] in headline_order
        ]
        sub.sort(key=lambda r: headline_order[r["metric"]][0])
        lines.append(f"## Variant: `{var}`")
        lines.append("")
        lines.append(
            "| Outcome | F06 meas Δ | F06 sim Δ | F06 err | F11 meas Δ | F11 sim Δ | F11 err | Meas D | Sim D | D_sim − D_meas | Shared excess | Sign consistent |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for r in sub:
            dec = headline_order[r["metric"]][1]
            cinfo = cons_map.get((var, split, side, float(threshold_n), r["metric"]))
            s_ok = "yes" if (cinfo and cinfo["sign_consistent"]) else ("no" if cinfo else "n/a")
            lines.append(
                f"| {r['label']} | {_fmt(r['delta_f06_meas'], dec)} | {_fmt(r['delta_f06_sim'], dec)} | {_fmt(r['err_f06'], dec)} | "
                f"{_fmt(r['delta_f11_meas'], dec)} | {_fmt(r['delta_f11_sim'], dec)} | {_fmt(r['err_f11'], dec)} | "
                f"**{_fmt(r['D_meas'], dec)}** | **{_fmt(r['D_sim'], dec)}** | **{_fmt(r['D_err'], dec)}** | "
                f"{_fmt(r['shared_excess_mean'], dec)} | {s_ok} |"
            )
        lines.append("")
    return "\n".join(lines)


def plot_interaction_scorecard(
    scorecard_rows: list[dict[str, Any]],
    out_png: Path,
    *,
    split: str = "held-out",
    side: str = "right",
    threshold_n: float = 100.0,
    checkpoint: str = "checkpoint_mean",
) -> Path | None:
    """Plot measured vs simulated Delta_F06, Delta_F11, and D across variants for headline outcomes."""
    plot_metrics = (
        ("ankle_angle_stance_pos_j_kg", "Ankle Pos Work\nStance (J/kg)"),
        ("ankle_angle_stance_t3_pos_j_kg", "Ankle Pos Work\nFinal 1/3 (J/kg)"),
        ("knee_angle_stance_pos_j_kg", "Knee Pos Work\nStance (J/kg)"),
        ("cop_ankle_ap_mean_m", "CoP-Ankle AP\n(mm)"),
    )
    variants = list(dict.fromkeys(r["variant"] for r in scorecard_rows))
    if not variants:
        return None
    lookup = {
        (r["variant"], r["metric"]): r
        for r in scorecard_rows
        if r["split"] == split
        and r["side"] == side
        and float(r["threshold_n"]) == float(threshold_n)
        and r["checkpoint"] == checkpoint
    }
    if not lookup:
        return None

    fig, axes = plt.subplots(1, len(plot_metrics), figsize=(14, 4.5), constrained_layout=True)
    x = np.arange(3)
    xlabels = ("Δ F06", "Δ F11", "D (F11−F06)")
    n_series = 1 + len(variants)
    w = 0.72 / max(n_series, 1)

    for ax, (mkey, mtitle) in zip(axes, plot_metrics, strict=True):
        first = next((lookup[(v, mkey)] for v in variants if (v, mkey) in lookup), None)
        if first is None:
            ax.set_axis_off()
            continue
        meas_vals = [first["delta_f06_meas"], first["delta_f11_meas"], first["D_meas"]]
        ax.bar(x - 0.36 + 0.5 * w, meas_vals, width=w, color="#222222", label="Measured")
        for vi, var in enumerate(variants):
            r = lookup.get((var, mkey))
            if r is None:
                continue
            svals = [r["delta_f06_sim"], r["delta_f11_sim"], r["D_sim"]]
            ax.bar(x - 0.36 + (vi + 1.5) * w, svals, width=w, label=var)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x, xlabels)
        ax.set_title(mtitle)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def discover_v44_2_variants(logs_root: Path) -> dict[str, tuple[Path, Path]]:
    """Auto-discover baseline (v44.1-work) and any v44.2-* intervention checkpoint_summary.csv pairs."""
    logs_root = Path(logs_root)
    variants: dict[str, tuple[Path, Path]] = {}
    b6 = logs_root / "subjects" / "F06" / "v44.1-work" / "checkpoint_summary.csv"
    b11 = logs_root / "subjects" / "F11" / "v44.1-work" / "checkpoint_summary.csv"
    if b6.is_file() and b11.is_file():
        variants["baseline_v44_1"] = (b6, b11)
    f06_subj = logs_root / "subjects" / "F06"
    f11_subj = logs_root / "subjects" / "F11"
    if f06_subj.is_dir() and f11_subj.is_dir():
        for d6 in sorted(f06_subj.glob("v44.2-*")):
            if not d6.is_dir():
                continue
            d11 = f11_subj / d6.name
            if not d11.is_dir():
                continue
            c6 = next((p for p in (d6 / "checkpoint_summary.csv", d6 / "work" / "checkpoint_summary.csv") if p.is_file()), None)
            c11 = next((p for p in (d11 / "checkpoint_summary.csv", d11 / "work" / "checkpoint_summary.csv") if p.is_file()), None)
            if c6 is not None and c11 is not None:
                variants[d6.name] = (c6, c11)
    return variants


def run_scorecard(
    *,
    variants: dict[str, tuple[Path, Path]] | None = None,
    logs_root: Path | None = None,
    targets_json: Path | None = None,
    out_dir: Path,
    splits: tuple[str, ...] = ("held-out", "train"),
    sides: tuple[str, ...] = ("right", "left"),
    thresholds_n: tuple[float, ...] = DEFAULT_SWAP_THRESHOLDS_N,
) -> dict[str, Any]:
    """Run standardized v44.2 runner-by-shoe interaction scorecard and write CSV/MD/JSON/PNG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vmap = variants or discover_v44_2_variants(logs_root or (ROOT / "logs"))
    if not vmap:
        raise FileNotFoundError("No variant F06/F11 checkpoint_summary.csv pairs found for scorecard")
    targets = json.loads(Path(targets_json).read_text(encoding="utf-8")) if targets_json else None

    rows, cons = compute_interaction_scorecard(
        vmap,
        splits=splits,
        sides=sides,
        thresholds_n=thresholds_n,
        targets_override=targets,
    )
    _write_csv(out_dir / "interaction_scorecard.csv", rows)
    _write_csv(out_dir / "checkpoint_consistency.csv", cons)
    md = render_scorecard_markdown(rows, cons, split="held-out", side="right", threshold_n=thresholds_n[0])
    (out_dir / "interaction_scorecard.md").write_text(md, encoding="utf-8")
    plot_path = plot_interaction_scorecard(
        rows, out_dir / "interaction_scorecard.png", split="held-out", side="right", threshold_n=thresholds_n[0]
    )
    report = {
        "variants": {k: [str(p6), str(p11)] for k, (p6, p11) in vmap.items()},
        "targets_override": str(targets_json) if targets_json else None,
        "human_metabolic_reference": HUMAN_METABOLIC_REFERENCE,
        "n_rows": len(rows),
        "scorecard_rows": rows,
        "checkpoint_consistency": cons,
        "plot": str(plot_path) if plot_path else None,
    }
    (out_dir / "interaction_scorecard.json").write_text(json.dumps(_json_clean(report), indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_variant_spec(spec: str) -> tuple[str, Path, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected --variant NAME=F06_CSV,F11_CSV, got {spec!r}")
    name, paths = spec.split("=", 1)
    parts = paths.split(",")
    if len(parts) != 2:
        raise ValueError(f"Expected exactly two comma-separated CSV paths in {spec!r}")
    return name.strip(), Path(parts[0].strip()), Path(parts[1].strip())


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p_swap = sub.add_parser("swap", help="Reconcile physical shoe swap (Dev3_shoe - FR3_shoe) on identical references")
    p_swap.add_argument("--logs-root", type=Path, default=ROOT / "logs")
    p_swap.add_argument("--subjects", nargs="+", default=["F06", "F11"])
    p_swap.add_argument("--checkpoints", nargs="+", default=list(DEFAULT_CHECKPOINTS))
    p_swap.add_argument("--run-subdir", default="v43-corridor-8k")
    p_swap.add_argument("--normal-npz", type=Path, default=None, help="Explicit normal rollout NPZ (optional)")
    p_swap.add_argument("--swap-npz", type=Path, default=None, help="Explicit swapped rollout NPZ (optional)")
    p_swap.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_SWAP_THRESHOLDS_N))
    p_swap.add_argument("--trim-s", type=float, default=0.5)
    p_swap.add_argument("--min-common", type=int, default=10)
    p_swap.add_argument("--out", type=Path, default=ROOT / "logs" / "v44.2c-controller-swap" / "swap")

    p_ank = sub.add_parser("trace-ankle", help="Analyze & plot synchronized ankle-control traces and 4-deg corridor audit")
    p_ank.add_argument("--f06-npz", type=Path, default=None)
    p_ank.add_argument("--f11-npz", type=Path, default=None)
    p_ank.add_argument("--replay", action="store_true", help="Replay --checkpoint with --record-ankle-control first")
    p_ank.add_argument("--runner", choices=("F06", "F11"), default="F06", help="Runner label when using --replay")
    p_ank.add_argument("--checkpoint", type=Path, default=None)
    p_ank.add_argument("--motion-file", type=Path, default=None)
    p_ank.add_argument("--shoe-calibration", type=Path, default=None)
    p_ank.add_argument("--subject-scale", type=Path, default=None)
    p_ank.add_argument("--env-yaml", type=Path, default=None)
    p_ank.add_argument("--task", default="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP")
    p_ank.add_argument("--device", default="cuda:0")
    p_ank.add_argument("--no-graph", action="store_true")
    p_ank.add_argument("--split", choices=("held-out", "train", "all"), default="held-out")
    p_ank.add_argument("--threshold-n", type=float, default=100.0)
    p_ank.add_argument("--trim-s", type=float, default=0.5)
    p_ank.add_argument("--corridor-tol-deg", type=float, default=None)
    p_ank.add_argument("--out", type=Path, default=ROOT / "logs" / "v44.2c-controller-swap" / "trace-ankle")

    p_sc = sub.add_parser("scorecard", help="Compute standardized runner-by-shoe interaction scorecard (Delta, D, D_err)")
    p_sc.add_argument("--logs-root", type=Path, default=ROOT / "logs")
    p_sc.add_argument("--variant", action="append", default=[], help="NAME=F06_SUMMARY_CSV,F11_SUMMARY_CSV (repeatable)")
    p_sc.add_argument("--targets-json", type=Path, default=None, help="Optional validated v44.2A/B measured targets JSON")
    p_sc.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_SWAP_THRESHOLDS_N))
    p_sc.add_argument("--out", type=Path, default=ROOT / "logs" / "v44.2c-controller-swap" / "scorecard")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "swap":
        rep = run_swap_reconciliation(
            logs_root=args.logs_root,
            subjects=tuple(args.subjects),
            checkpoints=tuple(args.checkpoints),
            run_subdir=args.run_subdir,
            normal_npz=args.normal_npz,
            swap_npz=args.swap_npz,
            thresholds_n=tuple(args.thresholds),
            trim_s=args.trim_s,
            min_common=args.min_common,
            out_dir=args.out,
        )
        print(f"[swap] wrote {rep['n_per_clip_rows']} rows to {args.out}")
        return 0

    if args.command == "trace-ankle":
        f06_npz, f11_npz = args.f06_npz, args.f11_npz
        if args.replay:
            if not args.checkpoint or not args.motion_file:
                raise SystemExit("--replay requires --checkpoint and --motion-file")
            replay_npz = args.out / f"replay_{args.runner}_ankle_control.npz"
            replay_with_ankle_control(
                checkpoint=args.checkpoint,
                motion_file=args.motion_file,
                out_npz=replay_npz,
                task=args.task,
                shoe_calibration=args.shoe_calibration,
                subject_scale=args.subject_scale,
                env_yaml=args.env_yaml,
                device=args.device,
                use_graph=not args.no_graph,
            )
            if args.runner == "F06":
                f06_npz = replay_npz
            else:
                f11_npz = replay_npz
        if f06_npz is None and f11_npz is None:
            raise SystemExit("Provide --f06-npz and/or --f11-npz (or --replay)")
        rep = run_trace_ankle(
            f06_npz=f06_npz,
            f11_npz=f11_npz,
            out_dir=args.out,
            split=args.split,
            threshold_n=args.threshold_n,
            trim_s=args.trim_s,
            corridor_tol_deg=args.corridor_tol_deg,
        )
        print(f"[trace-ankle] analyzed {list(rep['runners'])} -> {args.out}")
        return 0

    if args.command == "scorecard":
        vmap = None
        if args.variant:
            vmap = {}
            for spec in args.variant:
                name, p6, p11 = _parse_variant_spec(spec)
                vmap[name] = (p6, p11)
        rep = run_scorecard(
            variants=vmap,
            logs_root=args.logs_root,
            targets_json=args.targets_json,
            out_dir=args.out,
            thresholds_n=tuple(args.thresholds),
        )
        print(f"[scorecard] wrote {rep['n_rows']} rows for {list(rep['variants'])} -> {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

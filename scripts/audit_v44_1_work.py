"""v44.1 Joint-Work & Muscle-Operating-Condition Audit Pipeline.

Validates human Visual3D joint angles, moments, powers, GRFs, and calibrated CoP against
MuJoCo-Warp simulator rollouts (reusing existing rollouts and optionally replaying frozen
actors with ``record_biomechanics=True`` for missing channels).

All joint work (positive, signed negative, net) is integrated in real time BEFORE averaging
or 101-point phase normalization. Held-out and training splits are kept strictly separate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_V3D_ROOT = (
    Path.home()
    / "OneDrive - University of Massachusetts/HRSL x UMILL-PUMA Fatigue - Fatigue/V3D/JointAnalysis/Master_20261116_123806/Exports"
)
SIDES = ("right", "left")
SIDE_PREFIX = ("R", "L")
HUMAN_JOINTS = ("hip_flexion", "knee_angle", "ankle_angle")
SIM_JOINTS = ("hip_flexion", "knee_angle", "ankle_angle", "mtp_angle")
# Generalized coordinate sign convention: hip (+flex), knee (+flex = -V3D KneeMomentNorm_X), ankle (+dorsi).
V3D_MOMENT_SIGN = {"hip_flexion": 1.0, "knee_angle": -1.0, "ankle_angle": 1.0}
V3D_JOINT_BASES = {"hip_flexion": "Hip", "knee_angle": "Knee", "ankle_angle": "Ankle"}

# Pilot filter defaults matching logs/recruitment-v43/inputs.py (at 200 Hz).
PILOT_MIN_DUR_S = 106.0 / 200.0  # 0.530 s (strictly > 105 frames at 200 Hz)
PILOT_MAX_DUR_S = 184.0 / 200.0  # 0.920 s (strictly < 185 frames at 200 Hz)
PILOT_MAX_FORCE_RMS_N = 50.0
PILOT_MAX_ABS_MOMENT_NM_KG = 5.0
PILOT_MIN_POWER_CORR = 0.85
PILOT_MIN_ALIGN_CORR = 0.99
PILOT_MIN_STRIDES_PER_SIDE_TRIAL = 3
COP_MIN_FZ_N = 50.0
PHASE_POINTS = 101

AUDIT_MUSCLE_GROUPS: dict[str, tuple[str, ...]] = {
    "soleus": ("soleus",),
    "gasmed": ("gasmed",),
    "gaslat": ("gaslat",),
    "other_plantarflexors": ("tibpost", "fdl", "fhl", "perlong", "perbrev"),
    "dorsiflexors": ("tibant", "edl", "ehl"),
    "quadriceps": ("vaslat", "vasmed", "vasint", "recfem"),
    "hamstrings": ("bflh", "bfsh", "semimem", "semiten"),
}
AUDIT_GROUP_ORDER = tuple(AUDIT_MUSCLE_GROUPS.keys())


def _strip_side_suffix(name: str) -> tuple[str, str | None]:
    leaf = name.rsplit("/", 1)[-1]
    if len(leaf) > 2 and leaf[-2] == "_" and leaf[-1] in ("r", "l", "R", "L"):
        return leaf[:-2], ("right" if leaf[-1].lower() == "r" else "left")
    return leaf, None


def audit_muscle_group(muscle_name: str) -> str:
    base, _ = _strip_side_suffix(muscle_name)
    for grp, members in AUDIT_MUSCLE_GROUPS.items():
        if base in members:
            return grp
    return "other"


def shoe_from_name(name: str) -> str:
    low = name.lower()
    if "dev3" in low or low.startswith("dev"):
        return "Dev3"
    if "fr3" in low or low.startswith("fr"):
        return "FR3"
    return "other"


def trial_id_from_clip(clip_path_or_name: str) -> str:
    """Canonical trial name (e.g. 'Dev3_1', 'Dev3_2', 'FR3_2') from clip path or rollout clip name."""
    stem = Path(clip_path_or_name.replace("\\", "/")).stem
    return stem


def resolve_v3d_trial_dir(v3d_root: Path, subject: str, trial_name: str) -> Path:
    """Resolve Visual3D export directory matching inputs.py glob (handles F11 Dev/FR spelling)."""
    subj_dir = v3d_root / subject
    if not subj_dir.is_dir():
        raise FileNotFoundError(f"Visual3D subject directory not found: {subj_dir}")
    # Case-insensitive prefix+suffix matching identical in spirit to inputs.py (name[:2]*name[-1]).
    prefix = trial_name[:2].lower()
    suffix = trial_name[-1].lower()
    matches = sorted(
        p for p in subj_dir.iterdir()
        if p.is_dir() and p.name.lower().startswith(prefix) and p.name.lower().endswith(suffix)
    )
    if not matches:
        raise FileNotFoundError(f"No Visual3D trial dir matching {trial_name!r} in {subj_dir}")
    return matches[0]


def read_v3d_export_named(path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Read a Visual3D tab-delimited export file keyed by ``(signal_name, axis)``."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: expected >=6 lines in Visual3D export")
    sig_names = [s.strip() for s in lines[1].split("\t")[1:]]
    axes = [a.strip() for a in lines[4].split("\t")[1:]]
    data = np.genfromtxt(path, skip_header=5, delimiter="\t")
    if data.ndim == 1:
        data = data[None, :]
    data = data[:, 1:]
    out: dict[tuple[str, str], np.ndarray] = {}
    for idx, (sn, ax) in enumerate(zip(sig_names, axes, strict=False)):
        if idx < data.shape[1]:
            out[(sn, ax)] = data[:, idx].astype(np.float64, copy=False)
    return out


def align_v3d_vertical_force(
    fp1_z: np.ndarray,
    clip_fz_rl: np.ndarray,
    start_s: float,
    *,
    fps: float = 200.0,
    search_half_width: int = 11,
) -> tuple[int, float, int]:
    """Align 200 Hz total vertical force (FP1 Z) to summed calibrated clip vertical forces."""
    n_clip = int(clip_fz_rl.shape[0])
    lo = max(0, int(round(start_s * fps)) - search_half_width)
    hi = min(max(lo + 1, len(fp1_z) - 1), lo + 2 * search_half_width + 1)
    clip_sum = np.asarray(clip_fz_rl, dtype=np.float64).sum(axis=1)

    def _mse(offset: int) -> float:
        seg = fp1_z[offset : offset + n_clip]
        m = len(seg)
        if m == 0:
            return float("inf")
        diff = seg - clip_sum[:m]
        return float(np.mean(diff * diff))

    k = min(range(lo, hi), key=_mse)
    n_aligned = min(n_clip, len(fp1_z) - k)
    r_tot = float(np.corrcoef(fp1_z[k : k + n_aligned], clip_sum[:n_aligned])[0, 1])
    return k, r_tot, n_aligned


def detect_rising_crossings(fz: np.ndarray, threshold_n: float = 100.0) -> np.ndarray:
    """Indices of rising crossings where ``fz`` crosses above ``threshold_n``."""
    above = (np.asarray(fz, dtype=np.float64) > threshold_n).astype(np.int8)
    return np.flatnonzero(np.diff(above) == 1) + 1


def find_stance_end(fz_stride: np.ndarray, threshold_n: float = 100.0) -> int:
    """Return index (exclusive) of primary stance termination within a stride starting at heel-strike."""
    below = np.flatnonzero(fz_stride <= threshold_n)
    # Stride starts just above threshold_n; stance ends at first drop to <= threshold_n (after >= 1 sample).
    below = below[below >= 1]
    if len(below) > 0:
        return int(below[0])
    return int(len(fz_stride))


def integrate_power_realtime(power: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Integrate instantaneous power [W/kg or W] in real time -> ``(W_pos, W_neg_signed, W_net)``.

    Uses exact piecewise-linear zero-crossing integration (exact trapezoidal rule on ``max(P, 0)``
    and ``min(P, 0)`` with linear root splitting) so ``W_pos + W_neg == W_net`` holds identically
    to trapezoidal integration of ``P``.
    """
    p = np.asarray(power, dtype=np.float64)
    if p.size < 2:
        return 0.0, 0.0, 0.0
    p0 = p[:-1]
    p1 = p[1:]
    pos = np.zeros_like(p0)
    neg = np.zeros_like(p0)

    both_pos = (p0 >= 0.0) & (p1 >= 0.0)
    both_neg = (p0 <= 0.0) & (p1 <= 0.0)
    cross = ~(both_pos | both_neg)

    pos[both_pos] = 0.5 * (p0[both_pos] + p1[both_pos]) * dt
    neg[both_neg] = 0.5 * (p0[both_neg] + p1[both_neg]) * dt

    if np.any(cross):
        a = p0[cross]
        b = p1[cross]
        # Fraction of interval before zero crossing: t_z = -a / (b - a) in (0, 1).
        frac = -a / (b - a)
        area1 = 0.5 * a * (frac * dt)
        area2 = 0.5 * b * ((1.0 - frac) * dt)
        pos[cross] = np.where(a > 0.0, area1, area2)
        neg[cross] = np.where(a < 0.0, area1, area2)

    w_pos = float(pos.sum())
    w_neg = float(neg.sum())
    return w_pos, w_neg, w_pos + w_neg


def integrate_stride_windows(
    power: np.ndarray,
    dt: float,
    stance_end: int,
) -> dict[str, tuple[float, float, float]]:
    """Integrate ``power`` over whole-stride, stance, and 0-1/3, 1/3-2/3, 2/3-end of stance.

    For exact additivity across stance thirds, splits stance at continuous real-time boundaries
    ``T_st / 3`` and ``2 * T_st / 3`` (using linear interpolation at the boundary points when they
    fall between samples) so ``t1 + t2 + t3 == stance`` to machine precision.
    """
    p = np.asarray(power, dtype=np.float64)
    n = len(p)
    st_end = max(2, min(int(stance_end), n))
    whole = integrate_power_realtime(p, dt)
    stance = integrate_power_realtime(p[:st_end], dt)

    # Exact sub-interval integration on [0, T_st] split into [0, T_st/3], [T_st/3, 2T_st/3], [2T_st/3, T_st].
    t_st = (st_end - 1) * dt
    t_grid = np.arange(st_end, dtype=np.float64) * dt
    p_st = p[:st_end]

    def _slice_piece(t_a: float, t_b: float) -> tuple[float, float, float]:
        if t_b <= t_a + 1e-12:
            return 0.0, 0.0, 0.0
        inner = t_grid[(t_grid > t_a + 1e-12) & (t_grid < t_b - 1e-12)]
        ts = np.concatenate(([t_a], inner, [t_b]))
        ps = np.interp(ts, t_grid, p_st)
        dts = np.diff(ts)
        p0, p1 = ps[:-1], ps[1:]
        pos_tot = 0.0
        neg_tot = 0.0
        for a, b, h in zip(p0, p1, dts):
            if a >= 0.0 and b >= 0.0:
                pos_tot += 0.5 * (a + b) * h
            elif a <= 0.0 and b <= 0.0:
                neg_tot += 0.5 * (a + b) * h
            else:
                f = -a / (b - a)
                a1 = 0.5 * a * (f * h)
                a2 = 0.5 * b * ((1.0 - f) * h)
                if a > 0.0:
                    pos_tot += a1
                    neg_tot += a2
                else:
                    neg_tot += a1
                    pos_tot += a2
        return float(pos_tot), float(neg_tot), float(pos_tot + neg_tot)

    t1 = _slice_piece(0.0, t_st / 3.0)
    t2 = _slice_piece(t_st / 3.0, 2.0 * t_st / 3.0)
    t3 = _slice_piece(2.0 * t_st / 3.0, t_st)
    return {
        "whole": whole,
        "stance": stance,
        "stance_t1": t1,
        "stance_t2": t2,
        "stance_t3": t3,
    }


def sum_step_work_windows(
    w_pos_step: np.ndarray,
    w_neg_step: np.ndarray,
    stance_end: int,
) -> dict[str, tuple[float, float, float]]:
    """Sum exact substep-integrated per-step work arrays over whole-stride, stance, and stance thirds."""
    wp = np.asarray(w_pos_step, dtype=np.float64)
    wn = np.asarray(w_neg_step, dtype=np.float64)
    n = len(wp)
    st_end = max(1, min(int(stance_end), n))

    def _agg(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        sp, sn = float(a.sum()), float(b.sum())
        return sp, sn, sp + sn

    def _frac_slice(t_a: float, t_b: float) -> tuple[float, float, float]:
        # Exact piecewise-constant step-work integral over continuous index range [t_a, t_b].
        sp, sn = 0.0, 0.0
        i0 = int(math.floor(t_a))
        i1 = min(int(math.ceil(t_b)), st_end)
        for idx in range(i0, i1):
            overlap = max(0.0, min(float(idx + 1), t_b) - max(float(idx), t_a))
            if overlap > 0.0:
                sp += overlap * float(wp[idx])
                sn += overlap * float(wn[idx])
        return sp, sn, sp + sn

    whole = _agg(wp, wn)
    stance = _agg(wp[:st_end], wn[:st_end])
    t1 = _frac_slice(0.0, st_end / 3.0)
    t2 = _frac_slice(st_end / 3.0, 2.0 * st_end / 3.0)
    t3 = _frac_slice(2.0 * st_end / 3.0, float(st_end))
    return {"whole": whole, "stance": stance, "stance_t1": t1, "stance_t2": t2, "stance_t3": t3}


def normalize_curve(y: np.ndarray, n_pts: int = PHASE_POINTS) -> np.ndarray:
    """Normalize a 1D curve to ``n_pts`` points (0..100% display grid ONLY; never for work integration)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.size == 0:
        return np.full(n_pts, np.nan, dtype=np.float64)
    if arr.size == 1:
        return np.full(n_pts, float(arr[0]), dtype=np.float64)
    x_src = np.linspace(0.0, 1.0, arr.size)
    x_dst = np.linspace(0.0, 1.0, n_pts)
    valid = np.isfinite(arr)
    if valid.sum() < 2:
        return np.full(n_pts, np.nan, dtype=np.float64)
    out = np.interp(x_dst, x_src[valid], arr[valid])
    # Mask outside valid support so low-force/invalid CoP tails are not extrapolated.
    out[(x_dst < x_src[valid][0] - 1e-9) | (x_dst > x_src[valid][-1] + 1e-9)] = np.nan
    return out


def _compute_human_cop_foot_ap(
    ref: dict[str, np.ndarray],
    side: int,
    sl: slice,
    *,
    fk_model=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute human fore-aft CoP relative to heel and ankle [m] in foot-fixed axis.

    In ``prepare_grf_reference.py``, ``cop_xy_m = cop_world_xy - heel_world_xy`` in canonical
    world axes (+X forward, +Y left). When ``fk_model`` is supplied, transforms ``cop_3d``
    (at ground z=0), ``calcn`` heel origin, and ``ankle_angle`` joint center into the exact same
    foot-fixed ``calcn`` +X axis as ``evaluate.py``. Excludes invalid and low-force (< 50 N) samples.
    """
    n = sl.stop - sl.start
    if "cop_xy_m" not in ref or "cop_valid" not in ref:
        nan = np.full(n, np.nan, dtype=np.float64)
        return nan, nan.copy(), np.zeros(n, dtype=bool)
    cop_xy = np.asarray(ref["cop_xy_m"][sl, side], dtype=np.float64)
    cop_v = np.asarray(ref["cop_valid"][sl, side], dtype=bool)
    fz = np.asarray(ref["grf_z_n"][sl, side], dtype=np.float64)
    ok = cop_v & (fz >= COP_MIN_FZ_N) & np.isfinite(cop_xy).all(axis=-1)
    if fk_model is None or not {"root_pos", "root_quat", "joint_pos", "joint_names"} <= set(ref):
        heel_ap = np.where(ok, cop_xy[:, 0], np.nan)
        return heel_ap, np.full(n, np.nan, dtype=np.float64), ok

    import mujoco
    from muscle_supermimic.assets.robots.model_info import ModelInfo

    info = ModelInfo(fk_model)
    data = mujoco.MjData(fk_model)
    suf = "r" if side == 0 else "l"
    calcn_id = mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{suf}")
    ankle_jid = mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_JOINT, f"ankle_angle_{suf}")
    name_to_col = {jn: i for i, jn in enumerate(info.indep_names)}
    src_names = [str(jn) for jn in ref["joint_names"]]
    jp_raw = np.asarray(ref["joint_pos"][sl], dtype=np.float64)
    jp = np.zeros((n, len(info.indep_names)), dtype=np.float64)
    for si_col, jn in enumerate(src_names):
        if jn in name_to_col:
            jp[:, name_to_col[jn]] = jp_raw[:, si_col]
    full_jp = info.full_joint_pos(jp)[0]
    rp = np.asarray(ref["root_pos"][sl], dtype=np.float64)
    rq = np.asarray(ref["root_quat"][sl], dtype=np.float64)
    q0_root = fk_model.qpos0[3:7].copy()
    q_buf = np.empty(4, dtype=np.float64)
    heel_ap = np.full(n, np.nan, dtype=np.float64)
    ankle_ap = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not ok[i]:
            continue
        data.qpos[:3] = rp[i]
        mujoco.mju_mulQuat(q_buf, rq[i], q0_root)
        data.qpos[3:7] = q_buf
        data.qpos[7:] = full_jp[i]
        mujoco.mj_kinematics(fk_model, data)
        p_heel = data.xpos[calcn_id]
        p_ank = data.xanchor[ankle_jid]
        e_ap = data.xmat[calcn_id].reshape(3, 3)[:, 0]
        e_ap = e_ap / max(float(np.linalg.norm(e_ap)), 1e-8)
        p_cop = np.array([p_heel[0] + cop_xy[i, 0], p_heel[1] + cop_xy[i, 1], 0.0], dtype=np.float64)
        heel_ap[i] = float(np.dot(p_cop - p_heel, e_ap))
        ankle_ap[i] = float(np.dot(p_cop - p_ank, e_ap))
    return heel_ap, ankle_ap, ok


def analyze_human_clip(
    clip_path: Path,
    v3d_trial_dir: Path,
    *,
    split: str,
    threshold_n: float = 100.0,
    min_dur_s: float = PILOT_MIN_DUR_S,
    max_dur_s: float = PILOT_MAX_DUR_S,
    max_force_rms_n: float = PILOT_MAX_FORCE_RMS_N,
    max_abs_moment_nm_kg: float = PILOT_MAX_ABS_MOMENT_NM_KG,
    min_power_corr: float = PILOT_MIN_POWER_CORR,
    fk_model=None,
) -> dict[str, Any]:
    """Validate and segment one human clip against its Visual3D joint & GRF exports."""
    j_cols = read_v3d_export_named(v3d_trial_dir / "joint_xyz.txt")
    g_cols = read_v3d_export_named(v3d_trial_dir / "ground_reaction_force_xyz.txt")
    fp1_z = np.nan_to_num(g_cols[("FP1", "Z")], nan=0.0)
    g_rl = np.column_stack([
        np.nan_to_num(g_cols[("QC_RASSIGNED_FORCE", "Z")], nan=0.0),
        np.nan_to_num(g_cols[("QC_LASSIGNED_FORCE", "Z")], nan=0.0),
    ])

    with np.load(clip_path, allow_pickle=False) as archive:
        ref = {k: archive[k] for k in archive.files}
    fps = float(ref["fps"]) if "fps" in ref else 200.0
    dt = 1.0 / fps
    fz_clip = np.asarray(ref["grf_z_n"], dtype=np.float64)
    start_s = float(clip_path.parent.name.split("s")[0].replace("p", "."))
    k, r_total, n_aligned = align_v3d_vertical_force(fp1_z, fz_clip, start_s, fps=fps)
    fz_clip = fz_clip[:n_aligned]

    # Independent per-foot correlation check against Visual3D assigned vertical force.
    r_feet = []
    for side in (0, 1):
        v_foot = g_rl[k : k + n_aligned, side]
        c_foot = fz_clip[:, side]
        if np.std(v_foot) > 1e-6 and np.std(c_foot) > 1e-6:
            r_feet.append(float(np.corrcoef(v_foot, c_foot)[0, 1]))
        else:
            r_feet.append(float("nan"))

    align_ok = bool(np.isfinite(r_total) and r_total > PILOT_MIN_ALIGN_CORR)
    trial_name = trial_id_from_clip(str(clip_path))
    shoe = shoe_from_name(trial_name)

    min_frames = int(round(min_dur_s * fps))
    max_frames = int(round(max_dur_s * fps))
    stride_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []
    curves_by_side: dict[str, list[dict[str, np.ndarray]]] = {"right": [], "left": []}

    for side_idx, (side_name, sp) in enumerate(zip(SIDES, SIDE_PREFIX, strict=True)):
        on = detect_rising_crossings(fz_clip[:, side_idx], threshold_n=threshold_n)
        for stride_i, (x, y) in enumerate(zip(on, on[1:])):
            n_fr = int(y - x)
            dur_s = n_fr * dt
            rej: list[str] = []
            if not align_ok:
                rej.append(f"align_corr_lt_0.99({r_total:.4f})")
            if n_fr < min_frames or n_fr > max_frames:
                rej.append(f"duration_frames({n_fr}_not_in_{min_frames}..{max_frames})")

            sl = slice(int(x), int(y))
            v_sl = slice(int(k + x), int(k + y))
            f_rms = float(np.sqrt(np.mean((fz_clip[sl, side_idx] - g_rl[v_sl, side_idx]) ** 2)))
            if f_rms > max_force_rms_n:
                rej.append(f"force_rms_gt_{max_force_rms_n:g}N({f_rms:.1f})")

            # Read sagittal angle, moment, power, and 3D scalar power by signal name & axis.
            angs = {}
            moms_signed = {}
            pows_sag = {}
            pows_recon = {}
            pows_3d = {}
            finite_ok = True
            max_abs_m = 0.0
            min_corr = float("inf")
            rms_ratios: dict[str, float] = {}

            for jname in HUMAN_JOINTS:
                jb = V3D_JOINT_BASES[jname]
                ang_deg = j_cols[(f"{sp}{jb}Angle", "X")][v_sl]
                mom_x = j_cols[(f"{sp}{jb}MomentNorm", "X")][v_sl]
                p_x = j_cols[(f"{sp}{jb}PowerNorm", "X")][v_sl]
                p_y = j_cols[(f"{sp}{jb}PowerNorm", "Y")][v_sl]
                p_z = j_cols[(f"{sp}{jb}PowerNorm", "Z")][v_sl]
                if not (np.isfinite(ang_deg).all() and np.isfinite(mom_x).all() and np.isfinite(p_x).all()):
                    finite_ok = False
                max_abs_m = max(max_abs_m, float(np.nanmax(np.abs(mom_x))) if np.isfinite(mom_x).any() else float("inf"))

                sign = V3D_MOMENT_SIGN[jname]
                tau_s = mom_x * sign
                omega = np.gradient(np.deg2rad(ang_deg), dt)
                p_rec = omega * tau_s

                angs[jname] = np.deg2rad(ang_deg)
                moms_signed[jname] = tau_s
                pows_sag[jname] = p_x
                pows_recon[jname] = p_rec
                pows_3d[jname] = p_x + p_y + p_z

                if finite_ok and np.std(p_x) > 1e-8 and np.std(p_rec) > 1e-8:
                    r_p = float(np.corrcoef(p_x, p_rec)[0, 1])
                    rms_exp = float(np.sqrt(np.mean(p_x**2)))
                    rms_rec = float(np.sqrt(np.mean(p_rec**2)))
                    rms_ratios[jname] = rms_rec / max(rms_exp, 1e-9)
                else:
                    r_p = float("nan")
                    rms_ratios[jname] = float("nan")
                min_corr = min(min_corr, r_p)

            if not finite_ok:
                rej.append("nonfinite_joint_signal")
            if max_abs_m > max_abs_moment_nm_kg:
                rej.append(f"moment_gt_{max_abs_moment_nm_kg:g}Nm_kg({max_abs_m:.2f})")
            if not np.isfinite(min_corr) or min_corr < min_power_corr:
                rej.append(f"power_corr_lt_{min_power_corr:g}({min_corr:.3f})")

            accepted = len(rej) == 0
            rejection_rows.append({
                "source": "human",
                "split": split,
                "checkpoint": "human",
                "shoe": shoe,
                "trial": trial_name,
                "file": str(clip_path),
                "v3d_dir": str(v3d_trial_dir),
                "side": side_name,
                "threshold_n": threshold_n,
                "stride_idx": stride_i,
                "start_frame": int(x),
                "end_frame": int(y),
                "n_frames": n_fr,
                "duration_s": round(dur_s, 4),
                "sample_offset_k": int(k),
                "align_corr_total": round(r_total, 5),
                "align_corr_foot": round(r_feet[side_idx], 5) if np.isfinite(r_feet[side_idx]) else float("nan"),
                "force_rms_n": round(f_rms, 3),
                "max_abs_moment_nm_kg": round(max_abs_m, 4) if np.isfinite(max_abs_m) else float("nan"),
                "min_power_corr": round(min_corr, 4) if np.isfinite(min_corr) else float("nan"),
                "accepted": accepted,
                "reason": "accepted" if accepted else ";".join(rej),
            })
            if not accepted:
                continue

            fz_s = fz_clip[sl, side_idx]
            st_end = find_stance_end(fz_s, threshold_n=threshold_n)
            stance_dur_s = st_end * dt
            cop_ap, cop_ank_ap, _ = _compute_human_cop_foot_ap(ref, side_idx, sl, fk_model=fk_model)
            cop_st = cop_ap[:st_end]
            cop_st_valid = cop_st[np.isfinite(cop_st)]
            cop_ank_valid = cop_ank_ap[:st_end][np.isfinite(cop_ank_ap[:st_end])]
            cop_exc = float(cop_st_valid[-1] - cop_st_valid[0]) if len(cop_st_valid) >= 2 else float("nan")
            cop_mean = float(np.mean(cop_st_valid)) if len(cop_st_valid) >= 1 else float("nan")
            cop_ank_mean = float(np.mean(cop_ank_valid)) if len(cop_ank_valid) >= 1 else float("nan")

            row: dict[str, Any] = {
                "source": "human",
                "split": split,
                "checkpoint": "human",
                "shoe": shoe,
                "trial": trial_name,
                "side": side_name,
                "threshold_n": threshold_n,
                "stride_idx": stride_i,
                "duration_s": dur_s,
                "stance_duration_s": stance_dur_s,
                "peak_fz_n": float(np.max(fz_s)),
                "cop_heel_ap_mean_m": cop_mean,
                "cop_heel_ap_excursion_m": cop_exc,
                "cop_ankle_ap_mean_m": cop_ank_mean,
                "ext_ankle_moment_peak_nm_kg": float("nan"),
            }
            curve_entry: dict[str, np.ndarray] = {
                "fz_n": normalize_curve(fz_s),
                "cop_heel_ap_m": normalize_curve(cop_ap[:st_end]),
                "cop_ankle_ap_m": normalize_curve(cop_ank_ap[:st_end]),
            }
            for jname in HUMAN_JOINTS:
                wins = integrate_stride_windows(pows_sag[jname], dt, st_end)
                wins_rec = integrate_stride_windows(pows_recon[jname], dt, st_end)
                wins_3d = integrate_stride_windows(pows_3d[jname], dt, st_end)
                for wname, (wp, wn, wnet) in wins.items():
                    row[f"{jname}_{wname}_pos_j_kg"] = wp
                    row[f"{jname}_{wname}_neg_j_kg"] = wn
                    row[f"{jname}_{wname}_net_j_kg"] = wnet
                row[f"{jname}_recon_whole_pos_j_kg"] = wins_rec["whole"][0]
                row[f"{jname}_recon_whole_neg_j_kg"] = wins_rec["whole"][1]
                row[f"{jname}_scalar3d_whole_pos_j_kg"] = wins_3d["whole"][0]
                row[f"{jname}_scalar3d_whole_neg_j_kg"] = wins_3d["whole"][1]
                row[f"{jname}_power_rms_ratio"] = rms_ratios[jname]
                curve_entry[f"{jname}_angle_deg"] = normalize_curve(np.rad2deg(angs[jname]))
                curve_entry[f"{jname}_moment_nm_kg"] = normalize_curve(moms_signed[jname])
                curve_entry[f"{jname}_power_w_kg"] = normalize_curve(pows_sag[jname])
            stride_rows.append(row)
            curves_by_side[side_name].append(curve_entry)

    return {
        "trial": trial_name,
        "shoe": shoe,
        "split": split,
        "file": str(clip_path),
        "v3d_dir": str(v3d_trial_dir),
        "sample_offset_k": int(k),
        "align_corr_total": r_total,
        "align_corr_right": r_feet[0],
        "align_corr_left": r_feet[1],
        "strides": stride_rows,
        "rejections": rejection_rows,
        "curves": curves_by_side,
    }


def _compute_sim_metabolics_by_audit_group(
    rollout_path: Path,
    subject_scale_dict: dict | None,
) -> dict[str, dict[str, float]]:
    """Use analyze_metabolics.py / umberger2010_uchida2016 to compute per-clip gross & fine-group metabolic power [W/kg]."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        _mujoco_fl,
        detect_stride_window,
        extract_muscle_params,
        muscle_states_from_qpos,
        pennation_cos,
        rajagopal_fp,
        umberger2010_uchida2016,
    )
    from analyze_metabolics import compute_startup_trim_frames

    scale = SubjectScale.from_dict(subject_scale_dict) if subject_scale_dict else None
    with np.load(rollout_path, allow_pickle=True) as arc:
        names = [str(n) for n in arc["names"]]
        qpos_all = arc["qpos"]
        act_all = arc["act"]
        alive_all = arc["alive"]
        fps = float(arc["fps"])
        grf_z_all = arc["sim_grf_z_n"] if "sim_grf_z_n" in arc.files else None
        clip_len_all = arc["clip_len"] if "clip_len" in arc.files else None
        sv = arc["sim_v_fiber"] if "sim_v_fiber" in arc.files else None
        sf = arc["sim_f_tendon"] if "sim_f_tendon" in arc.files else None
        slm = arc["sim_l_m_norm"] if "sim_l_m_norm" in arc.files else None

    has_sim_t = sv is not None and sf is not None and slm is not None
    unscaled_m = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=SubjectScale()).spec_fn().compile()
    scaled_m = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=scale).spec_fn().compile()
    l_scale = np.maximum(scaled_m.actuator_lengthrange[:, 1] - scaled_m.actuator_lengthrange[:, 0], 1e-4) / np.maximum(
        unscaled_m.actuator_lengthrange[:, 1] - unscaled_m.actuator_lengthrange[:, 0], 1e-4
    )
    mass_kg = scale.mass_kg if (scale and scale.mass_kg > 0) else float(scaled_m.body_mass.sum())
    params = extract_muscle_params(scaled_m, body_mass_kg=mass_kg, length_scale=l_scale)

    out: dict[str, dict[str, float]] = {}
    for ci, cname in enumerate(names):
        t_valid = int(alive_all[:, ci].astype(bool).sum())
        exp_len = max(1, int(clip_len_all[ci]) - 1) if clip_len_all is not None else alive_all.shape[0]
        if t_valid < max(5, int(0.95 * min(exp_len, alive_all.shape[0]))):
            continue
        qpos = qpos_all[:t_valid, ci]
        act = act_all[:t_valid, ci]
        states = muscle_states_from_qpos(scaled_m, qpos, act, fps, params, compliant_tendons=not has_sim_t)
        if has_sim_t:
            vf = sv[:t_valid, ci].astype(np.float64)
            ft = sf[:t_valid, ci].astype(np.float64)
            lm = slm[:t_valid, ci].astype(np.float64)
            cos_a = pennation_cos(lm, params.pennation_angle_rad[None, :]) if params.pennation_angle_rad is not None else np.ones_like(lm)
            states["v_fiber"] = vf
            states["v_norm"] = vf / np.maximum(params.l_opt[None, :], 1e-6)
            states["l_norm"] = lm
            states["fl"] = _mujoco_fl(lm, 0.5, 1.6)
            states["f_iso"] = params.f_max[None, :] * states["act"] * states["fl"]
            states["f_act"] = np.maximum(ft / cos_a - params.f_max[None, :] * rajagopal_fp(lm), 0.0)
        umb = umberger2010_uchida2016(states, params, use_uchida_recruitment=True, include_negative_mechanical_work=True)
        trim = compute_startup_trim_frames(t_valid, fps)
        if grf_z_all is not None:
            s_off, e_off, _ = detect_stride_window(grf_z_all[trim:t_valid, ci])
            s0, e0 = trim + s_off, trim + e_off
        else:
            s0, e0 = trim, t_valid
        per_m_w_kg = umb["muscle_w"][s0:e0].mean(axis=0) / mass_kg
        grp_map: dict[str, float] = {
            "gross_power_w_kg": float(umb["gross_w"][s0:e0].mean() / mass_kg),
            "net_power_w_kg": float(umb["net_w"][s0:e0].mean() / mass_kg),
        }
        for grp in AUDIT_GROUP_ORDER:
            idx = [mi for mi, mn in enumerate(params.names) if audit_muscle_group(mn) == grp]
            grp_map[f"metab_{grp}_w_kg"] = float(per_m_w_kg[idx].sum()) if idx else 0.0
        grp_map["metab_plantarflexors_all_w_kg"] = (
            grp_map["metab_soleus_w_kg"]
            + grp_map["metab_gasmed_w_kg"]
            + grp_map["metab_gaslat_w_kg"]
            + grp_map["metab_other_plantarflexors_w_kg"]
        )
        out[trial_id_from_clip(cname)] = grp_map
    return out


def analyze_sim_rollout(
    rollout_path: Path,
    *,
    split: str,
    checkpoint_label: str,
    threshold_n: float = 100.0,
    min_dur_s: float = PILOT_MIN_DUR_S,
    max_dur_s: float = PILOT_MAX_DUR_S,
    body_mass_kg: float | None = None,
    subject_scale_dict: dict | None = None,
    verify_id_model=None,
    compute_metabolics: bool = True,
) -> dict[str, Any]:
    """Analyze a simulator rollout NPZ (requires ``bio_*`` traces for full joint-work/CoP/tendon audit)."""
    with np.load(rollout_path, allow_pickle=True) as arc:
        files = set(arc.files)
        names = [str(n) for n in arc["names"]]
        alive_all = arc["alive"].astype(bool)
        fps = float(arc["fps"])
        dt = 1.0 / fps
        clip_len_all = arc["clip_len"] if "clip_len" in files else None
        has_bio = "bio_tau_net_nm" in files
        if not has_bio:
            return {
                "has_bio": False,
                "rollout": str(rollout_path),
                "checkpoint": checkpoint_label,
                "split": split,
                "names": names,
                "strides": [],
                "rejections": [],
                "curves": {},
                "failed_clips": [],
                "n_failed": 0,
            }
        mass = (
            float(body_mass_kg)
            if body_mass_kg is not None and body_mass_kg > 0
            else float(arc["bio_body_mass_kg"])
        )
        muscle_names = [str(m) for m in arc["bio_muscle_names"]]
        step_valid_all = arc["bio_step_valid"].astype(bool) if "bio_step_valid" in files else alive_all
        q_sag = arc["bio_q_sag_rad"].astype(np.float64)
        qd_sag = arc["bio_qd_sag_rad_s"].astype(np.float64)
        tau_net = arc["bio_tau_net_nm"].astype(np.float64)
        tau_musc = arc["bio_tau_muscle_nm"].astype(np.float64)
        power_net = arc["bio_power_net_w"].astype(np.float64)
        work_pos = arc["bio_work_pos_j"].astype(np.float64)
        work_neg = arc["bio_work_neg_j"].astype(np.float64)
        work_m_pos = arc["bio_work_muscle_pos_j"].astype(np.float64)
        work_m_neg = arc["bio_work_muscle_neg_j"].astype(np.float64)
        grf_xyz = arc["bio_grf_xyz_n"].astype(np.float64)
        cop_valid = arc["bio_cop_valid"].astype(bool)
        cop_heel_ap = arc["bio_cop_foot_heel_ap_m"].astype(np.float64)
        cop_ankle_ap = arc["bio_cop_foot_ankle_ap_m"].astype(np.float64)
        cop_world = arc["bio_cop_world_xy_m"].astype(np.float64)
        pc_world = arc["bio_pc_world_xy_m"].astype(np.float64)
        ext_ank_full = arc["bio_ext_ankle_moment_full_nm"].astype(np.float64)
        ext_ank_pc = arc["bio_ext_ankle_moment_pc_nm"].astype(np.float64)

        fib_f = arc["bio_fiber_force_active_n"].astype(np.float64)
        fib_v = arc["bio_fiber_vel_mps"].astype(np.float64)
        fib_lm = arc["bio_fiber_l_m_norm"].astype(np.float64)
        fib_wp = arc["bio_fiber_work_pos_j"].astype(np.float64)
        fib_wn = arc["bio_fiber_work_neg_j"].astype(np.float64)
        ten_f = arc["bio_tendon_force_n"].astype(np.float64)
        ten_store = arc["bio_tendon_store_j"].astype(np.float64)
        ten_ret = arc["bio_tendon_return_j"].astype(np.float64)
        ten_u = arc["bio_tendon_energy_j"].astype(np.float64)
        mtu_wp = arc["bio_mtu_work_pos_j"].astype(np.float64)
        mtu_wn = arc["bio_mtu_work_neg_j"].astype(np.float64)

        id_diag: dict[str, Any] = {}
        if verify_id_model is not None and "bio_qpos_last" in files:
            import copy
            import mujoco
            from muscle_supermimic.tasks.tracking.scripts.evaluate import verify_inverse_dynamics_balance

            # Sample up to 16 valid frames per clip (applying clip's shoe-combined calcn inertia when present).
            res_list = []
            for ci_chk in range(len(names)):
                t_valid_chk = np.flatnonzero(step_valid_all[:, ci_chk])
                if len(t_valid_chk) == 0:
                    continue
                pick_t = t_valid_chk[np.linspace(0, len(t_valid_chk) - 1, min(16, len(t_valid_chk)), dtype=int)]
                m_chk = copy.copy(verify_id_model)
                if "bio_calcn_body_mass" in files:
                    calcn_ids = [mujoco.mj_name2id(m_chk, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{s}") for s in ("r", "l")]
                    for si_c, bid_c in enumerate(calcn_ids):
                        m_chk.body_mass[bid_c] = float(arc["bio_calcn_body_mass"][ci_chk, si_c])
                        m_chk.body_ipos[bid_c] = arc["bio_calcn_body_ipos"][ci_chk, si_c]
                        m_chk.body_inertia[bid_c] = arc["bio_calcn_body_inertia"][ci_chk, si_c]
                        m_chk.body_iquat[bid_c] = arc["bio_calcn_body_iquat"][ci_chk, si_c]
                    mujoco.mj_setConst(m_chk, mujoco.MjData(m_chk))
                bal = verify_inverse_dynamics_balance(
                    m_chk,
                    arc["bio_qpos_last"][pick_t, ci_chk],
                    arc["bio_qvel_last"][pick_t, ci_chk],
                    arc["bio_qacc_last"][pick_t, ci_chk],
                    arc["bio_xfrc_last"][pick_t, ci_chk],
                    arc["bio_tau_net_last"][pick_t, ci_chk],
                    arc["bio_tau_mtp_ground_last"][pick_t, ci_chk] if "bio_tau_mtp_ground_last" in files else None,
                )
                res_list.append(bal["residual_nm"])
            if res_list:
                all_res = np.concatenate(res_list, axis=0)
                id_diag = {
                    "n_checked_frames": int(all_res.shape[0]),
                    "max_abs_residual_nm_by_joint": {
                        f"{s}_{j}": float(np.max(np.abs(all_res[:, si, ji])))
                        for si, s in enumerate(SIDES)
                        for ji, j in enumerate(SIM_JOINTS)
                    },
                    "rms_residual_nm_by_joint": {
                        f"{s}_{j}": float(np.sqrt(np.mean(all_res[:, si, ji] ** 2)))
                        for si, s in enumerate(SIDES)
                        for ji, j in enumerate(SIM_JOINTS)
                    },
                }

    # Pre-index muscle groups per side (right/left).
    grp_side_idx: dict[tuple[str, str], np.ndarray] = {}
    for side_name in SIDES:
        for grp in AUDIT_GROUP_ORDER:
            idxs = [
                mi for mi, mn in enumerate(muscle_names)
                if audit_muscle_group(mn) == grp and _strip_side_suffix(mn)[1] == side_name
            ]
            grp_side_idx[(side_name, grp)] = np.asarray(idxs, dtype=np.int64)

    metab_by_trial = (
        _compute_sim_metabolics_by_audit_group(rollout_path, subject_scale_dict)
        if compute_metabolics
        else {}
    )

    min_frames = int(round(min_dur_s * fps))
    max_frames = int(round(max_dur_s * fps))
    stride_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []
    curves_by_trial_side: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
    failed_clips: list[str] = []
    cop_pc_diffs_m: list[float] = []
    ext_ank_pc_diffs_nm: list[float] = []

    for ci, cname in enumerate(names):
        trial_name = trial_id_from_clip(cname)
        shoe = shoe_from_name(trial_name)
        valid = alive_all[:, ci]
        t_valid = int(valid.sum())
        exp_len = max(1, int(clip_len_all[ci]) - 1) if clip_len_all is not None else alive_all.shape[0]
        if t_valid < max(5, int(0.95 * min(exp_len, alive_all.shape[0]))):
            failed_clips.append(cname)
            continue

        # Check pressure-center vs full-wrench CoP and external ankle moment over valid loaded steps.
        for side_idx in (0, 1):
            m_ok = step_valid_all[:t_valid, ci] & cop_valid[:t_valid, ci, side_idx] & np.isfinite(pc_world[:t_valid, ci, side_idx]).all(axis=-1)
            if m_ok.any():
                d_cop = np.linalg.norm(cop_world[:t_valid, ci, side_idx][m_ok] - pc_world[:t_valid, ci, side_idx][m_ok], axis=-1)
                cop_pc_diffs_m.extend(d_cop.tolist())
                d_ank = np.abs(ext_ank_full[:t_valid, ci, side_idx][m_ok] - ext_ank_pc[:t_valid, ci, side_idx][m_ok])
                ext_ank_pc_diffs_nm.extend(d_ank.tolist())

        for side_idx, side_name in enumerate(SIDES):
            fz_c = grf_xyz[:t_valid, ci, side_idx, 2]
            on = detect_rising_crossings(fz_c, threshold_n=threshold_n)
            curves_by_trial_side.setdefault((trial_name, side_name), [])
            for stride_i, (x, y) in enumerate(zip(on, on[1:])):
                n_fr = int(y - x)
                dur_s = n_fr * dt
                sl = slice(int(x), int(y))
                rej: list[str] = []
                if n_fr < min_frames or n_fr > max_frames:
                    rej.append(f"duration_frames({n_fr}_not_in_{min_frames}..{max_frames})")
                if not step_valid_all[sl, ci].all():
                    rej.append("invalid_sim_step")
                tau_sl = tau_net[sl, ci, side_idx] / mass
                if not (np.isfinite(tau_sl).all() and np.isfinite(power_net[sl, ci, side_idx]).all()):
                    rej.append("nonfinite_sim_signal")
                accepted = len(rej) == 0
                rejection_rows.append({
                    "source": "sim",
                    "split": split,
                    "checkpoint": checkpoint_label,
                    "shoe": shoe,
                    "trial": trial_name,
                    "file": str(rollout_path),
                    "v3d_dir": "",
                    "side": side_name,
                    "threshold_n": threshold_n,
                    "stride_idx": stride_i,
                    "start_frame": int(x),
                    "end_frame": int(y),
                    "n_frames": n_fr,
                    "duration_s": round(dur_s, 4),
                    "sample_offset_k": 0,
                    "align_corr_total": 1.0,
                    "align_corr_foot": 1.0,
                    "force_rms_n": 0.0,
                    "max_abs_moment_nm_kg": round(float(np.nanmax(np.abs(tau_sl[:, :3]))), 4) if np.isfinite(tau_sl).any() else float("nan"),
                    "min_power_corr": 1.0,
                    "accepted": accepted,
                    "reason": "accepted" if accepted else ";".join(rej),
                })
                if not accepted:
                    continue

                fz_s = fz_c[sl]
                st_end = find_stance_end(fz_s, threshold_n=threshold_n)
                stance_dur_s = st_end * dt

                cop_h = cop_heel_ap[sl, ci, side_idx][:st_end]
                cop_a = cop_ankle_ap[sl, ci, side_idx][:st_end]
                cop_h_ok = cop_h[np.isfinite(cop_h)]
                cop_a_ok = cop_a[np.isfinite(cop_a)]
                ext_ank_s = ext_ank_full[sl, ci, side_idx] / mass

                row: dict[str, Any] = {
                    "source": "sim",
                    "split": split,
                    "checkpoint": checkpoint_label,
                    "shoe": shoe,
                    "trial": trial_name,
                    "side": side_name,
                    "threshold_n": threshold_n,
                    "stride_idx": stride_i,
                    "duration_s": dur_s,
                    "stance_duration_s": stance_dur_s,
                    "peak_fz_n": float(np.max(fz_s)),
                    "cop_heel_ap_mean_m": float(np.mean(cop_h_ok)) if len(cop_h_ok) else float("nan"),
                    "cop_heel_ap_excursion_m": float(cop_h_ok[-1] - cop_h_ok[0]) if len(cop_h_ok) >= 2 else float("nan"),
                    "cop_ankle_ap_mean_m": float(np.mean(cop_a_ok)) if len(cop_a_ok) else float("nan"),
                    "ext_ankle_moment_peak_nm_kg": float(np.max(np.abs(ext_ank_s[:st_end]))),
                }
                curve_entry: dict[str, np.ndarray] = {
                    "fz_n": normalize_curve(fz_s),
                    "cop_heel_ap_m": normalize_curve(cop_h),
                    "cop_ankle_ap_m": normalize_curve(cop_a),
                    "ext_ankle_moment_nm_kg": normalize_curve(ext_ank_s),
                }

                for ji, jname in enumerate(SIM_JOINTS):
                    # Exact substep-integrated work [J/kg] (NEVER averaged before integrating!).
                    wp_step = work_pos[sl, ci, side_idx, ji] / mass
                    wn_step = work_neg[sl, ci, side_idx, ji] / mass
                    wins = sum_step_work_windows(wp_step, wn_step, st_end)
                    wins_m = sum_step_work_windows(
                        work_m_pos[sl, ci, side_idx, ji] / mass,
                        work_m_neg[sl, ci, side_idx, ji] / mass,
                        st_end,
                    )
                    tag = f"{jname}_sim_only" if jname == "mtp_angle" else jname
                    for wname, (wp, wn, wnet) in wins.items():
                        row[f"{tag}_{wname}_pos_j_kg"] = wp
                        row[f"{tag}_{wname}_neg_j_kg"] = wn
                        row[f"{tag}_{wname}_net_j_kg"] = wnet
                    row[f"{tag}_muscle_whole_pos_j_kg"] = wins_m["whole"][0]
                    row[f"{tag}_muscle_whole_neg_j_kg"] = wins_m["whole"][1]
                    row[f"{tag}_muscle_stance_pos_j_kg"] = wins_m["stance"][0]
                    row[f"{tag}_muscle_stance_neg_j_kg"] = wins_m["stance"][1]
                    curve_entry[f"{jname}_angle_deg"] = normalize_curve(np.rad2deg(q_sag[sl, ci, side_idx, ji]))
                    curve_entry[f"{jname}_moment_nm_kg"] = normalize_curve(tau_net[sl, ci, side_idx, ji] / mass)
                    curve_entry[f"{jname}_muscle_moment_nm_kg"] = normalize_curve(tau_musc[sl, ci, side_idx, ji] / mass)
                    curve_entry[f"{jname}_power_w_kg"] = normalize_curve(power_net[sl, ci, side_idx, ji] / mass)

                # Synchronous substep muscle-group fiber & tendon operating conditions.
                for grp in AUDIT_GROUP_ORDER:
                    m_idx = grp_side_idx[(side_name, grp)]
                    if len(m_idx) == 0:
                        continue
                    fwp = float(fib_wp[sl, ci][:, m_idx].sum()) / mass
                    fwn = float(fib_wn[sl, ci][:, m_idx].sum()) / mass
                    ts = float(ten_store[sl, ci][:, m_idx].sum()) / mass
                    tr = float(ten_ret[sl, ci][:, m_idx].sum()) / mass
                    # Analytical elastic energy change over the stride: U(y-1) - U(x-1) (or U(y-1) - U(x)).
                    u_start = float(ten_u[max(int(x) - 1, 0), ci, m_idx].sum()) / mass
                    u_end = float(ten_u[int(y) - 1, ci, m_idx].sum()) / mass
                    du = u_end - u_start
                    mwp = float(mtu_wp[sl, ci][:, m_idx].sum()) / mass
                    mwn = float(mtu_wn[sl, ci][:, m_idx].sum()) / mass
                    ff_sl = fib_f[sl, ci][:, m_idx]
                    fv_sl = fib_v[sl, ci][:, m_idx]
                    tf_sl = ten_f[sl, ci][:, m_idx]
                    # Force-weighted shortening velocity under load.
                    w_tot = float(ff_sl.sum())
                    v_loaded = float((ff_sl * fv_sl).sum() / w_tot) if w_tot > 1e-6 else 0.0
                    row[f"grp_{grp}_fiber_pos_j_kg"] = fwp
                    row[f"grp_{grp}_fiber_neg_j_kg"] = fwn
                    row[f"grp_{grp}_fiber_net_j_kg"] = fwp + fwn
                    row[f"grp_{grp}_fiber_force_mean_n_kg"] = float(ff_sl.sum(axis=-1).mean()) / mass
                    row[f"grp_{grp}_fiber_vel_loaded_mps"] = v_loaded
                    row[f"grp_{grp}_fiber_lm_mean"] = float(fib_lm[sl, ci][:, m_idx].mean())
                    row[f"grp_{grp}_tendon_force_mean_n_kg"] = float(tf_sl.sum(axis=-1).mean()) / mass
                    row[f"grp_{grp}_tendon_store_j_kg"] = ts
                    row[f"grp_{grp}_tendon_return_j_kg"] = tr
                    row[f"grp_{grp}_tendon_net_delivered_j_kg"] = tr - ts
                    row[f"grp_{grp}_tendon_delta_u_j_kg"] = du
                    row[f"grp_{grp}_tendon_balance_err_j_kg"] = (ts - tr) - du
                    row[f"grp_{grp}_mtu_pos_j_kg"] = mwp
                    row[f"grp_{grp}_mtu_neg_j_kg"] = mwn

                stride_rows.append(row)
                curves_by_trial_side[(trial_name, side_name)].append(curve_entry)

    cop_pc_diag = {
        "n_samples": len(cop_pc_diffs_m),
        "cop_vs_pc_rms_mm": float(np.sqrt(np.mean(np.square(cop_pc_diffs_m))) * 1000.0) if cop_pc_diffs_m else float("nan"),
        "cop_vs_pc_max_mm": float(np.max(cop_pc_diffs_m) * 1000.0) if cop_pc_diffs_m else float("nan"),
        "ext_ankle_moment_full_vs_pc_rms_nm": (
            float(np.sqrt(np.mean(np.square(ext_ank_pc_diffs_nm)))) if ext_ank_pc_diffs_nm else float("nan")
        ),
        "ext_ankle_moment_full_vs_pc_max_nm": float(np.max(ext_ank_pc_diffs_nm)) if ext_ank_pc_diffs_nm else float("nan"),
    }

    return {
        "has_bio": True,
        "rollout": str(rollout_path),
        "checkpoint": checkpoint_label,
        "split": split,
        "body_mass_kg": mass,
        "names": names,
        "n_failed": len(failed_clips),
        "failed_clips": failed_clips,
        "id_balance_check": id_diag,
        "pressure_center_check": cop_pc_diag,
        "metabolics_by_trial": metab_by_trial,
        "strides": stride_rows,
        "rejections": rejection_rows,
        "curves": curves_by_trial_side,
    }


def _numeric_keys(rows: list[dict[str, Any]]) -> list[str]:
    skip = {"source", "split", "checkpoint", "shoe", "trial", "side", "threshold_n", "stride_idx", "n_strides", "available"}
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k, v in row.items():
            if k in skip or k in seen:
                continue
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                seen.add(k)
                keys.append(k)
    return keys


def aggregate_per_trial(
    stride_rows: list[dict[str, Any]],
    rejection_rows: list[dict[str, Any]],
    *,
    min_strides: int = PILOT_MIN_STRIDES_PER_SIDE_TRIAL,
) -> list[dict[str, Any]]:
    """Average stride metrics within each ``(source, split, checkpoint, shoe, trial, side, threshold_n)``.

    Preserves trials/sides with ``n_strides < min_strides`` and explicitly marks them ``available=False``.
    """
    keys_seen: dict[tuple, list[dict[str, Any]]] = {}
    cand_counts: dict[tuple, int] = {}
    for r in rejection_rows:
        gk = (r["source"], r["split"], r["checkpoint"], r["shoe"], r["trial"], r["side"], r["threshold_n"])
        cand_counts[gk] = cand_counts.get(gk, 0) + 1
        keys_seen.setdefault(gk, [])
    for r in stride_rows:
        gk = (r["source"], r["split"], r["checkpoint"], r["shoe"], r["trial"], r["side"], r["threshold_n"])
        keys_seen.setdefault(gk, []).append(r)

    num_keys = _numeric_keys(stride_rows)
    out: list[dict[str, Any]] = []
    for gk in sorted(keys_seen):
        src, spl, ckpt, shoe, trial, side, thr = gk
        items = keys_seen[gk]
        n_acc = len(items)
        avail = n_acc >= min_strides
        row: dict[str, Any] = {
            "source": src,
            "split": spl,
            "checkpoint": ckpt,
            "shoe": shoe,
            "trial": trial,
            "side": side,
            "threshold_n": thr,
            "n_candidates": cand_counts.get(gk, n_acc),
            "n_strides": n_acc,
            "available": avail,
            "status": "ok" if avail else "unavailable",
        }
        for nk in num_keys:
            vals = [float(it[nk]) for it in items if nk in it and np.isfinite(it[nk])]
            row[nk] = float(np.mean(vals)) if (avail and vals) else float("nan")
        out.append(row)
    return out


def compute_shoe_contrasts_and_errors(
    trial_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute equal-across-trials shoe means, ``Dev3 - FR3``, leave-one-trial-out sensitivity, and sim-vs-human errors."""
    # Group available trial rows by (source, split, checkpoint, side, threshold_n).
    by_bucket: dict[tuple, dict[str, list[dict[str, Any]]]] = {}
    for r in trial_rows:
        bk = (r["source"], r["split"], r["checkpoint"], r["side"], r["threshold_n"])
        by_bucket.setdefault(bk, {"FR3": [], "Dev3": []})
        if r["available"] and r["shoe"] in ("FR3", "Dev3"):
            by_bucket[bk][r["shoe"]].append(r)

    num_keys = [
        k for k in _numeric_keys(trial_rows)
        if k not in {"n_candidates", "n_strides"}
    ]

    summary_rows: list[dict[str, Any]] = []
    loto_rows: list[dict[str, Any]] = []
    delta_lookup: dict[tuple, dict[str, float]] = {}

    for bk in sorted(by_bucket):
        src, spl, ckpt, side, thr = bk
        fr3_t = by_bucket[bk]["FR3"]
        dev3_t = by_bucket[bk]["Dev3"]
        avail = bool(fr3_t and dev3_t)
        row: dict[str, Any] = {
            "source": src,
            "split": spl,
            "checkpoint": ckpt,
            "side": side,
            "threshold_n": thr,
            "available": avail,
            "status": "ok" if avail else "unavailable",
            "n_fr3_trials": len(fr3_t),
            "n_dev3_trials": len(dev3_t),
            "fr3_trials": "|".join(t["trial"] for t in fr3_t),
            "dev3_trials": "|".join(t["trial"] for t in dev3_t),
        }
        deltas: dict[str, float] = {}
        for nk in num_keys:
            if not avail:
                row[f"{nk}__FR3"] = float("nan")
                row[f"{nk}__Dev3"] = float("nan")
                row[f"{nk}__delta"] = float("nan")
                continue
            f_vals = [t[nk] for t in fr3_t if np.isfinite(t.get(nk, float("nan")))]
            d_vals = [t[nk] for t in dev3_t if np.isfinite(t.get(nk, float("nan")))]
            f_m = float(np.mean(f_vals)) if f_vals else float("nan")
            d_m = float(np.mean(d_vals)) if d_vals else float("nan")
            delta = d_m - f_m if (np.isfinite(d_m) and np.isfinite(f_m)) else float("nan")
            row[f"{nk}__FR3"] = f_m
            row[f"{nk}__Dev3"] = d_m
            row[f"{nk}__delta"] = delta
            deltas[nk] = delta
        delta_lookup[bk] = deltas
        summary_rows.append(row)

        # Leave-one-trial-out sensitivity (e.g., dropping Dev3_1 or Dev3_2 vs sole FR3_2).
        if avail:
            for shoe_drop, t_list, other_list in (("Dev3", dev3_t, fr3_t), ("FR3", fr3_t, dev3_t)):
                if len(t_list) < 2:
                    continue
                for drop_i, dropped in enumerate(t_list):
                    kept = [t for j, t in enumerate(t_list) if j != drop_i]
                    lrow: dict[str, Any] = {
                        "source": src,
                        "split": spl,
                        "checkpoint": ckpt,
                        "side": side,
                        "threshold_n": thr,
                        "dropped_trial": dropped["trial"],
                        "kept_trials": "|".join(t["trial"] for t in kept),
                    }
                    for jn in HUMAN_JOINTS:
                        for win in ("whole_pos_j_kg", "whole_neg_j_kg", "stance_pos_j_kg", "stance_neg_j_kg"):
                            k_m = f"{jn}_{win}"
                            f_s = kept if shoe_drop == "FR3" else other_list
                            d_s = kept if shoe_drop == "Dev3" else other_list
                            f_vals_l = [t.get(k_m, np.nan) for t in f_s if np.isfinite(t.get(k_m, np.nan))]
                            d_vals_l = [t.get(k_m, np.nan) for t in d_s if np.isfinite(t.get(k_m, np.nan))]
                            fm = float(np.mean(f_vals_l)) if f_vals_l else float("nan")
                            dm = float(np.mean(d_vals_l)) if d_vals_l else float("nan")
                            lrow[f"{k_m}__delta"] = dm - fm
                            lrow[f"{k_m}__shift_from_primary"] = (dm - fm) - deltas.get(k_m, float("nan"))
                    loto_rows.append(lrow)

    # Compute error = (Dev3 - FR3)_sim - (Dev3 - FR3)_human for every sim checkpoint row.
    for row in summary_rows:
        if row["source"] != "sim":
            continue
        hum_bk = ("human", row["split"], "human", row["side"], row["threshold_n"])
        hum_d = delta_lookup.get(hum_bk, {})
        for nk in num_keys:
            sim_delta = row.get(f"{nk}__delta", float("nan"))
            hum_delta = hum_d.get(nk, float("nan"))
            row[f"{nk}__human_delta"] = hum_delta
            row[f"{nk}__error"] = (
                sim_delta - hum_delta
                if (np.isfinite(sim_delta) and np.isfinite(hum_delta))
                else float("nan")
            )

    # Add multi-checkpoint aggregate (mean & std across checkpoints) for each (split, side, threshold_n).
    sim_groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in summary_rows:
        if row["source"] == "sim" and row["available"]:
            gk = (row["split"], row["side"], row["threshold_n"])
            sim_groups.setdefault(gk, []).append(row)
    for (spl, side, thr), rows_g in sorted(sim_groups.items()):
        if len(rows_g) < 2:
            continue
        for stat_name, fn in (("checkpoint_mean", np.nanmean), ("checkpoint_std", np.nanstd)):
            agg: dict[str, Any] = {
                "source": "sim",
                "split": spl,
                "checkpoint": stat_name,
                "side": side,
                "threshold_n": thr,
                "available": True,
                "status": "ok",
                "n_fr3_trials": rows_g[0]["n_fr3_trials"],
                "n_dev3_trials": rows_g[0]["n_dev3_trials"],
                "fr3_trials": rows_g[0]["fr3_trials"],
                "dev3_trials": rows_g[0]["dev3_trials"],
            }
            for nk in num_keys:
                for suf in ("__FR3", "__Dev3", "__delta", "__human_delta", "__error"):
                    col = f"{nk}{suf}"
                    vals = [r.get(col, float("nan")) for r in rows_g]
                    fin = [v for v in vals if np.isfinite(v)]
                    agg[col] = float(fn(fin)) if fin else float("nan")
            summary_rows.append(agg)

    return summary_rows, loto_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _mean_trial_curves(
    curves_by_trial: dict[str, list[dict[str, np.ndarray]]],
    key: str,
    min_strides: int = PILOT_MIN_STRIDES_PER_SIDE_TRIAL,
) -> np.ndarray | None:
    """Average curves within each qualifying trial, then equally across trials."""
    trial_means = []
    for clist in curves_by_trial.values():
        if len(clist) < min_strides:
            continue
        arrs = [c[key] for c in clist if key in c]
        if arrs:
            with np.errstate(invalid="ignore"):
                trial_means.append(np.nanmean(np.stack(arrs, axis=0), axis=0))
    if not trial_means:
        return None
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.stack(trial_means, axis=0), axis=0)


def _save_audit_plots(
    out_dir: Path,
    subject: str,
    split: str,
    side: str,
    human_curves: dict[str, dict[str, list[dict[str, np.ndarray]]]],  # shoe -> trial -> list
    sim_curves: dict[str, dict[str, list[dict[str, np.ndarray]]]],    # shoe -> trial -> list
    summary_rows: list[dict[str, Any]],
) -> list[str]:
    """Emit FR3, Dev3, and Dev3 - FR3 comparison PNGs for measured and simulated curves & work."""
    saved: list[str] = []
    phase = np.linspace(0.0, 100.0, PHASE_POINTS)

    # 1. Joint sagittal moment & power curves (Hip, Knee, Ankle): FR3, Dev3, and Dev3 - FR3.
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for col, jn in enumerate(HUMAN_JOINTS):
        for row_i, (suffix, ylabel) in enumerate((("moment_nm_kg", "Moment [Nm/kg]"), ("power_w_kg", "Sagittal Power [W/kg]"))):
            ax = axes[row_i, col]
            k = f"{jn}_{suffix}"
            h_fr3 = _mean_trial_curves(human_curves.get("FR3", {}), k)
            h_dev = _mean_trial_curves(human_curves.get("Dev3", {}), k)
            s_fr3 = _mean_trial_curves(sim_curves.get("FR3", {}), k)
            s_dev = _mean_trial_curves(sim_curves.get("Dev3", {}), k)
            if h_fr3 is not None:
                ax.plot(phase, h_fr3, color="#1f77b4", ls="--", lw=1.6, label="Human FR3")
            if h_dev is not None:
                ax.plot(phase, h_dev, color="#d62728", ls="--", lw=1.6, label="Human Dev3")
            if s_fr3 is not None:
                ax.plot(phase, s_fr3, color="#1f77b4", ls="-", lw=1.8, label="Sim FR3")
            if s_dev is not None:
                ax.plot(phase, s_dev, color="#d62728", ls="-", lw=1.8, label="Sim Dev3")
            ax.axhline(0.0, color="black", lw=0.6, alpha=0.4)
            ax.grid(alpha=0.25)
            if row_i == 0:
                ax.set_title(jn.replace("_", " ").title())
            if col == 0:
                ax.set_ylabel(ylabel)
            if row_i == 1:
                ax.set_xlabel("Stride Phase [%]")
            if row_i == 0 and col == 2 and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{subject} ({split}, {side}) — Sagittal Moments & Power: Human vs Sim", fontsize=12)
    fig.tight_layout()
    p1 = out_dir / f"curves_{split}_{side}_moments_power.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1.name))

    # 2. Difference curves (Dev3 - FR3) for moments, power, and stance CoP.
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.0), sharex=True)
    for col, jn in enumerate(HUMAN_JOINTS):
        for row_i, (suffix, ylabel) in enumerate((("moment_nm_kg", "Δ Moment [Nm/kg]"), ("power_w_kg", "Δ Power [W/kg]"))):
            ax = axes[row_i, col]
            k = f"{jn}_{suffix}"
            h_fr3 = _mean_trial_curves(human_curves.get("FR3", {}), k)
            h_dev = _mean_trial_curves(human_curves.get("Dev3", {}), k)
            s_fr3 = _mean_trial_curves(sim_curves.get("FR3", {}), k)
            s_dev = _mean_trial_curves(sim_curves.get("Dev3", {}), k)
            if h_fr3 is not None and h_dev is not None:
                ax.plot(phase, h_dev - h_fr3, color="#2ca02c", ls="--", lw=1.8, label="Human (Dev3-FR3)")
            if s_fr3 is not None and s_dev is not None:
                ax.plot(phase, s_dev - s_fr3, color="#9467bd", ls="-", lw=1.8, label="Sim (Dev3-FR3)")
            ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
            ax.grid(alpha=0.25)
            if row_i == 0:
                ax.set_title(f"{jn.replace('_', ' ').title()} Δ")
            if col == 0:
                ax.set_ylabel(ylabel)
            if row_i == 1:
                ax.set_xlabel("Stride Phase [%]")
            if row_i == 0 and col == 0 and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
    # Column 3: CoP fore-aft progression (top: absolute; bottom: Dev3 - FR3).
    ax_cop, ax_dcop = axes[0, 3], axes[1, 3]
    hc_f = _mean_trial_curves(human_curves.get("FR3", {}), "cop_heel_ap_m")
    hc_d = _mean_trial_curves(human_curves.get("Dev3", {}), "cop_heel_ap_m")
    sc_f = _mean_trial_curves(sim_curves.get("FR3", {}), "cop_heel_ap_m")
    sc_d = _mean_trial_curves(sim_curves.get("Dev3", {}), "cop_heel_ap_m")
    if hc_f is not None:
        ax_cop.plot(phase, hc_f * 1000.0, color="#1f77b4", ls="--", lw=1.5, label="Hum FR3")
    if hc_d is not None:
        ax_cop.plot(phase, hc_d * 1000.0, color="#d62728", ls="--", lw=1.5, label="Hum Dev3")
    if sc_f is not None:
        ax_cop.plot(phase, sc_f * 1000.0, color="#1f77b4", ls="-", lw=1.7, label="Sim FR3")
    if sc_d is not None:
        ax_cop.plot(phase, sc_d * 1000.0, color="#d62728", ls="-", lw=1.7, label="Sim Dev3")
    ax_cop.set_title("CoP AP rel. Heel [mm]")
    if ax_cop.get_legend_handles_labels()[0]:
        ax_cop.legend(fontsize=7)
    ax_cop.grid(alpha=0.25)
    if hc_f is not None and hc_d is not None:
        ax_dcop.plot(phase, (hc_d - hc_f) * 1000.0, color="#2ca02c", ls="--", lw=1.7, label="Hum Δ")
    if sc_f is not None and sc_d is not None:
        ax_dcop.plot(phase, (sc_d - sc_f) * 1000.0, color="#9467bd", ls="-", lw=1.7, label="Sim Δ")
    ax_dcop.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax_dcop.set_title("Δ CoP AP [mm]")
    ax_dcop.set_xlabel("Stance Phase [%]")
    ax_dcop.grid(alpha=0.25)
    fig.suptitle(f"{subject} ({split}, {side}) — Dev3 minus FR3 Contrasts & CoP", fontsize=12)
    fig.tight_layout()
    p2 = out_dir / f"delta_{split}_{side}_curves_cop.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2.name))

    # 3. Work bar chart: whole-stride positive & negative work Δ (Human vs Sim) + Error.
    hum_rows = [r for r in summary_rows if r["source"] == "human" and r["split"] == split and r["side"] == side and r["threshold_n"] == 100.0 and r["available"]]
    sim_rows = [r for r in summary_rows if r["source"] == "sim" and r["split"] == split and r["side"] == side and r["threshold_n"] == 100.0 and r["available"]]
    if hum_rows or sim_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        x = np.arange(len(HUMAN_JOINTS))
        w = 0.25
        for ax, sign_lbl, suf in ((axes[0], "Positive Work Δ (Dev3 - FR3) [J/kg]", "whole_pos_j_kg"),
                                  (axes[1], "Negative Work Δ (Dev3 - FR3) [J/kg]", "whole_neg_j_kg")):
            h_vals = [hum_rows[0].get(f"{jn}_{suf}__delta", np.nan) for jn in HUMAN_JOINTS] if hum_rows else [np.nan] * 3
            s_vals = [float(np.nanmean([r.get(f"{jn}_{suf}__delta", np.nan) for r in sim_rows])) for jn in HUMAN_JOINTS] if sim_rows else [np.nan] * 3
            e_vals = [sv - hv if (np.isfinite(sv) and np.isfinite(hv)) else np.nan for sv, hv in zip(s_vals, h_vals)]
            ax.bar(x - w, h_vals, w, label="Human Δ", color="#2ca02c")
            ax.bar(x, s_vals, w, label="Sim Δ (mean ckpt)", color="#9467bd")
            ax.bar(x + w, e_vals, w, label="Error (Sim - Hum)", color="#ff7f0e")
            ax.axhline(0.0, color="black", lw=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels([j.replace("_", "\n") for j in HUMAN_JOINTS])
            ax.set_title(sign_lbl)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle(f"{subject} ({split}, {side}) — Whole-Stride Sagittal Joint Work Contrasts", fontsize=12)
        fig.tight_layout()
        p3 = out_dir / f"work_{split}_{side}_bars.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(str(p3.name))

    return saved


def _replay_checkpoint_with_biomechanics(
    *,
    subject_dir: Path,
    checkpoint: Path,
    clip_list: Path,
    out_npz: Path,
    cal_tag: str = "v42",
    disable_clip_phase: bool = True,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Replay a frozen v43/v44 actor with ``record_biomechanics=True`` to capture missing channels."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build, evaluate
    from train_multi_shoe import TASK, combined_mount, resolve_subject_paths

    sdir = subject_dir.resolve()
    subject_scale = json.loads((sdir / "subject_scale.json").read_text(encoding="utf-8"))
    _, _, fr3_cal_path, dev3_cal_path = resolve_subject_paths(sdir, cal_tag=cal_tag)
    fr3_cal = json.loads(fr3_cal_path.read_text(encoding="utf-8"))
    dev3_cal = json.loads(dev3_cal_path.read_text(encoding="utf-8"))
    mount = combined_mount(fr3_cal, dev3_cal)
    env_yaml = checkpoint.resolve().parent / "params" / "env.yaml"

    env, runner = build(
        TASK,
        str(clip_list.resolve()),
        device,
        shoe_mount=mount,
        subject_scale=subject_scale,
        env_yaml=env_yaml if env_yaml.is_file() else None,
    )
    if disable_clip_phase and hasattr(runner.cmd.heads, "include_phase"):
        runner.cmd.heads.include_phase = False
    runner.load(str(checkpoint), load_cfg={"actor": True})
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    res = evaluate(env, runner, record=str(out_npz), record_biomechanics=True)
    env.close()
    return res


def run_audit(
    *,
    subject: str,
    repo_root: Path,
    v3d_root: Path = DEFAULT_V3D_ROOT,
    out_dir: Path | None = None,
    splits: tuple[str, ...] = ("held-out", "train"),
    thresholds_n: tuple[float, ...] = (100.0, 200.0),
    sim_rollouts_by_split: dict[str, list[tuple[str, Path]]] | None = None,
    replay_missing: bool = False,
    checkpoints: list[Path] | None = None,
    cal_tag: str = "v42",
    verify_id: bool = True,
    compute_metabolics: bool = True,
) -> dict[str, Any]:
    """Run the full v44.1 audit for one subject and write all CSV/JSON/PNG deliverables."""
    subject_dir = repo_root / "data" / "subjects" / subject
    out = out_dir or (repo_root / "logs" / "subjects" / subject / "v44.1-work")
    out.mkdir(parents=True, exist_ok=True)

    scale_path = subject_dir / "subject_scale.json"
    subject_scale_dict = json.loads(scale_path.read_text(encoding="utf-8")) if scale_path.is_file() else None
    body_mass_kg = float(subject_scale_dict["mass_kg"]) if subject_scale_dict and subject_scale_dict.get("mass_kg") else None

    verify_model = None
    if verify_id:
        from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg

        sc = SubjectScale.from_dict(subject_scale_dict) if subject_scale_dict else None
        verify_model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=sc).spec_fn().compile()

    all_strides: list[dict[str, Any]] = []
    all_rejections: list[dict[str, Any]] = []
    human_manifest: dict[str, list[dict[str, Any]]] = {}
    sim_manifest: dict[str, list[dict[str, Any]]] = {}
    human_curves_100: dict[tuple[str, str], dict[str, dict[str, list]]] = {}
    sim_curves_100: dict[tuple[str, str], dict[str, dict[str, list]]] = {}

    # 1. Human Visual3D validation across requested splits and thresholds.
    for split in splits:
        manifest_path = subject_dir / f"multi-{split}-{cal_tag}.txt"
        if not manifest_path.is_file():
            continue
        clip_paths = [Path(ln.strip()) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        human_manifest[split] = []
        for thr in thresholds_n:
            for cp in clip_paths:
                trial_name = trial_id_from_clip(str(cp))
                v3d_dir = resolve_v3d_trial_dir(v3d_root, subject, trial_name)
                res = analyze_human_clip(cp, v3d_dir, split=split, threshold_n=thr, fk_model=verify_model if thr == 100.0 else None)
                all_strides.extend(res["strides"])
                all_rejections.extend(res["rejections"])
                if thr == 100.0:
                    human_manifest[split].append({
                        "trial": res["trial"],
                        "shoe": res["shoe"],
                        "clip_file": res["file"],
                        "v3d_dir": res["v3d_dir"],
                        "sample_offset_k": res["sample_offset_k"],
                        "align_corr_total": res["align_corr_total"],
                        "align_corr_right": res["align_corr_right"],
                        "align_corr_left": res["align_corr_left"],
                        "n_accepted_right": sum(1 for r in res["strides"] if r["side"] == "right"),
                        "n_accepted_left": sum(1 for r in res["strides"] if r["side"] == "left"),
                    })
                    for side_name in SIDES:
                        bucket = human_curves_100.setdefault((split, side_name), {"FR3": {}, "Dev3": {}})
                        if res["shoe"] in bucket:
                            bucket[res["shoe"]][res["trial"]] = res["curves"][side_name]

    # 2. Discover or replay simulator rollouts per split.
    rollouts_map: dict[str, list[tuple[str, Path]]] = dict(sim_rollouts_by_split or {})
    if "held-out" in splits and "held-out" not in rollouts_map:
        ho_dir = repo_root / "logs" / "subjects" / subject / "v44-base" / "eval_ho_last3"
        if ho_dir.is_dir():
            found = []
            for mdir in sorted(ho_dir.glob("model_*")):
                npz = mdir / "holdout-rollout.npz"
                if npz.is_file():
                    found.append((mdir.name, npz))
            if found:
                rollouts_map["held-out"] = found

    # Replay frozen checkpoints with record_biomechanics=True when requested and bio_* is missing.
    if replay_missing:
        ckpt_list = checkpoints
        if not ckpt_list:
            v43_dir = repo_root / "logs" / "subjects" / subject / "v43-corridor-8k"
            ckpt_list = [v43_dir / f"model_{it:06d}.pt" for it in (7000, 7500, 8000) if (v43_dir / f"model_{it:06d}.pt").is_file()]
        for split in splits:
            manifest_path = subject_dir / f"multi-{split}-{cal_tag}.txt"
            if not manifest_path.is_file():
                continue
            existing = dict(rollouts_map.get(split, []))
            updated: list[tuple[str, Path]] = []
            for ckpt in ckpt_list:
                lbl = ckpt.stem
                cand = existing.get(lbl)
                target = out / "replays" / split / lbl / "bio-rollout.npz"
                if cand is None or not cand.is_file():
                    cand = target if target.is_file() else None
                needs_replay = True
                if cand is not None and cand.is_file():
                    with np.load(cand, allow_pickle=True) as arc:
                        needs_replay = "bio_tau_net_nm" not in arc.files
                if needs_replay:
                    if target.is_file():
                        with np.load(target, allow_pickle=True) as arc:
                            if "bio_tau_net_nm" in arc.files:
                                needs_replay = False
                                cand = target
                if needs_replay:
                    _replay_checkpoint_with_biomechanics(
                        subject_dir=subject_dir,
                        checkpoint=ckpt,
                        clip_list=manifest_path,
                        out_npz=target,
                        cal_tag=cal_tag,
                    )
                    updated.append((lbl, target))
                else:
                    assert cand is not None
                    updated.append((lbl, cand))
            if updated:
                rollouts_map[split] = updated

    for split, entries in rollouts_map.items():
        sim_manifest[split] = []
        for ckpt_lbl, rpath in entries:
            for thr in thresholds_n:
                sres = analyze_sim_rollout(
                    rpath,
                    split=split,
                    checkpoint_label=ckpt_lbl,
                    threshold_n=thr,
                    body_mass_kg=body_mass_kg,
                    subject_scale_dict=subject_scale_dict,
                    verify_id_model=verify_model if thr == 100.0 else None,
                    compute_metabolics=(compute_metabolics and thr == 100.0),
                )
                all_strides.extend(sres["strides"])
                all_rejections.extend(sres["rejections"])
                if thr == 100.0:
                    sim_manifest[split].append({
                        "checkpoint": ckpt_lbl,
                        "rollout": str(rpath),
                        "has_bio": sres["has_bio"],
                        "n_failed": sres["n_failed"],
                        "failed_clips": sres["failed_clips"],
                        "id_balance_check": sres.get("id_balance_check", {}),
                        "pressure_center_check": sres.get("pressure_center_check", {}),
                        "metabolics_by_trial": sres.get("metabolics_by_trial", {}),
                    })
                    if sres["has_bio"]:
                        for (tr_name, side_name), clist in sres["curves"].items():
                            sh = shoe_from_name(tr_name)
                            bucket = sim_curves_100.setdefault((split, side_name), {"FR3": {}, "Dev3": {}})
                            if sh in bucket:
                                bucket[sh].setdefault(tr_name, []).extend(clist)

    # 3. Aggregate per-trial, contrasts, LOTO sensitivity, and sim-vs-human errors.
    trial_rows = aggregate_per_trial(all_strides, all_rejections)
    summary_rows, loto_rows = compute_shoe_contrasts_and_errors(trial_rows)

    # 4. Write CSV tables.
    _write_csv(out / "rejection_table.csv", all_rejections)
    _write_csv(out / "per_stride.csv", all_strides)
    _write_csv(out / "per_trial.csv", trial_rows)
    _write_csv(out / "checkpoint_summary.csv", summary_rows)
    _write_csv(out / "trial_sensitivity_loto.csv", loto_rows)

    # 5. Generate PNG plots for each split and side.
    plots: list[str] = []
    for split in splits:
        for side_name in SIDES:
            hc = human_curves_100.get((split, side_name), {"FR3": {}, "Dev3": {}})
            sc = sim_curves_100.get((split, side_name), {"FR3": {}, "Dev3": {}})
            if any(hc["FR3"].values()) or any(hc["Dev3"].values()) or any(sc["FR3"].values()) or any(sc["Dev3"].values()):
                plots.extend(_save_audit_plots(out, subject, split, side_name, hc, sc, summary_rows))

    # 6. Write manifest & structured summary JSON.
    manifest = {
        "subject": subject,
        "cal_tag": cal_tag,
        "splits": list(splits),
        "thresholds_n": list(thresholds_n),
        "pilot_filters": {
            "min_dur_s": PILOT_MIN_DUR_S,
            "max_dur_s": PILOT_MAX_DUR_S,
            "max_force_rms_n": PILOT_MAX_FORCE_RMS_N,
            "max_abs_moment_nm_kg": PILOT_MAX_ABS_MOMENT_NM_KG,
            "min_power_corr": PILOT_MIN_POWER_CORR,
            "min_align_corr": PILOT_MIN_ALIGN_CORR,
            "min_strides_per_side_trial": PILOT_MIN_STRIDES_PER_SIDE_TRIAL,
            "cop_min_fz_n": COP_MIN_FZ_N,
        },
        "v3d_moment_sign": V3D_MOMENT_SIGN,
        "mtp_work_label": "sim_only",
        "human": human_manifest,
        "sim": sim_manifest,
        "plots": plots,
        "outputs": [
            "manifest.json",
            "summary.json",
            "rejection_table.csv",
            "per_stride.csv",
            "per_trial.csv",
            "checkpoint_summary.csv",
            "trial_sensitivity_loto.csv",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    summary_payload = {
        "subject": subject,
        "checkpoint_summary": summary_rows,
        "trial_sensitivity_loto": loto_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary_payload, indent=2, default=str) + "\n", encoding="utf-8")
    return {"manifest": manifest, "summary": summary_payload, "out_dir": str(out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", required=True, help="Subject ID (e.g. F11, F06)")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root containing data/ and logs/")
    ap.add_argument("--v3d-root", type=Path, default=DEFAULT_V3D_ROOT, help="Visual3D Exports root directory")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (default: logs/subjects/<subject>/v44.1-work)")
    ap.add_argument("--splits", nargs="+", default=["held-out", "train"], help="Manifest splits to audit separately")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[100.0, 200.0], help="Vertical GRF rising-crossing thresholds [N]")
    ap.add_argument("--cal-tag", default="v42", help="Manifest/calibration tag (default: v42)")
    ap.add_argument("--replay-missing", action="store_true", help="Replay frozen checkpoints with record_biomechanics=True if bio_* traces are missing")
    ap.add_argument("--checkpoints", type=Path, nargs="*", default=None, help="Explicit checkpoint paths for replay")
    ap.add_argument("--no-verify-id", action="store_true", help="Skip CPU MuJoCo inverse-dynamics balance check")
    ap.add_argument("--no-metabolics", action="store_true", help="Skip Umberger+Uchida metabolic breakdown")
    args = ap.parse_args()

    res = run_audit(
        subject=args.subject,
        repo_root=args.repo_root.resolve(),
        v3d_root=args.v3d_root,
        out_dir=args.out,
        splits=tuple(args.splits),
        thresholds_n=tuple(args.thresholds),
        replay_missing=args.replay_missing,
        checkpoints=args.checkpoints,
        cal_tag=args.cal_tag,
        verify_id=not args.no_verify_id,
        compute_metabolics=not args.no_metabolics,
    )
    print(f"[v44.1] Wrote audit deliverables to {res['out_dir']}", flush=True)


if __name__ == "__main__":
    main()

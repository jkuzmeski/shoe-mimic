"""v44.2B Complete Type 6 Force-Plate Wrench Reconstruction, CoP & Inverse Dynamics Audit.

Audits raw C3D Type 6 12-channel force-plate reconstruction against Visual3D exports and
``scripts/prepare_grf_reference.py``, validates a bottom-up Newton-Euler inverse dynamics
implementation by feeding original Visual3D GRF + CoP first, and then substitutes the
complete reconstructed 3D wrench to evaluate whether paired knee & ankle work contrasts
(Delta = Dev3 - FR3) and runner-by-shoe interaction (D = Delta_F11 - Delta_F06) survive.

All outputs are written to a separate ``--out`` directory (default ``logs/v44.2b-plate-wrench/``).
Original Visual3D exports and ``calibrated_v42`` clips are strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

# Ensure sibling scripts (e.g. prepare_grf_reference) can be imported when run as a script.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from prepare_grf_reference import _calibrate_horizontal_shear

DEFAULT_C3D_ROOT = (
    Path.home()
    / "OneDrive - University of Massachusetts/HRSL x UMILL-PUMA Fatigue - Fatigue/Data"
)
DEFAULT_V3D_MASTER_ROOT = (
    Path.home()
    / "OneDrive - University of Massachusetts/HRSL x UMILL-PUMA Fatigue - Fatigue/V3D/JointAnalysis/Master_20261116_123806/Exports"
)
DEFAULT_REPO_ROOT = Path("D:/Biomotions/shoemimic")
DEFAULT_OUT_DIR = Path("logs/v44.2b-plate-wrench")

# Visual3D Modify_Force_Platform_Parameters overrides from Master_20261116_123806/Scripts/*.v3s.
V3D_OVERRIDE_ORIGIN_M = np.array([354.0, 535.0, -35.0], dtype=np.float64) / 1000.0
V3D_OVERRIDE_CORNERS_M = (
    np.array(
        [
            [-74.0, 633.0, 637.0, -77.0],
            [1015.0, 1017.0, -44.0, -53.0],
            [-27.0, -27.0, -27.0, -27.0],
        ],
        dtype=np.float64,
    )
    / 1000.0
)
# Observed effective shear lever arm in V3D exported COFP (verified to +/-0.05 mm across all 8 trials).
V3D_OBSERVED_SHEAR_Z_M = 0.0900

# Visual3D / Dempster-Hanavan lower-limb segment anthropometrics.
FOOT_MASS_FRAC = 0.0145
SHANK_MASS_FRAC = 0.0465
FOOT_COM_FRAC = 0.500
SHANK_COM_FRAC = 0.433
FOOT_RG_FRAC = 0.475
SHANK_RG_FRAC = 0.302
GRAVITY_LAB = np.array([0.0, 0.0, -9.81], dtype=np.float64)

MIN_STRIDES_PER_SIDE_TRIAL = 3
CANONICAL_TRIALS = ("Dev3_1", "Dev3_2", "FR3_1", "FR3_2")
COP_THRESHOLDS_N = (100, 200, 1000)


@dataclass
class C3DData:
    """Minimal parsed C3D payload needed for force-platform reconstruction."""

    parameters: dict[str, dict[str, Any]]
    analogs: np.ndarray  # shape (n_channels, n_samples), scaled float64
    point_rate: float
    analog_rate: float
    n_point_frames: int


@dataclass
class PlateWrench:
    """Reconstructed 3D force-plate wrench in LAB coordinates at analog rate."""

    force_lab: np.ndarray  # (3, N) ground reaction force acting ON runner (N)
    cop_lab: np.ndarray  # (3, N) center of pressure in LAB frame (m)
    free_moment_z: np.ndarray  # (N,) vertical free moment acting ON runner (N*m)
    moment_fp_raw: np.ndarray  # (3, N) moments in FPCS before shear shift (N*m)
    force_fp: np.ndarray  # (3, N) force in FPCS (N)
    flight_mask: np.ndarray  # (N,) bool unloaded flight samples
    zero_offsets_ch: np.ndarray  # (12,) global flight channel offsets (N)
    local_air_my_nm: np.ndarray  # per-contact local flight pitch moments (N*m)
    plate_center_lab: np.ndarray  # (3,) geometric center of corners in LAB (m)
    rot_fp_to_lab: np.ndarray  # (3, 3) rotation matrix from FPCS to LAB
    z_eff_m: float
    zero_mode: str


def read_c3d(path: Path) -> C3DData:
    """Read Intel little-endian C3D parameters and scaled analog channels without external deps."""
    raw = Path(path).read_bytes()
    if len(raw) < 512 or raw[1] != 0x50:
        raise ValueError(f"{path}: invalid C3D header magic")
    param_block = raw[0]
    p0 = (param_block - 1) * 512
    n_param_blocks = raw[p0 + 2]
    proc_type = raw[p0 + 3]
    if proc_type != 84:
        raise ValueError(f"{path}: unsupported C3D processor type {proc_type} (expected 84/Intel)")

    groups: dict[int, str] = {}
    params: dict[str, dict[str, Any]] = {}
    pos = p0 + 4
    end = min(len(raw), p0 + n_param_blocks * 512)
    while pos + 4 <= end:
        name_len, gid = struct.unpack_from("<bb", raw, pos)
        if name_len == 0 or gid == 0:
            break
        nlen = abs(name_len)
        name = raw[pos + 2 : pos + 2 + nlen].decode("ascii", errors="replace").strip().upper()
        next_off = struct.unpack_from("<h", raw, pos + 2 + nlen)[0]
        cur = pos + 4 + nlen
        if gid < 0:
            groups[-gid] = name
            params.setdefault(name, {})
        else:
            dtype = struct.unpack_from("<b", raw, cur)[0]
            ndims = raw[cur + 1]
            dims = list(raw[cur + 2 : cur + 2 + ndims])
            dpos = cur + 2 + ndims
            count = int(np.prod(dims)) if dims else 1
            if dtype == -1:
                b = raw[dpos : dpos + count]
                if len(dims) == 2:
                    w, h = dims
                    val: Any = [
                        b[i * w : (i + 1) * w].decode("ascii", errors="replace").strip()
                        for i in range(h)
                    ]
                else:
                    val = b.decode("ascii", errors="replace").strip()
            else:
                dt_map = {1: "<i1", 2: "<i2", 4: "<f4"}
                if dtype not in dt_map:
                    raise ValueError(f"{path}: unsupported C3D param dtype {dtype}")
                arr = np.frombuffer(raw, dtype=dt_map[dtype], count=count, offset=dpos).copy()
                if dims:
                    arr = arr.reshape(dims, order="F")
                val = arr
            params.setdefault(groups.get(gid, str(gid)), {})[name] = val
        if next_off == 0:
            break
        pos = pos + 2 + nlen + next_off

    pt = params["POINT"]
    an = params["ANALOG"]
    n_frames = int(pt["LONG_FRAMES"].flat[0]) if "LONG_FRAMES" in pt else int(pt["FRAMES"].flat[0])
    n_pts = int(pt["USED"].flat[0])
    pt_scale = float(pt["SCALE"].flat[0])
    pt_rate = float(pt["RATE"].flat[0])
    an_used = int(an["USED"].flat[0])
    an_rate = float(an["RATE"].flat[0])
    an_per_frame = int(round(an_rate / pt_rate))
    gen_scale = float(an["GEN_SCALE"].flat[0])
    an_scale = np.asarray(an["SCALE"], dtype=np.float64).ravel()[:an_used]
    an_offset = np.asarray(an["OFFSET"], dtype=np.float64).ravel()[:an_used]
    dstart = (int(pt["DATA_START"].flat[0]) - 1) * 512

    item_dt = np.dtype("<f4") if pt_scale < 0 else np.dtype("<i2")
    pts_per_frame_vals = n_pts * 4
    an_per_frame_vals = an_used * an_per_frame
    frame_vals = pts_per_frame_vals + an_per_frame_vals
    buf = np.frombuffer(raw, dtype=item_dt, count=n_frames * frame_vals, offset=dstart).reshape(
        n_frames, frame_vals
    )
    an_raw = buf[:, pts_per_frame_vals:].reshape(n_frames * an_per_frame, an_used).T.astype(np.float64)
    analogs = (an_raw - an_offset[:, None]) * (an_scale[:, None] * gen_scale)
    return C3DData(
        parameters=params,
        analogs=analogs,
        point_rate=pt_rate,
        analog_rate=an_rate,
        n_point_frames=n_frames,
    )


def build_plate_frame(corners_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build FPCS-to-LAB rotation matrix and top-surface center from 4 corners (3, 4) in meters.

    Follows C3D/Visual3D convention: C1=(+x,+y), C2=(-x,+y), C3=(-x,-y), C4=(+x,-y) in FPCS,
    with +Z_fp pointing downward into the force platform.
    """
    corners = np.asarray(corners_m, dtype=np.float64)
    if corners.shape != (3, 4):
        raise ValueError(f"Expected corners shape (3, 4), got {corners.shape}")
    c1, c2, c3, c4 = corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]
    center = corners.mean(axis=1)
    x_raw = 0.5 * (c1 + c4) - 0.5 * (c2 + c3)
    y_raw = 0.5 * (c1 + c2) - 0.5 * (c3 + c4)
    x_ax = x_raw / np.linalg.norm(x_raw)
    z_ax = np.cross(x_ax, y_raw)
    z_ax = z_ax / np.linalg.norm(z_ax)
    y_ax = np.cross(z_ax, x_ax)
    rot = np.column_stack([x_ax, y_ax, z_ax])
    return center, rot


def filter_v3d_butterworth(
    data: np.ndarray,
    *,
    fs: float = 1000.0,
    cutoff_hz: float = 20.0,
    n_bidir: int = 2,
    axis: int = -1,
) -> np.ndarray:
    """Apply Visual3D Lowpass_Filter parity: Winter-adjusted 2nd-order Butterworth, n_bidir passes."""
    arr = np.asarray(data, dtype=np.float64)
    if cutoff_hz <= 0.0 or n_bidir <= 0:
        return arr.copy()
    c_winter = (2.0 ** (1.0 / (2.0 * n_bidir)) - 1.0) ** 0.25
    wn = (cutoff_hz / c_winter) / (0.5 * fs)
    if not 0.0 < wn < 1.0:
        raise ValueError(f"Adjusted Butterworth Wn={wn:.4f} out of (0, 1)")
    b, a = butter(2, wn, btype="low")
    out = arr.copy()
    for _ in range(n_bidir):
        out = filtfilt(b, a, out, axis=axis)
    return out


def detect_flight_mask(
    fz_up: np.ndarray,
    *,
    threshold_n: float = 50.0,
    pad_samples: int = 40,
) -> np.ndarray:
    """Identify unloaded flight samples padded away from any contact > threshold_n."""
    loaded = (np.asarray(fz_up, dtype=np.float64) > threshold_n).astype(np.int32)
    win = np.ones(2 * pad_samples + 1, dtype=np.int32)
    return np.convolve(loaded, win, mode="same") == 0


def reconstruct_type6_wrench(
    analogs: np.ndarray,
    channel_1based: np.ndarray,
    cal_matrix: np.ndarray,
    origin_m: np.ndarray,
    corners_m: np.ndarray,
    *,
    fs: float = 1000.0,
    cutoff_hz: float | None = 20.0,
    n_bidir: int = 2,
    zero_mode: str = "local",
    z_eff_m: float | None = None,
    z_cop_lab_m: float | None = 0.0,
    flight_threshold_n: float = 50.0,
    flight_pad_samples: int = 40,
    contact_threshold_n: float = 100.0,
    min_fz_cop_n: float = 20.0,
) -> PlateWrench:
    """Reconstruct complete 3D force, CoP, and free moment for a C3D Type 6 12-channel plate.

    Parameters
    ----------
    zero_mode:
        ``"none"`` (no baseline subtraction), ``"global"`` (median over all flight samples),
        or ``"local"`` (per-contact adjacent flight windows ``[x-100:x-30, y+30:y+100]``,
        falling back to global flight median when flanking flight samples are scarce).
    z_eff_m:
        Effective vertical shear lever arm (meters, positive when sensors lie below surface).
        Defaults to ``abs(origin_m[2])``.
    z_cop_lab_m:
        Lab Z-plane onto which CoP is projected (default ``0.0`` m matching Visual3D ID;
        pass ``None`` to keep CoP on the plate corner plane).
    """
    if zero_mode not in ("none", "global", "local"):
        raise ValueError(f"Unsupported zero_mode={zero_mode!r}")
    ch_idx = np.asarray(channel_1based, dtype=int).ravel() - 1
    if ch_idx.size != 12:
        raise ValueError(f"Type 6 plate requires 12 channels, got {ch_idx.size}")
    cal = np.asarray(cal_matrix, dtype=np.float64)
    if cal.shape != (12, 12):
        raise ValueError(f"Expected 12x12 CAL_MATRIX, got {cal.shape}")
    ori = np.asarray(origin_m, dtype=np.float64).ravel()
    if ori.size != 3:
        raise ValueError(f"Expected 3-element ORIGIN, got {ori.shape}")
    a_half, b_half = float(ori[0]), float(ori[1])
    z_eff = float(abs(ori[2])) if z_eff_m is None else float(z_eff_m)

    center, rot = build_plate_frame(corners_m)
    cal_an = cal @ np.asarray(analogs, dtype=np.float64)[ch_idx]
    if cutoff_hz is not None and cutoff_hz > 0.0:
        sig = filter_v3d_butterworth(cal_an, fs=fs, cutoff_hz=cutoff_hz, n_bidir=n_bidir, axis=1)
    else:
        sig = cal_an.copy()

    # Preliminary upward vertical force for flight detection (handles arbitrary baseline offsets).
    fz_prelim = -(sig[2] + sig[5] + sig[8] + sig[11])
    fz_floor = float(np.percentile(fz_prelim, 10))
    flight_mask = detect_flight_mask(
        fz_prelim - fz_floor, threshold_n=flight_threshold_n, pad_samples=flight_pad_samples
    )
    if not np.any(flight_mask):
        flight_mask = fz_prelim <= np.percentile(fz_prelim, 15)

    global_zero = np.median(sig[:, flight_mask], axis=1)
    if zero_mode == "none":
        an0 = sig
        applied_global = np.zeros(12, dtype=np.float64)
    else:
        an0 = sig - global_zero[:, None]
        applied_global = global_zero.copy()

    local_air_my: list[float] = []
    if zero_mode == "local":
        fz_g = -(an0[2] + an0[5] + an0[8] + an0[11])
        on_idx = np.flatnonzero(np.diff((fz_g > contact_threshold_n).astype(np.int8)) == 1) + 1
        n_samp = sig.shape[1]
        # Scale window lengths proportionally to sampling rate (default 1000 Hz -> 30..100 ms).
        pad_near = max(5, int(round(0.030 * fs)))
        pad_far = max(15, int(round(0.100 * fs)))
        max_dur = max(40, int(round(0.450 * fs)))
        min_air = max(8, int(round(0.025 * fs)))
        an_local = an0.copy()
        for x in on_idx:
            stop_hi = min(n_samp, x + max_dur)
            below = np.flatnonzero(fz_g[x:stop_hi] <= contact_threshold_n)
            if len(below) == 0:
                continue
            y = x + int(below[0])
            lo1, hi1 = max(0, x - pad_far), max(0, x - pad_near)
            lo2, hi2 = min(n_samp, y + pad_near), min(n_samp, y + pad_far)
            air = np.concatenate((np.arange(lo1, hi1), np.arange(lo2, hi2)))
            air = air[flight_mask[air]]
            if len(air) < min_air:
                continue
            loc_zero = np.mean(sig[:, air], axis=1)
            # Apply local baseline across contact and small shoulder (+/- pad_near // 2).
            s_lo = max(0, x - pad_near // 2)
            s_hi = min(n_samp, y + pad_near // 2)
            an_local[:, s_lo:s_hi] = sig[:, s_lo:s_hi] - loc_zero[:, None]
            lv = loc_zero[2::3]
            local_air_my.append(float(b_half * (lv[2] + lv[3] - lv[0] - lv[1])))
        an0 = an_local

    # Type 6 summation in FPCS (reaction force on runner in FPCS; Fz_fp < 0 during loading).
    fx1, fy1, fz1 = an0[0], an0[1], an0[2]
    fx2, fy2, fz2 = an0[3], an0[4], an0[5]
    fx3, fy3, fz3 = an0[6], an0[7], an0[8]
    fx4, fy4, fz4 = an0[9], an0[10], an0[11]

    fx_fp = fx1 + fx2 + fx3 + fx4
    fy_fp = fy1 + fy2 + fy3 + fy4
    fz_fp = fz1 + fz2 + fz3 + fz4
    force_fp = np.vstack([fx_fp, fy_fp, fz_fp])

    # Moments in FPCS about sensor origin (sensors at 1:(+a,+b), 2:(-a,+b), 3:(-a,-b), 4:(+a,-b)).
    mx_fp = b_half * (fz1 + fz2 - fz3 - fz4)
    my_fp = a_half * (-fz1 + fz2 + fz3 - fz4)
    mz_fp = a_half * (fy1 - fy2 - fy3 + fy4) - b_half * (fx1 + fx2 - fx3 - fx4)
    moment_fp_raw = np.vstack([mx_fp, my_fp, mz_fp])

    force_lab = rot @ force_fp
    fz_up = force_lab[2]
    valid = fz_up > min_fz_cop_n

    # Surface moments in FPCS with vertical shear lever arm z_eff:
    # Mx_surf = Mx_fp - z_eff * Fy_fp, My_surf = My_fp + z_eff * Fx_fp.
    cop_fp = np.zeros((3, sig.shape[1]), dtype=np.float64)
    cop_fp[0, valid] = -(my_fp[valid] + z_eff * fx_fp[valid]) / fz_fp[valid]
    cop_fp[1, valid] = (mx_fp[valid] - z_eff * fy_fp[valid]) / fz_fp[valid]
    cop_lab = center[:, None] + rot @ cop_fp
    if z_cop_lab_m is not None:
        cop_lab[2, :] = float(z_cop_lab_m)
    cop_lab[:, ~valid] = np.nan

    # Free moment about vertical axis at CoP (acting ON runner: -Tz_fp mapped to +Z_lab).
    tz_fp = mz_fp - (cop_fp[0] * fy_fp - cop_fp[1] * fx_fp)
    free_moment_z = np.where(valid, rot[2, 2] * tz_fp, 0.0)

    return PlateWrench(
        force_lab=force_lab,
        cop_lab=cop_lab,
        free_moment_z=free_moment_z,
        moment_fp_raw=moment_fp_raw,
        force_fp=force_fp,
        flight_mask=flight_mask,
        zero_offsets_ch=applied_global,
        local_air_my_nm=np.asarray(local_air_my, dtype=np.float64),
        plate_center_lab=center,
        rot_fp_to_lab=rot,
        z_eff_m=z_eff,
        zero_mode=zero_mode,
    )


def integrate_power_realtime(power: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Exact piecewise-linear zero-crossing trapezoidal integration -> (W_pos, W_neg_signed, W_net)."""
    p = np.asarray(power, dtype=np.float64)
    if p.size < 2:
        return 0.0, 0.0, 0.0
    p0, p1 = p[:-1], p[1:]
    pos = np.zeros_like(p0)
    neg = np.zeros_like(p0)
    both_pos = (p0 >= 0.0) & (p1 >= 0.0)
    both_neg = (p0 <= 0.0) & (p1 <= 0.0)
    cross = ~(both_pos | both_neg)
    pos[both_pos] = 0.5 * (p0[both_pos] + p1[both_pos]) * dt
    neg[both_neg] = 0.5 * (p0[both_neg] + p1[both_neg]) * dt
    if np.any(cross):
        a, b = p0[cross], p1[cross]
        frac = -a / (b - a)
        a1 = 0.5 * a * (frac * dt)
        a2 = 0.5 * b * ((1.0 - frac) * dt)
        pos[cross] = np.where(a > 0.0, a1, a2)
        neg[cross] = np.where(a < 0.0, a1, a2)
    w_pos = float(pos.sum())
    w_neg = float(neg.sum())
    return w_pos, w_neg, w_pos + w_neg


def integrate_stance_thirds(power_stance: np.ndarray, dt: float) -> dict[str, tuple[float, float, float]]:
    """Integrate stance power over full stance and exact continuous thirds [0,T/3], [T/3,2T/3], [2T/3,T]."""
    p = np.asarray(power_stance, dtype=np.float64)
    if p.size < 2:
        z = (0.0, 0.0, 0.0)
        return {"stance": z, "third_1": z, "third_2": z, "third_3": z}
    full = integrate_power_realtime(p, dt)
    t_st = (len(p) - 1) * dt
    t_grid = np.arange(len(p), dtype=np.float64) * dt

    def _piece(ta: float, tb: float) -> tuple[float, float, float]:
        inner = t_grid[(t_grid > ta + 1e-12) & (t_grid < tb - 1e-12)]
        ts = np.concatenate(([ta], inner, [tb]))
        ps = np.interp(ts, t_grid, p)
        dts = np.diff(ts)
        pos_t, neg_t = 0.0, 0.0
        for a, b, h in zip(ps[:-1], ps[1:], dts):
            if a >= 0.0 and b >= 0.0:
                pos_t += 0.5 * (a + b) * h
            elif a <= 0.0 and b <= 0.0:
                neg_t += 0.5 * (a + b) * h
            else:
                f = -a / (b - a)
                a1, a2 = 0.5 * a * f * h, 0.5 * b * (1.0 - f) * h
                if a > 0.0:
                    pos_t += a1
                    neg_t += a2
                else:
                    neg_t += a1
                    pos_t += a2
        return float(pos_t), float(neg_t), float(pos_t + neg_t)

    return {
        "stance": full,
        "third_1": _piece(0.0, t_st / 3.0),
        "third_2": _piece(t_st / 3.0, 2.0 * t_st / 3.0),
        "third_3": _piece(2.0 * t_st / 3.0, t_st),
    }


def compute_bottom_up_id(
    p_cop: np.ndarray,
    f_grf: np.ndarray,
    p_ank: np.ndarray,
    p_kne: np.ndarray,
    p_foot_dist: np.ndarray,
    mass_kg: float,
    *,
    dt: float = 0.005,
    free_moment_z: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Bottom-up Newton-Euler inverse dynamics for ankle and knee in 3D LAB coordinates.

    Returns external, inertial+gravity, and total internal net joint moments (N*m) acting
    FROM proximal ON distal segment (matching Visual3D ``AnkleMomentLab`` / ``KneeMomentLab``).
    """
    n = len(p_ank)
    cop = np.nan_to_num(np.asarray(p_cop, dtype=np.float64), nan=0.0)
    grf = np.nan_to_num(np.asarray(f_grf, dtype=np.float64), nan=0.0)
    ank = np.asarray(p_ank, dtype=np.float64)
    kne = np.asarray(p_kne, dtype=np.float64)
    fdist = np.asarray(p_foot_dist, dtype=np.float64)
    tz = np.zeros(n, dtype=np.float64) if free_moment_z is None else np.nan_to_num(free_moment_z, nan=0.0)

    m_foot = FOOT_MASS_FRAC * float(mass_kg)
    m_shank = SHANK_MASS_FRAC * float(mass_kg)

    p_com_foot = ank + FOOT_COM_FRAC * (fdist - ank)
    p_com_shank = kne + SHANK_COM_FRAC * (ank - kne)

    def _acc(pos: np.ndarray) -> np.ndarray:
        return np.gradient(np.gradient(pos, dt, axis=0), dt, axis=0)

    def _sag_alpha(prox: np.ndarray, dist: np.ndarray) -> np.ndarray:
        vec = dist - prox
        ang = np.arctan2(vec[:, 1], -vec[:, 2])
        fin = np.isfinite(ang)
        if np.any(fin):
            idx = np.arange(len(ang))
            ang_u = np.unwrap(np.interp(idx, idx[fin], ang[fin]))
            out = np.gradient(np.gradient(ang_u, dt), dt)
            out[~fin] = np.nan
            return out
        return np.full(len(ang), np.nan)

    a_foot = _acc(p_com_foot)
    a_shank = _acc(p_com_shank)
    alpha_foot_x = _sag_alpha(ank, fdist)
    alpha_shank_x = _sag_alpha(kne, ank)

    l_foot = float(np.nanmedian(np.linalg.norm(fdist - ank, axis=1)))
    l_shank = float(np.nanmedian(np.linalg.norm(ank - kne, axis=1)))
    i_foot_x = m_foot * (FOOT_RG_FRAC * l_foot) ** 2
    i_shank_x = m_shank * (SHANK_RG_FRAC * l_shank) ** 2

    t_free_vec = np.column_stack([np.zeros(n), np.zeros(n), tz])

    # Foot equilibrium: F_ank + F_grf + m_foot*g = m_foot*a_foot
    f_ank = m_foot * (a_foot - GRAVITY_LAB[None, :]) - grf
    m_ank_ext = -(np.cross(cop - ank, grf) + t_free_vec)
    m_ank_inert = np.cross(p_com_foot - ank, m_foot * (a_foot - GRAVITY_LAB[None, :]))
    m_ank_inert[:, 0] += i_foot_x * alpha_foot_x
    m_ank_total = m_ank_ext + m_ank_inert

    # Shank equilibrium: proximal knee moment balances distal (-M_ank, -F_ank) + shank inertia/gravity.
    m_kne_ext = -(np.cross(cop - kne, grf) + t_free_vec)
    m_kne_total = (
        m_ank_total
        + np.cross(ank - kne, f_ank)
        + np.cross(p_com_shank - kne, m_shank * (a_shank - GRAVITY_LAB[None, :]))
    )
    m_kne_total[:, 0] += i_shank_x * alpha_shank_x
    m_kne_inert = m_kne_total - m_kne_ext

    return {
        "F_ank": f_ank,
        "M_ank_ext": m_ank_ext,
        "M_ank_inert": m_ank_inert,
        "M_ank_total": m_ank_total,
        "M_kne_ext": m_kne_ext,
        "M_kne_inert": m_kne_inert,
        "M_kne_total": m_kne_total,
    }


def compute_cop_metrics(
    cop_y_m: np.ndarray,
    ankle_y_m: np.ndarray,
    fz_n: np.ndarray,
    contacts: list[tuple[int, int]],
    *,
    thresholds_n: tuple[int, ...] = COP_THRESHOLDS_N,
    min_samples: int = 20,
) -> dict[int, dict[str, float]]:
    """Compute vertical-force-weighted contact median and unweighted stance mean CoP-ankle (mm)."""
    out: dict[int, dict[str, float]] = {}
    for thr in thresholds_n:
        w_vals: list[float] = []
        u_vals: list[float] = []
        for x, y in contacts:
            rel_mm = 1000.0 * (cop_y_m[x:y] - ankle_y_m[x:y])
            fz = fz_n[x:y]
            mask = (fz > float(thr)) & np.isfinite(rel_mm) & np.isfinite(fz)
            if int(mask.sum()) < min_samples:
                continue
            fz_m = fz[mask]
            r_m = rel_mm[mask]
            w_vals.append(float(np.sum(r_m * fz_m) / np.sum(fz_m)))
            u_vals.append(float(np.mean(r_m)))
        out[int(thr)] = {
            "n_contacts": len(w_vals),
            "weighted_median_mm": float(np.median(w_vals)) if w_vals else float("nan"),
            "weighted_mean_mm": float(np.mean(w_vals)) if w_vals else float("nan"),
            "unweighted_mean_mm": float(np.mean(u_vals)) if u_vals else float("nan"),
            "unweighted_median_mm": float(np.median(u_vals)) if u_vals else float("nan"),
        }
    return out


def compute_contrasts_and_loto(
    trial_values: dict[str, dict[str, float]],
    *,
    subjects: tuple[str, str] = ("F11", "F06"),
) -> dict[str, Any]:
    """Compute matched Trial 1/2 pairs, all-trial Delta = Dev3 - FR3, D = Delta_F11 - Delta_F06, and LOTO.

    ``trial_values`` maps ``subject -> trial_name ('Dev3_1','Dev3_2','FR3_1','FR3_2') -> float``.
    Missing or NaN trials are handled gracefully without fabricating numbers.
    """
    s1, s2 = subjects

    def _safe_mean(vals: list[float]) -> float:
        fin = [v for v in vals if np.isfinite(v)]
        return float(np.mean(fin)) if fin else float("nan")

    def _delta(tmap: dict[str, float], dev_keys: tuple[str, ...], fr_keys: tuple[str, ...]) -> float:
        dv = _safe_mean([tmap.get(k, float("nan")) for k in dev_keys])
        fv = _safe_mean([tmap.get(k, float("nan")) for k in fr_keys])
        return float(dv - fv) if (np.isfinite(dv) and np.isfinite(fv)) else float("nan")

    def _pair_summary(dev_keys: tuple[str, ...], fr_keys: tuple[str, ...]) -> dict[str, float]:
        d1 = _delta(trial_values.get(s1, {}), dev_keys, fr_keys)
        d2 = _delta(trial_values.get(s2, {}), dev_keys, fr_keys)
        return {
            f"delta_{s1}": d1,
            f"delta_{s2}": d2,
            "D": float(d1 - d2) if (np.isfinite(d1) and np.isfinite(d2)) else float("nan"),
        }

    all_res = _pair_summary(("Dev3_1", "Dev3_2"), ("FR3_1", "FR3_2"))
    pair1 = _pair_summary(("Dev3_1",), ("FR3_1",))
    pair2 = _pair_summary(("Dev3_2",), ("FR3_2",))

    loto_rows: list[dict[str, Any]] = []
    for drop_subj in subjects:
        for drop_trial in CANONICAL_TRIALS:
            dev_k1 = tuple(k for k in ("Dev3_1", "Dev3_2") if not (drop_subj == s1 and k == drop_trial))
            fr_k1 = tuple(k for k in ("FR3_1", "FR3_2") if not (drop_subj == s1 and k == drop_trial))
            dev_k2 = tuple(k for k in ("Dev3_1", "Dev3_2") if not (drop_subj == s2 and k == drop_trial))
            fr_k2 = tuple(k for k in ("FR3_1", "FR3_2") if not (drop_subj == s2 and k == drop_trial))
            d1 = _delta(trial_values.get(s1, {}), dev_k1, fr_k1)
            d2 = _delta(trial_values.get(s2, {}), dev_k2, fr_k2)
            d_int = float(d1 - d2) if (np.isfinite(d1) and np.isfinite(d2)) else float("nan")
            loto_rows.append(
                {
                    "dropped_subject": drop_subj,
                    "dropped_trial": drop_trial,
                    f"delta_{s1}": d1,
                    f"delta_{s2}": d2,
                    "D": d_int,
                }
            )

    d_vals = [r["D"] for r in loto_rows if np.isfinite(r["D"])]
    d1_vals = [r[f"delta_{s1}"] for r in loto_rows if r["dropped_subject"] == s1 and np.isfinite(r[f"delta_{s1}"])]
    return {
        "all_trials": all_res,
        "matched_pair_1": pair1,
        "matched_pair_2": pair2,
        "loto_rows": loto_rows,
        "loto_D_min": float(min(d_vals)) if d_vals else float("nan"),
        "loto_D_max": float(max(d_vals)) if d_vals else float("nan"),
        f"loto_delta_{s1}_min": float(min(d1_vals)) if d1_vals else float("nan"),
        f"loto_delta_{s1}_max": float(max(d1_vals)) if d1_vals else float("nan"),
        "loto_D_sign_consistent": bool(d_vals and (min(d_vals) > 0.0 or max(d_vals) < 0.0)),
    }


def _read_v3d_table(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    names = [s.strip() for s in lines[1].split("\t")[1:]]
    axes = [a.strip() for a in lines[4].split("\t")[1:]]
    arr = np.genfromtxt(path, skip_header=5, delimiter="\t")
    if arr.ndim == 1:
        arr = arr[None, :]
    return names, axes, arr[:, 1:].astype(np.float64)


def _extract_marker_xyz(
    names: list[str],
    axes: list[str],
    data: np.ndarray,
    marker: str,
    *,
    allow_missing: bool = False,
) -> np.ndarray:
    cols = []
    for ax in ("X", "Y", "Z"):
        matches = [i for i, (n, a) in enumerate(zip(names, axes)) if n == marker and a == ax]
        if not matches:
            if allow_missing:
                return np.full((len(data), 3), np.nan, dtype=np.float64)
            raise KeyError(f"Marker {marker}.{ax} not found")
        cols.append(matches[0])
    return data[:, cols]


def _mean_markers_xyz(
    names: list[str], axes: list[str], data: np.ndarray, markers: tuple[str, ...]
) -> np.ndarray:
    stack = np.stack(
        [_extract_marker_xyz(names, axes, data, m, allow_missing=True) for m in markers],
        axis=1,
    )
    with np.errstate(invalid="ignore"):
        valid_count = np.sum(np.isfinite(stack), axis=1)
        out = np.where(valid_count > 0, np.nansum(stack, axis=1) / np.maximum(valid_count, 1), np.nan)
    return out


def _resolve_trial_paths(
    subject: str,
    trial: str,
    *,
    c3d_root: Path,
    v3d_master_root: Path,
    repo_root: Path,
) -> dict[str, Path]:
    prefix = "dev" if trial.startswith("Dev") else "fr"
    num = trial[-1]
    c3d_matches = sorted(
        p
        for p in (c3d_root / subject).glob("*.c3d")
        if p.stem.lower().startswith(prefix) and p.stem.lower().endswith(f"metabolic{num}")
    )
    if not c3d_matches:
        raise FileNotFoundError(f"C3D not found for {subject} {trial} in {c3d_root / subject}")
    master_matches = sorted(
        p
        for p in (v3d_master_root / subject).iterdir()
        if p.is_dir() and p.name.lower().startswith(prefix) and p.name.lower().endswith(num)
    )
    if not master_matches:
        raise FileNotFoundError(
            f"Master V3D export not found for {subject} {trial} in {v3d_master_root / subject}"
        )
    v3d_exp = repo_root / "data/subjects" / subject / "v3d_exports" / trial
    if not v3d_exp.is_dir():
        raise FileNotFoundError(f"Repo v3d_exports dir not found: {v3d_exp}")
    return {"c3d": c3d_matches[0], "master": master_matches[0], "v3d_exp": v3d_exp}


def _load_heldout_windows(repo_root: Path, subject: str) -> dict[str, tuple[float, float]]:
    """Read held-out time windows from ``calibrated_v42`` ``.grf.json`` (read-only)."""
    out: dict[str, tuple[float, float]] = {}
    lst = repo_root / "data/subjects" / subject / "multi-held-out-v42.txt"
    if not lst.is_file():
        return out
    for line in lst.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        clip = repo_root / line
        grf_p = clip.with_suffix(".grf.json")
        if grf_p.is_file():
            meta = json.loads(grf_p.read_text(encoding="utf-8-sig"))
            t0, t1 = meta["source_time_s"]
            out[clip.stem] = (float(t0), float(t1))
    return out


def _detect_contacts_1000hz(fz: np.ndarray, *, threshold_n: float = 100.0) -> list[tuple[int, int]]:
    """Detect clean treadmill contacts at 1000 Hz matching Codex's plate.py duration bounds."""
    on = np.flatnonzero(np.diff((fz > threshold_n).astype(np.int8)) == 1) + 1
    contacts: list[tuple[int, int]] = []
    for x in on:
        if x < 120 or x + 430 >= len(fz):
            continue
        y = int(x + np.argmax(fz[x : x + 350] < threshold_n))
        if 140 < y - x < 300:
            contacts.append((int(x), y))
    return contacts


def _audit_single_trial(
    subject: str,
    trial: str,
    *,
    c3d_root: Path,
    v3d_master_root: Path,
    repo_root: Path,
    out_dir: Path,
    heldout_window: tuple[float, float] | None,
    save_npz: bool = True,
) -> dict[str, Any]:
    paths = _resolve_trial_paths(
        subject, trial, c3d_root=c3d_root, v3d_master_root=v3d_master_root, repo_root=repo_root
    )
    c3d = read_c3d(paths["c3d"])
    fp = c3d.parameters["FORCE_PLATFORM"]
    fp_type = int(fp["TYPE"].flat[0])
    ch_1b = np.asarray(fp["CHANNEL"][:, 0], dtype=int)
    cal_mat = np.asarray(fp["CAL_MATRIX"][:, :, 0], dtype=np.float64)
    c3d_origin_m = np.asarray(fp["ORIGIN"][:, 0], dtype=np.float64) / 1000.0
    c3d_corners_m = np.asarray(fp["CORNERS"][:, :, 0], dtype=np.float64) / 1000.0
    fp_zero = np.asarray(fp.get("ZERO", np.array([0, 0])), dtype=int).ravel().tolist()

    # Load repo v3d_exports (1000 Hz forces/CoP, 200 Hz markers/joint centers).
    rdir = paths["v3d_exp"]
    v3d_manifest = json.loads((rdir / "visual3d_manifest.json").read_text(encoding="utf-8-sig"))
    mass_kg = float(np.loadtxt(rdir / "model_mass.txt", skiprows=5)[1])
    t_pt = np.loadtxt(rdir / "motion_time.txt", skiprows=5)[:, 1]
    t_an = np.loadtxt(rdir / "motion_analog_time.txt", skiprows=5)[:, 1]
    fx_e = np.loadtxt(rdir / "FORCE/motion_FP1_X.txt", skiprows=5)[:, 1]
    fy_e = np.loadtxt(rdir / "FORCE/motion_FP1_Y.txt", skiprows=5)[:, 1]
    fz_e = np.loadtxt(rdir / "FORCE/motion_FP1_Z.txt", skiprows=5)[:, 1]
    cx_e = np.loadtxt(rdir / "COFP/motion_FP1_X.txt", skiprows=5)[:, 1]
    cy_e = np.loadtxt(rdir / "COFP/motion_FP1_Y.txt", skiprows=5)[:, 1]
    jc_data = np.loadtxt(rdir / "motion_joint_centers.txt", skiprows=5)[:, 1:]
    # Columns in motion_joint_centers.txt: LHIP(0:3), LKNEE(3:6), LANKLE(6:9), RHIP(9:12), RKNEE(12:15), RANKLE(15:18).
    tgt_names, tgt_axes, tgt_data = _read_v3d_table(rdir / "motion_processed_targets.txt")

    # Load Master V3D JointAnalysis exports (200 Hz).
    mdir = paths["master"]
    t_master = np.genfromtxt(mdir / "time.txt", skip_header=5, delimiter="\t")[:, 1]
    af_names, af_axes, af_data = _read_v3d_table(mdir / "assigned_force.txt")
    _, _, grf_m = _read_v3d_table(mdir / "ground_reaction_force_xyz.txt")
    _, _, j6_m = _read_v3d_table(mdir / "joint_6d_inputs_lab.txt")
    _, _, jxyz_m = _read_v3d_table(mdir / "joint_xyz.txt")
    _, _, hip_lm = _read_v3d_table(mdir / "pelvis_hip_landmarks_lab.txt")
    n_master = len(t_master)

    # 1. Reconstruct wrenches:
    # (a) Primary complete 3D wrench with local adjacent flight zeroing, V3D corners, observed z_eff=90mm.
    w_local = reconstruct_type6_wrench(
        c3d.analogs,
        ch_1b,
        cal_mat,
        V3D_OVERRIDE_ORIGIN_M,
        V3D_OVERRIDE_CORNERS_M,
        fs=c3d.analog_rate,
        cutoff_hz=20.0,
        n_bidir=2,
        zero_mode="local",
        z_eff_m=V3D_OBSERVED_SHEAR_Z_M,
        z_cop_lab_m=0.0,
    )
    # (b) Complete 3D wrench with global flight zeroing.
    w_global = reconstruct_type6_wrench(
        c3d.analogs,
        ch_1b,
        cal_mat,
        V3D_OVERRIDE_ORIGIN_M,
        V3D_OVERRIDE_CORNERS_M,
        fs=c3d.analog_rate,
        cutoff_hz=20.0,
        n_bidir=2,
        zero_mode="global",
        z_eff_m=V3D_OBSERVED_SHEAR_Z_M,
        z_cop_lab_m=0.0,
    )
    # (c) C3D-header-native sensitivity (C3D corners + C3D origin z0=60mm, local flight zeroing).
    w_c3d_hdr = reconstruct_type6_wrench(
        c3d.analogs,
        ch_1b,
        cal_mat,
        c3d_origin_m,
        c3d_corners_m,
        fs=c3d.analog_rate,
        cutoff_hz=20.0,
        n_bidir=2,
        zero_mode="local",
        z_eff_m=abs(float(c3d_origin_m[2])),
        z_cop_lab_m=0.0,
    )
    # (d) Unfiltered & single-bidir Butterworth filter parity checks (using V3D corners, no zeroing).
    cal_raw = cal_mat @ c3d.analogs[ch_1b - 1]
    fz_raw_unfilt = -cal_raw[2::3].sum(axis=0)
    fz_filt_1bidir = filter_v3d_butterworth(fz_raw_unfilt, fs=c3d.analog_rate, cutoff_hz=20.0, n_bidir=1)
    fz_filt_2bidir = filter_v3d_butterworth(fz_raw_unfilt, fs=c3d.analog_rate, cutoff_hz=20.0, n_bidir=2)
    mask_hi = fz_e > 500.0

    # Exact regression of V3D exported moment against raw filtered Type 6 signals (in FPCS).
    ctr_v, rot_v = build_plate_frame(V3D_OVERRIDE_CORNERS_M)
    ctr_c, rot_c = build_plate_frame(c3d_corners_m)
    filt_an = filter_v3d_butterworth(cal_raw, fs=c3d.analog_rate, cutoff_hz=20.0, n_bidir=2, axis=1)
    f_fp_raw = np.vstack([filt_an[0::3].sum(0), filt_an[1::3].sum(0), filt_an[2::3].sum(0)])
    f_lab_raw_v = rot_v @ f_fp_raw
    f_lab_raw_c = rot_c @ f_fp_raw
    f_exp = np.vstack([fx_e, fy_e, fz_e])
    df_v = f_exp[:, mask_hi] - f_lab_raw_v[:, mask_hi]
    df_c = f_exp[:, mask_hi] - f_lab_raw_c[:, mask_hi]

    f_fp_exp = rot_v.T @ f_exp
    p_cop_fp_exp = rot_v.T @ (np.vstack([cx_e, cy_e, np.full_like(cx_e, -0.027)]) - ctr_v[:, None])
    v_filt = filt_an[2::3]
    mx_raw = V3D_OVERRIDE_ORIGIN_M[1] * (v_filt[0] + v_filt[1] - v_filt[2] - v_filt[3])
    my_raw = V3D_OVERRIDE_ORIGIN_M[0] * (-v_filt[0] + v_filt[1] + v_filt[2] - v_filt[3])
    reg_a = np.column_stack(
        [f_fp_exp[0, mask_hi], f_fp_exp[1, mask_hi], f_fp_exp[2, mask_hi], np.ones(int(mask_hi.sum()))]
    )
    sol_mx, *_ = np.linalg.lstsq(reg_a, p_cop_fp_exp[1, mask_hi] * f_fp_exp[2, mask_hi] - mx_raw[mask_hi], rcond=None)
    sol_my, *_ = np.linalg.lstsq(reg_a, -p_cop_fp_exp[0, mask_hi] * f_fp_exp[2, mask_hi] - my_raw[mask_hi], rcond=None)
    rms_mx = float(np.sqrt(np.mean((p_cop_fp_exp[1, mask_hi] * f_fp_exp[2, mask_hi] - mx_raw[mask_hi] - reg_a @ sol_mx) ** 2)))
    rms_my = float(np.sqrt(np.mean((-p_cop_fp_exp[0, mask_hi] * f_fp_exp[2, mask_hi] - my_raw[mask_hi] - reg_a @ sol_my) ** 2)))

    # True unloaded flight baseline and early-to-late drift.
    flt = w_global.flight_mask
    air_v = v_filt[:, flt].mean(axis=1)
    true_air_my_nm = float(V3D_OVERRIDE_ORIGIN_M[1] * (air_v[2] + air_v[3] - air_v[0] - air_v[1]))
    true_air_mx_nm = float(V3D_OVERRIDE_ORIGIN_M[0] * (air_v[0] + air_v[3] - air_v[1] - air_v[2]))
    true_air_fz_n = float(-air_v.sum())
    flt_early = flt.copy()
    flt_early[15000:] = False
    flt_late = flt.copy()
    flt_late[:45000] = False
    drift_v_n = (v_filt[:, flt_late].mean(axis=1) - v_filt[:, flt_early].mean(axis=1)) if (flt_early.any() and flt_late.any()) else np.zeros(4)

    # Audit prepare_grf_reference._calibrate_horizontal_shear on V3D exported horizontal forces (world frame: +Y forward -> AP=Y, ML=-X).
    horiz_v3d = np.column_stack([fy_e, -fx_e])
    _, shear_diag_v3d = _calibrate_horizontal_shear(t_an, fz_e, horiz_v3d)
    horiz_rec = np.column_stack([w_local.force_lab[1], -w_local.force_lab[0]])
    _, shear_diag_rec = _calibrate_horizontal_shear(t_an, w_local.force_lab[2], horiz_rec)

    # Clock & Master-vs-v3d_exports alignment audit.
    master_fp1_z = grf_m[:, 8]
    exp_fp1_z_pt = fz_e[::5][:n_master]
    valid_m = np.isfinite(master_fp1_z) & (master_fp1_z > 100.0)
    master_vs_exp_rms = float(np.sqrt(np.mean((master_fp1_z[valid_m] - exp_fp1_z_pt[valid_m]) ** 2)))
    master_vs_exp_max = float(np.max(np.abs(master_fp1_z[valid_m] - exp_fp1_z_pt[valid_m])))

    # Foot assignment audit (V3D assigned_force vs reconstructed lower-ankle & 3D foot-to-CoP distance).
    af_r = np.nan_to_num(af_data[:, 0])
    af_l = np.nan_to_num(af_data[:, 1])
    af_tot = np.nan_to_num(af_data[:, 2])
    tot_on_200 = af_tot > 100.0
    v3d_assigned_frac = float(((af_r > 100.0) | (af_l > 100.0))[tot_on_200].mean()) if tot_on_200.any() else 0.0

    # 2. Three-estimator CoP comparison on identical 1000 Hz contacts (matching Codex plate.py).
    contacts_1k = _detect_contacts_1000hz(fz_e, threshold_n=100.0)
    # Build unfiltered vertical-load diagnostic estimator exactly per Codex plate.py.
    v_unfilt = cal_raw[2::3]
    raw_my_proxy = 0.535 * (v_unfilt[2] + v_unfilt[3] - v_unfilt[0] - v_unfilt[1])
    off_plate = detect_flight_mask(fz_e, threshold_n=50.0, pad_samples=40)

    # Interpolate left & right ankle Y/Z from 200 Hz joint centers to 1000 Hz analog clock.
    l_ank_y_1k = np.interp(t_an, t_pt, jc_data[:, 7])
    l_ank_z_1k = np.interp(t_an, t_pt, jc_data[:, 8])
    r_ank_y_1k = np.interp(t_an, t_pt, jc_data[:, 16])
    r_ank_z_1k = np.interp(t_an, t_pt, jc_data[:, 17])

    # Build side-assigned contact list & proxy arrays per contact (matching plate.py exactly).
    cop_contacts_by_side: dict[str, list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]] = {
        "both": [],
        "right": [],
        "left": [],
    }
    assign_agree_v3d = 0
    assign_v3d_labeled = 0
    assign_agree_3d_dist = 0
    # Precompute 3D foot centroids (per prepare_grf_reference.py) for cross-check.
    r_foot_c = _mean_markers_xyz(
        tgt_names, tgt_axes, tgt_data, ("RCAL1", "RCAL2", "RCAL3", "RMT1H", "RMT5H", "RTOE")
    )
    l_foot_c = _mean_markers_xyz(
        tgt_names, tgt_axes, tgt_data, ("LCAL1", "LCAL2", "LCAL3", "LMT1H", "LMT5H", "LTOE")
    )

    for x, y in contacts_1k:
        mid = (x + y) // 2
        side_idx = int(np.argmin([l_ank_z_1k[mid], r_ank_z_1k[mid]]))  # 0=left, 1=right (matching plate.py)
        side_name = "left" if side_idx == 0 else "right"
        ank_y = l_ank_y_1k[x:y] if side_idx == 0 else r_ank_y_1k[x:y]
        air = np.r_[x - 100 : x - 30, y + 30 : y + 100]
        air = air[off_plate[air]]
        if len(air) < 25 or not np.isfinite(ank_y).all():
            continue
        z_proxy = -v_unfilt[:, x:y].sum(axis=0) + float(v_unfilt[:, air].sum(axis=0).mean())
        mr_proxy = raw_my_proxy[x:y] - float(raw_my_proxy[air].mean())
        cy_proxy = 0.470 + mr_proxy / np.where(z_proxy > 20.0, z_proxy, np.nan)
        item = (x, y, ank_y, cy_proxy, z_proxy)
        cop_contacts_by_side["both"].append(item)
        cop_contacts_by_side[side_name].append(item)

        # Cross-check side against V3D assigned_force.txt and 3D foot-to-CoP distance.
        mid_pt = mid // 5
        if mid_pt < n_master:
            if af_r[mid_pt] > 100.0 or af_l[mid_pt] > 100.0:
                assign_v3d_labeled += 1
                v3d_side = "right" if af_r[mid_pt] >= af_l[mid_pt] else "left"
                if v3d_side == side_name:
                    assign_agree_v3d += 1
            cop_mid = w_local.cop_lab[:, mid]
            if np.isfinite(cop_mid).all() and np.isfinite(r_foot_c[mid_pt]).all() and np.isfinite(l_foot_c[mid_pt]).all():
                d_r = float(np.linalg.norm(r_foot_c[mid_pt] - cop_mid))
                d_l = float(np.linalg.norm(l_foot_c[mid_pt] - cop_mid))
                if ("right" if d_r <= d_l else "left") == side_name:
                    assign_agree_3d_dist += 1

    cop_rows: list[dict[str, Any]] = []
    estimators = (
        ("v3d_exported", cy_e, fz_e),
        ("vertical_load_proxy", None, None),
        ("full_3d_global_zero", w_global.cop_lab[1], w_global.force_lab[2]),
        ("full_3d_local_zero", w_local.cop_lab[1], w_local.force_lab[2]),
        ("full_3d_c3d_corners_z60", w_c3d_hdr.cop_lab[1], w_c3d_hdr.force_lab[2]),
    )
    for side_label in ("both", "right", "left"):
        c_list = cop_contacts_by_side[side_label]
        for est_name, est_cy, est_fz in estimators:
            for thr in COP_THRESHOLDS_N:
                w_vals, u_vals = [], []
                for x, y, ank_y, cy_p, z_p in c_list:
                    # Mask using V3D fz_e > thr so all estimators share identical samples (matching plate.py).
                    mask = fz_e[x:y] > float(thr)
                    if int(mask.sum()) < 20:
                        continue
                    if est_name == "vertical_load_proxy":
                        rel_mm = 1000.0 * (cy_p[mask] - ank_y[mask])
                        fz_w = z_p[mask]
                    else:
                        rel_mm = 1000.0 * (est_cy[x:y][mask] - ank_y[mask])
                        fz_w = est_fz[x:y][mask]
                    ok = np.isfinite(rel_mm) & np.isfinite(fz_w) & (fz_w > 1.0)
                    if int(ok.sum()) < 20:
                        continue
                    w_vals.append(float(np.sum(rel_mm[ok] * fz_w[ok]) / np.sum(fz_w[ok])))
                    u_vals.append(float(np.mean(rel_mm[ok])))
                cop_rows.append(
                    {
                        "subject": subject,
                        "trial": trial,
                        "shoe": "Dev3" if trial.startswith("Dev") else "FR3",
                        "side": side_label,
                        "estimator": est_name,
                        "threshold_n": thr,
                        "n_contacts": len(w_vals),
                        "weighted_contact_median_mm": float(np.median(w_vals)) if w_vals else float("nan"),
                        "weighted_contact_mean_mm": float(np.mean(w_vals)) if w_vals else float("nan"),
                        "unweighted_stance_mean_mm": float(np.mean(u_vals)) if u_vals else float("nan"),
                        "unweighted_contact_median_mm": float(np.median(u_vals)) if u_vals else float("nan"),
                    }
                )

    # 3. Bottom-up Inverse Dynamics validation & recomputed knee/ankle work (200 Hz).
    # Subsample reconstructed 1000 Hz wrench to 200 Hz Master frame clock (verified phase 0).
    f_rec_local_200 = w_local.force_lab[:, ::5][:, :n_master].T
    cop_rec_local_200 = w_local.cop_lab[:, ::5][:, :n_master].T
    tz_rec_local_200 = w_local.free_moment_z[::5][:n_master]
    f_rec_global_200 = w_global.force_lab[:, ::5][:, :n_master].T
    cop_rec_global_200 = w_global.cop_lab[:, ::5][:, :n_master].T
    tz_rec_global_200 = w_global.free_moment_z[::5][:n_master]
    cop_exp_200 = np.column_stack([cx_e[::5][:n_master], cy_e[::5][:n_master], np.zeros(n_master)])

    # Foot distal midpoint (metatarsal heads, falling back to available forefoot markers) at 200 Hz.
    tgt_200 = tgt_data[:n_master]
    r_fdist = _mean_markers_xyz(tgt_names, tgt_axes, tgt_200, ("RMT1H", "RMT5H"))
    l_fdist = _mean_markers_xyz(tgt_names, tgt_axes, tgt_200, ("LMT1H", "LMT5H"))
    # Verify pelvis_hip_landmarks_lab.txt against joint_6d_inputs_lab.txt hip centers (audit completeness).
    r_hip_diff = float(np.nanmedian(np.linalg.norm(hip_lm[:, 0:3] - j6_m[:, 9:12], axis=1)))
    l_hip_diff = float(np.nanmedian(np.linalg.norm(hip_lm[:, 3:6] - j6_m[:, 45:48], axis=1)))

    # Build bilateral side-assigned reconstructed force at 200 Hz (recovering V3D dropped stances!).
    r_ank_200 = j6_m[:, 33:36]
    l_ank_200 = j6_m[:, 69:72]
    f_rec_side_200 = {"right": np.zeros((n_master, 3)), "left": np.zeros((n_master, 3))}
    tz_rec_side_200 = {"right": np.zeros(n_master), "left": np.zeros(n_master)}
    # Assign each continuous contact > 50 N on reconstructed Fz to the lower ankle at mid-contact.
    fz_rec_tot = f_rec_local_200[:, 2]
    loaded_200 = np.flatnonzero(fz_rec_tot > 50.0)
    if len(loaded_200):
        for grp in np.split(loaded_200, np.flatnonzero(np.diff(loaded_200) > 2) + 1):
            if len(grp) < 15:
                continue
            mid = grp[len(grp) // 2]
            if not (np.isfinite(r_ank_200[mid, 2]) and np.isfinite(l_ank_200[mid, 2])):
                continue
            side_g = "right" if r_ank_200[mid, 2] <= l_ank_200[mid, 2] else "left"
            f_rec_side_200[side_g][grp] = f_rec_local_200[grp]
            tz_rec_side_200[side_g][grp] = tz_rec_local_200[grp]

    dt = 1.0 / 200.0
    id_validation: dict[str, Any] = {}
    work_records: list[dict[str, Any]] = []
    phase_curves: dict[str, dict[str, np.ndarray]] = {}
    saved_arrays: dict[str, np.ndarray] = {
        "time_200hz": t_master,
        "force_lab_rec_local_200hz": f_rec_local_200.astype(np.float32),
        "cop_lab_rec_local_200hz": cop_rec_local_200.astype(np.float32),
        "free_moment_z_rec_local_200hz": tz_rec_local_200.astype(np.float32),
        "force_lab_rec_global_200hz": f_rec_global_200.astype(np.float32),
        "cop_lab_rec_global_200hz": cop_rec_global_200.astype(np.float32),
    }

    for side in ("right", "left"):
        if side == "right":
            f_v3d_side = grf_m[:, 0:3]
            m_kne_v3d, w_kne_v3d, p_kne = j6_m[:, 15:18], np.deg2rad(j6_m[:, 18:21]), j6_m[:, 21:24]
            m_ank_v3d, w_ank_v3d, p_ank = j6_m[:, 27:30], np.deg2rad(j6_m[:, 30:33]), j6_m[:, 33:36]
            fdist = r_fdist
            jxyz_kne_p_col, jxyz_ank_p_col = 21, 33  # PowerNorm.X
            jxyz_kne_m_col, jxyz_ank_m_col = 15, 27  # MomentNorm.X
        else:
            f_v3d_side = grf_m[:, 3:6]
            m_kne_v3d, w_kne_v3d, p_kne = j6_m[:, 51:54], np.deg2rad(j6_m[:, 54:57]), j6_m[:, 57:60]
            m_ank_v3d, w_ank_v3d, p_ank = j6_m[:, 63:66], np.deg2rad(j6_m[:, 66:69]), j6_m[:, 69:72]
            fdist = l_fdist
            jxyz_kne_p_col, jxyz_ank_p_col = 57, 69
            jxyz_kne_m_col, jxyz_ank_m_col = 51, 63

        # CRITICAL VALIDATION: feed ORIGINAL V3D GRF + CoP into bottom-up ID!
        id_orig = compute_bottom_up_id(cop_exp_200, f_v3d_side, p_ank, p_kne, fdist, mass_kg, dt=dt)
        # Reconstructed standalone bottom-up ID (all reconstructed contacts, local zeroing).
        id_rec_full = compute_bottom_up_id(
            cop_rec_local_200,
            f_rec_side_200[side],
            p_ank,
            p_kne,
            fdist,
            mass_kg,
            dt=dt,
            free_moment_z=tz_rec_side_200[side],
        )
        # Inertial-preserved wrench substitution (V3D exact inertia + delta external moment).
        m_ext_a_old = -np.cross(cop_exp_200 - p_ank, f_v3d_side)
        m_ext_k_old = -np.cross(cop_exp_200 - p_kne, f_v3d_side)
        m_ext_a_new_loc = -np.cross(cop_rec_local_200 - p_ank, f_rec_local_200)
        m_ext_k_new_loc = -np.cross(cop_rec_local_200 - p_kne, f_rec_local_200)
        m_ext_a_new_glb = -np.cross(cop_rec_global_200 - p_ank, f_rec_global_200)
        m_ext_k_new_glb = -np.cross(cop_rec_global_200 - p_kne, f_rec_global_200)

        m_ank_sub_loc = m_ank_v3d + (m_ext_a_new_loc - m_ext_a_old)
        m_kne_sub_loc = m_kne_v3d + (m_ext_k_new_loc - m_ext_k_old)
        m_ank_sub_glb = m_ank_v3d + (m_ext_a_new_glb - m_ext_a_old)
        m_kne_sub_glb = m_kne_v3d + (m_ext_k_new_glb - m_ext_k_old)

        saved_arrays[f"{side}_ankle_moment_x_rec_nm"] = id_rec_full["M_ank_total"][:, 0].astype(np.float32)
        saved_arrays[f"{side}_knee_moment_x_rec_nm"] = id_rec_full["M_kne_total"][:, 0].astype(np.float32)
        saved_arrays[f"{side}_ankle_moment_x_sub_nm"] = m_ank_sub_loc[:, 0].astype(np.float32)
        saved_arrays[f"{side}_knee_moment_x_sub_nm"] = m_kne_sub_loc[:, 0].astype(np.float32)

        # Round-trip residual on all V3D-assigned loaded frames (> 100 N).
        ok_rt = (
            (f_v3d_side[:, 2] > 100.0)
            & np.isfinite(m_ank_v3d[:, 0])
            & np.isfinite(m_kne_v3d[:, 0])
            & np.isfinite(id_orig["M_ank_total"][:, 0])
            & np.isfinite(id_orig["M_kne_total"][:, 0])
        )
        if int(ok_rt.sum()) > 20:
            ea = id_orig["M_ank_total"][ok_rt, 0] - m_ank_v3d[ok_rt, 0]
            ek = id_orig["M_kne_total"][ok_rt, 0] - m_kne_v3d[ok_rt, 0]
            ea_ext = id_orig["M_ank_ext"][ok_rt, 0] - m_ank_v3d[ok_rt, 0]
            ek_ext = id_orig["M_kne_ext"][ok_rt, 0] - m_kne_v3d[ok_rt, 0]
            id_validation[side] = {
                "n_samples_gt100n": int(ok_rt.sum()),
                "ankle_r": float(np.corrcoef(id_orig["M_ank_total"][ok_rt, 0], m_ank_v3d[ok_rt, 0])[0, 1]),
                "ankle_rms_nm": float(np.sqrt(np.mean(ea * ea))),
                "ankle_rms_nm_kg": float(np.sqrt(np.mean(ea * ea)) / mass_kg),
                "ankle_mae_nm": float(np.mean(np.abs(ea))),
                "ankle_bias_nm": float(np.mean(ea)),
                "ankle_ext_only_rms_nm": float(np.sqrt(np.mean(ea_ext * ea_ext))),
                "knee_r": float(np.corrcoef(id_orig["M_kne_total"][ok_rt, 0], m_kne_v3d[ok_rt, 0])[0, 1]),
                "knee_rms_nm": float(np.sqrt(np.mean(ek * ek))),
                "knee_rms_nm_kg": float(np.sqrt(np.mean(ek * ek)) / mass_kg),
                "knee_mae_nm": float(np.mean(np.abs(ek))),
                "knee_bias_nm": float(np.mean(ek)),
                "knee_ext_only_rms_nm": float(np.sqrt(np.mean(ek_ext * ek_ext))),
                "ankle_labx_vs_v3d_norm_r": float(
                    np.corrcoef(m_ank_v3d[ok_rt, 0] / mass_kg, jxyz_m[ok_rt, jxyz_ank_m_col])[0, 1]
                ),
                "knee_labx_vs_v3d_norm_r": float(
                    np.corrcoef(m_kne_v3d[ok_rt, 0] / mass_kg, jxyz_m[ok_rt, jxyz_kne_m_col])[0, 1]
                ),
            }
        else:
            id_validation[side] = {"n_samples_gt100n": int(ok_rt.sum())}

        # Integrate stance work across two stride cohorts:
        # (1) "v3d_assigned_full": all valid V3D-assigned strides in full trial (comparing v3d_original,
        #     id_orig_roundtrip, rec_exact_local, rec_exact_global, rec_full_id_local on identical strides).
        # (2) "v3d_assigned_heldout": restricted to exact calibrated_v42 held-out window.
        # (3) "reconstructed_all_contacts": all valid reconstructed contacts (recovers V3D-dropped stances!).
        def _collect_work(
            fz_seg: np.ndarray,
            window: tuple[float, float] | None,
            cohort: str,
            methods: list[tuple[str, np.ndarray, np.ndarray]],
            collect_curves: bool = False,
        ) -> None:
            on_200 = np.flatnonzero(np.diff((np.nan_to_num(fz_seg) > 100.0).astype(np.int8)) == 1) + 1
            per_method: dict[str, list[dict[str, float]]] = {m[0]: [] for m in methods}
            curve_buf: dict[str, list[np.ndarray]] = {
                "ank_m_orig": [], "ank_m_idorig": [], "ank_m_rec": [],
                "kne_m_orig": [], "kne_m_idorig": [], "kne_m_rec": [],
                "ank_p_orig": [], "ank_p_rec": [], "kne_p_orig": [], "kne_p_rec": [],
            }
            for x in on_200:
                if window is not None and not (window[0] <= t_master[x] <= window[1]):
                    continue
                stop_hi = min(n_master, x + 90)
                below = np.flatnonzero(np.nan_to_num(fz_seg[x:stop_hi]) <= 100.0)
                below = below[below >= 1]
                if len(below) == 0:
                    continue
                st = int(below[0])
                if not (25 <= st <= 75):
                    continue
                wa_x = w_ank_v3d[x : x + st, 0]
                wk_x = w_kne_v3d[x : x + st, 0]
                if not (np.isfinite(wa_x).all() and np.isfinite(wk_x).all()):
                    continue
                # Check all methods finite on this stance so method comparisons share exact strides.
                if not all(
                    np.isfinite(ma[x : x + st]).all() and np.isfinite(mk[x : x + st]).all()
                    for _, ma, mk in methods
                ):
                    continue
                if np.max(np.abs(m_ank_v3d[x : x + st, 0] / mass_kg)) > 6.0 and cohort.startswith("v3d_"):
                    continue

                for mname, ma_arr, mk_arr in methods:
                    pa = (ma_arr[x : x + st] * wa_x) / mass_kg
                    pk = (mk_arr[x : x + st] * wk_x) / mass_kg
                    wa_d = integrate_stance_thirds(pa, dt)
                    wk_d = integrate_stance_thirds(pk, dt)
                    per_method[mname].append(
                        {
                            "ank_pos": wa_d["stance"][0],
                            "ank_neg": wa_d["stance"][1],
                            "ank_net": wa_d["stance"][2],
                            "ank_t1_pos": wa_d["third_1"][0],
                            "ank_t2_pos": wa_d["third_2"][0],
                            "ank_t3_pos": wa_d["third_3"][0],
                            "kne_pos": wk_d["stance"][0],
                            "kne_neg": wk_d["stance"][1],
                            "kne_net": wk_d["stance"][2],
                            "kne_t1_pos": wk_d["third_1"][0],
                            "kne_t2_pos": wk_d["third_2"][0],
                            "kne_t3_pos": wk_d["third_3"][0],
                        }
                    )
                if collect_curves:
                    g101 = np.linspace(0.0, st - 1, 101)
                    xs = np.arange(st, dtype=np.float64)
                    curve_buf["ank_m_orig"].append(np.interp(g101, xs, m_ank_v3d[x : x + st, 0] / mass_kg))
                    curve_buf["ank_m_idorig"].append(np.interp(g101, xs, id_orig["M_ank_total"][x : x + st, 0] / mass_kg))
                    curve_buf["ank_m_rec"].append(np.interp(g101, xs, m_ank_sub_loc[x : x + st, 0] / mass_kg))
                    curve_buf["kne_m_orig"].append(np.interp(g101, xs, m_kne_v3d[x : x + st, 0] / mass_kg))
                    curve_buf["kne_m_idorig"].append(np.interp(g101, xs, id_orig["M_kne_total"][x : x + st, 0] / mass_kg))
                    curve_buf["kne_m_rec"].append(np.interp(g101, xs, m_kne_sub_loc[x : x + st, 0] / mass_kg))
                    curve_buf["ank_p_orig"].append(np.interp(g101, xs, (m_ank_v3d[x : x + st, 0] * wa_x) / mass_kg))
                    curve_buf["ank_p_rec"].append(np.interp(g101, xs, (m_ank_sub_loc[x : x + st, 0] * wa_x) / mass_kg))
                    curve_buf["kne_p_orig"].append(np.interp(g101, xs, (m_kne_v3d[x : x + st, 0] * wk_x) / mass_kg))
                    curve_buf["kne_p_rec"].append(np.interp(g101, xs, (m_kne_sub_loc[x : x + st, 0] * wk_x) / mass_kg))

            if collect_curves and curve_buf["ank_m_orig"]:
                phase_curves[side] = {k: np.mean(v, axis=0) for k, v in curve_buf.items()}

            for mname, recs in per_method.items():
                n_st = len(recs)
                avail = n_st >= MIN_STRIDES_PER_SIDE_TRIAL
                row: dict[str, Any] = {
                    "subject": subject,
                    "trial": trial,
                    "shoe": "Dev3" if trial.startswith("Dev") else "FR3",
                    "side": side,
                    "cohort": cohort,
                    "method": mname,
                    "n_stances": n_st,
                    "available": avail,
                }
                for key in (
                    "ank_pos", "ank_neg", "ank_net", "ank_t1_pos", "ank_t2_pos", "ank_t3_pos",
                    "kne_pos", "kne_neg", "kne_net", "kne_t1_pos", "kne_t2_pos", "kne_t3_pos",
                ):
                    row[key] = float(np.mean([r[key] for r in recs])) if avail else float("nan")
                work_records.append(row)

        v3d_methods = [
            ("v3d_original", m_ank_v3d[:, 0], m_kne_v3d[:, 0]),
            ("v3d_id_roundtrip", id_orig["M_ank_total"][:, 0], id_orig["M_kne_total"][:, 0]),
            ("reconstructed_local_exact_inert", m_ank_sub_loc[:, 0], m_kne_sub_loc[:, 0]),
            ("reconstructed_global_exact_inert", m_ank_sub_glb[:, 0], m_kne_sub_glb[:, 0]),
            ("reconstructed_local_full_id", id_rec_full["M_ank_total"][:, 0], id_rec_full["M_kne_total"][:, 0]),
        ]
        _collect_work(f_v3d_side[:, 2], None, "v3d_assigned_full", v3d_methods, collect_curves=True)
        if heldout_window is not None:
            _collect_work(f_v3d_side[:, 2], heldout_window, "v3d_assigned_heldout", v3d_methods)
        # Reconstructed all contacts cohort (recovers V3D-dropped stances via standalone bottom-up ID).
        _collect_work(
            f_rec_side_200[side][:, 2],
            None,
            "reconstructed_all_contacts",
            [("reconstructed_local_full_id", id_rec_full["M_ank_total"][:, 0], id_rec_full["M_kne_total"][:, 0])],
        )
        if heldout_window is not None:
            _collect_work(
                f_rec_side_200[side][:, 2],
                heldout_window,
                "reconstructed_heldout_contacts",
                [("reconstructed_local_full_id", id_rec_full["M_ank_total"][:, 0], id_rec_full["M_kne_total"][:, 0])],
            )

    if save_npz:
        npz_dir = out_dir / "recomputed_wrenches"
        npz_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_dir / f"{subject}_{trial}_recomputed.npz", **saved_arrays)

    # Summarize trial audit diagnostics.
    trial_audit = {
        "subject": subject,
        "trial": trial,
        "mass_kg": mass_kg,
        "c3d_path": str(paths["c3d"]),
        "master_v3d_path": str(paths["master"]),
        "v3d_export_path": str(paths["v3d_exp"]),
        "c3d_plate": {
            "type": fp_type,
            "channel_1based": ch_1b.tolist(),
            "cal_matrix_diag": np.diag(cal_mat).round(4).tolist(),
            "cal_matrix_offdiag_max": float(np.max(np.abs(cal_mat - np.diag(np.diag(cal_mat))))),
            "zero_param": fp_zero,
            "c3d_origin_mm": (c3d_origin_m * 1000.0).round(2).tolist(),
            "v3d_override_origin_mm": (V3D_OVERRIDE_ORIGIN_M * 1000.0).round(2).tolist(),
            "c3d_corners_center_mm": (ctr_c * 1000.0).round(2).tolist(),
            "v3d_corners_center_mm": (ctr_v * 1000.0).round(2).tolist(),
            "corners_center_shift_mm": ((ctr_v - ctr_c) * 1000.0).round(2).tolist(),
            "c3d_plate_tilt_deg": float(np.degrees(np.arccos(np.clip(-rot_c[2, 2], -1.0, 1.0)))),
        },
        "clocks_and_alignment": {
            "c3d_point_rate_hz": c3d.point_rate,
            "c3d_analog_rate_hz": c3d.analog_rate,
            "v3d_manifest_analog_rate_hz": float(v3d_manifest.get("analog_rate_hz", float("nan"))),
            "motion_time_frames": int(len(t_pt)),
            "motion_analog_samples": int(len(t_an)),
            "master_export_frames": int(n_master),
            "master_vs_v3d_exports_phase0_fz_rms_n": round(master_vs_exp_rms, 5),
            "master_vs_v3d_exports_phase0_fz_max_n": round(master_vs_exp_max, 5),
            "pelvis_hip_landmark_vs_j6_median_diff_m": [round(r_hip_diff, 5), round(l_hip_diff, 5)],
        },
        "filtering_parity_gt500n": {
            "unfiltered_fz_std_n": round(float((fz_e[mask_hi] - fz_raw_unfilt[mask_hi]).std()), 4),
            "butter_20hz_1bidir_fz_std_n": round(float((fz_e[mask_hi] - fz_filt_1bidir[mask_hi]).std()), 4),
            "butter_20hz_2bidir_fz_std_n": round(float((fz_e[mask_hi] - fz_filt_2bidir[mask_hi]).std()), 4),
        },
        "transform_and_baseline_audit": {
            "v3d_corners_force_diff_std_xyz_n": np.round(df_v.std(axis=1), 4).tolist(),
            "c3d_corners_force_diff_std_xyz_n": np.round(df_c.std(axis=1), 4).tolist(),
            "v3d_export_force_offset_xyz_n": np.round(df_v.mean(axis=1), 3).tolist(),
            "true_flight_fz_offset_n": round(true_air_fz_n, 3),
            "v3d_spurious_fz_error_n": round(float(df_v[2].mean() + true_air_fz_n), 3),
            "v3d_fitted_shear_lever_y_mm": round(float(-sol_mx[1] * 1000.0), 3),
            "v3d_fitted_shear_lever_x_mm": round(float(sol_my[0] * 1000.0), 3),
            "v3d_cop_mx_regression_rms_nm": round(rms_mx, 4),
            "v3d_cop_my_regression_rms_nm": round(rms_my, 4),
            "v3d_spurious_pitch_moment_offset_nm": round(float(-sol_mx[3]), 3),
            "v3d_spurious_roll_moment_offset_nm": round(float(-sol_my[3]), 3),
            "true_flight_pitch_moment_nm": round(true_air_my_nm, 3),
            "true_flight_roll_moment_nm": round(true_air_mx_nm, 3),
            "local_flight_pitch_moment_median_nm": round(float(np.median(w_local.local_air_my_nm)), 3)
            if len(w_local.local_air_my_nm)
            else None,
            "early_to_late_flight_v_drift_n": np.round(drift_v_n, 3).tolist(),
        },
        "prepare_grf_reference_shear_audit": {
            "on_v3d_exported_forces": shear_diag_v3d,
            "on_reconstructed_forces": shear_diag_rec,
        },
        "foot_assignment_audit": {
            "v3d_assigned_sample_fraction": round(v3d_assigned_frac, 4),
            "contacts_1000hz_count": len(cop_contacts_by_side["both"]),
            "v3d_labeled_contact_agreement": round(assign_agree_v3d / max(1, assign_v3d_labeled), 4),
            "v3d_labeled_contacts_checked": assign_v3d_labeled,
            "foot3d_centroid_vs_lower_ankle_agreement": round(
                assign_agree_3d_dist / max(1, len(cop_contacts_by_side["both"])), 4
            ),
        },
        "id_roundtrip_validation": id_validation,
    }
    return {
        "audit": trial_audit,
        "cop_rows": cop_rows,
        "work_records": work_records,
        "phase_curves": phase_curves,
    }


def _plot_plate_and_cop(
    audits: list[dict[str, Any]],
    cop_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel A: V3D spurious pitch-moment baseline error vs true flight pitch moment.
    ax = axes[0]
    labels = [f"{a['subject']}\n{a['trial']}" for a in audits]
    x = np.arange(len(labels))
    spurious = [a["transform_and_baseline_audit"]["v3d_spurious_pitch_moment_offset_nm"] for a in audits]
    true_air = [a["transform_and_baseline_audit"]["true_flight_pitch_moment_nm"] for a in audits]
    w = 0.36
    ax.bar(x - w / 2, spurious, width=w, color="#d62728", label="V3D exported pitch-moment offset (FP_Auto_Baseline)")
    ax.bar(x + w / 2, true_air, width=w, color="#1f77b4", label="True unloaded flight pitch moment (raw C3D)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axvline(3.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Pitch moment offset about plate center (N·m)")
    ax.set_title("A. V3D FP_Auto_Baseline Pitch-Moment Error vs True Flight Zero")
    ax.set_ylim(-36.0, 38.0)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 3-estimator CoP ahead of ankle (both legs, weighted contact median, >100 N).
    ax = axes[1]
    est_specs = [
        ("v3d_exported", "1. V3D exported CoP", "#d62728", "o"),
        ("vertical_load_proxy", "2. Vertical-load proxy (plate.py)", "#ff7f0e", "s"),
        ("full_3d_global_zero", "3a. Full 3D CoP (global zero)", "#2ca02c", "^"),
        ("full_3d_local_zero", "3b. Full 3D CoP (local zero)", "#1f77b4", "D"),
    ]
    lookup = {
        (r["subject"], r["trial"], r["estimator"]): r["weighted_contact_median_mm"]
        for r in cop_rows
        if r["side"] == "both" and r["threshold_n"] == 100
    }
    for idx_e, (ekey, elab, col, mk) in enumerate(est_specs):
        ys = [lookup.get((a["subject"], a["trial"], ekey), np.nan) for a in audits]
        ax.plot(x + (idx_e - 1.5) * 0.08, ys, marker=mk, lw=1.6, ms=6, color=col, label=elab)
    ax.axvline(3.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Fore-aft CoP ahead of ankle, Fz-weighted median (mm)")
    ax.set_title("B. CoP Estimators Side-by-Side (>100 N, Both Legs)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_id_and_curves(
    curves_by_key: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]],
    audits: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=150)
    phase = np.linspace(0.0, 100.0, 101)

    # Top-left: ID Round-trip validation on F11 Dev3_2 right leg (V3D original vs bottom-up ID).
    ax = axes[0, 0]
    c_val = curves_by_key.get(("F11", "Dev3_2"), {}).get("right")
    if c_val is not None:
        ax.plot(phase, c_val["ank_m_orig"], color="#1f77b4", lw=2.2, label="V3D AnkleMomentLab_X")
        ax.plot(phase, c_val["ank_m_idorig"], color="#1f77b4", lw=1.6, ls="--", label="Bottom-up ID (V3D GRF+CoP)")
        ax.plot(phase, c_val["kne_m_orig"], color="#d62728", lw=2.2, label="V3D KneeMomentLab_X")
        ax.plot(phase, c_val["kne_m_idorig"], color="#d62728", lw=1.6, ls="--", label="Bottom-up ID (V3D GRF+CoP)")
    a_val = next((a["id_roundtrip_validation"].get("right", {}) for a in audits if a["subject"] == "F11" and a["trial"] == "Dev3_2"), {})
    ax.set_title(
        f"A. Bottom-Up ID Validation (F11 Dev3_2 Right)\n"
        f"Ankle r={a_val.get('ankle_r', float('nan')):.4f} RMS={a_val.get('ankle_rms_nm_kg', float('nan')):.3f} Nm/kg | "
        f"Knee r={a_val.get('knee_r', float('nan')):.4f} RMS={a_val.get('knee_rms_nm_kg', float('nan')):.3f} Nm/kg",
        fontsize=9.5,
    )
    ax.set_xlabel("Stance phase (%)")
    ax.set_ylabel("Sagittal internal moment (N·m/kg)")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Top-right: F11 Right Ankle Power — Original V3D vs Reconstructed across all 4 trials.
    colors = {"Dev3_1": "#d62728", "Dev3_2": "#ff7f0e", "FR3_1": "#1f77b4", "FR3_2": "#2ca02c"}
    ax = axes[0, 1]
    for tr in CANONICAL_TRIALS:
        cv = curves_by_key.get(("F11", tr), {}).get("right")
        if cv is None:
            continue
        ax.plot(phase, cv["ank_p_orig"], color=colors[tr], lw=1.5, ls=":", alpha=0.85, label=f"{tr} V3D orig")
        ax.plot(phase, cv["ank_p_rec"], color=colors[tr], lw=2.0, label=f"{tr} Reconstructed")
    ax.set_title("B. F11 Right Ankle Sagittal Power: V3D Original vs Reconstructed")
    ax.set_xlabel("Stance phase (%)")
    ax.set_ylabel("Sagittal power (W/kg)")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.legend(fontsize=7.2, ncol=2)
    ax.grid(alpha=0.3)

    # Bottom-left: F11 Right Knee Power — Original V3D vs Reconstructed across all 4 trials.
    ax = axes[1, 0]
    for tr in CANONICAL_TRIALS:
        cv = curves_by_key.get(("F11", tr), {}).get("right")
        if cv is None:
            continue
        ax.plot(phase, cv["kne_p_orig"], color=colors[tr], lw=1.5, ls=":", alpha=0.85, label=f"{tr} V3D orig")
        ax.plot(phase, cv["kne_p_rec"], color=colors[tr], lw=2.0, label=f"{tr} Reconstructed")
    ax.set_title("C. F11 Right Knee Sagittal Power: V3D Original vs Reconstructed")
    ax.set_xlabel("Stance phase (%)")
    ax.set_ylabel("Sagittal power (W/kg)")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.legend(fontsize=7.2, ncol=2)
    ax.grid(alpha=0.3)

    # Bottom-right: F06 Right Ankle Power — Original V3D vs Reconstructed across all 4 trials.
    ax = axes[1, 1]
    for tr in CANONICAL_TRIALS:
        cv = curves_by_key.get(("F06", tr), {}).get("right")
        if cv is None:
            continue
        ax.plot(phase, cv["ank_p_orig"], color=colors[tr], lw=1.5, ls=":", alpha=0.85, label=f"{tr} V3D orig")
        ax.plot(phase, cv["ank_p_rec"], color=colors[tr], lw=2.0, label=f"{tr} Reconstructed")
    ax.set_title("D. F06 Right Ankle Sagittal Power: V3D Original vs Reconstructed")
    ax.set_xlabel("Stance phase (%)")
    ax.set_ylabel("Sagittal power (W/kg)")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.legend(fontsize=7.2, ncol=2)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_work_and_loto(
    work_records: list[dict[str, Any]],
    loto_summary: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel A: Per-trial F11 Right Ankle+ and Knee+ work (V3D original vs Reconstructed).
    ax = axes[0]
    w_lut = {
        (r["subject"], r["trial"], r["method"]): r
        for r in work_records
        if r["side"] == "right" and r["cohort"] == "v3d_assigned_full"
    }
    x = np.arange(len(CANONICAL_TRIALS))
    bw = 0.19
    a_orig = [w_lut[("F11", t, "v3d_original")]["ank_pos"] for t in CANONICAL_TRIALS]
    a_rec = [w_lut[("F11", t, "reconstructed_local_exact_inert")]["ank_pos"] for t in CANONICAL_TRIALS]
    k_orig = [w_lut[("F11", t, "v3d_original")]["kne_pos"] for t in CANONICAL_TRIALS]
    k_rec = [w_lut[("F11", t, "reconstructed_local_exact_inert")]["kne_pos"] for t in CANONICAL_TRIALS]
    ax.bar(x - 1.5 * bw, a_orig, width=bw, color="#ff9896", edgecolor="#d62728", label="Ankle+ V3D orig")
    ax.bar(x - 0.5 * bw, a_rec, width=bw, color="#d62728", label="Ankle+ Reconstructed")
    ax.bar(x + 0.5 * bw, k_orig, width=bw, color="#aec7e8", edgecolor="#1f77b4", label="Knee+ V3D orig")
    ax.bar(x + 1.5 * bw, k_rec, width=bw, color="#1f77b4", label="Knee+ Reconstructed")
    ax.set_xticks(x)
    ax.set_xticklabels(CANONICAL_TRIALS)
    ax.set_ylabel("Stance positive work (J/kg)")
    ax.set_title("A. F11 Right Leg Positive Work by Trial: Before vs After Reconstruction")
    ax.set_ylim(0.0, 0.54)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Runner-by-shoe interaction D = Delta_F11 - Delta_F06 with LOTO error bars!
    ax = axes[1]
    sel = [
        ("v3d_assigned_full", "right", "ank_pos", "Ankle+\n(Right)"),
        ("v3d_assigned_full", "right", "kne_pos", "Knee+\n(Right)"),
        ("v3d_assigned_full", "left", "ank_pos", "Ankle+\n(Left)"),
        ("v3d_assigned_full", "left", "kne_pos", "Knee+\n(Left)"),
    ]
    l_lut = {
        (r["cohort"], r["side"], r["metric"], r["method"]): r
        for r in loto_summary
        if r["summary_kind"] == "all_trials"
    }
    x2 = np.arange(len(sel))
    w2 = 0.34
    for idx_m, (mkey, mlab, col) in enumerate([
        ("v3d_original", "Original V3D (FP_Auto_Baseline)", "#d62728"),
        ("reconstructed_local_exact_inert", "Reconstructed 3D Wrench (Local Zero)", "#1f77b4"),
    ]):
        vals, lo_e, hi_e = [], [], []
        for coh, sd, met, _ in sel:
            row = l_lut.get((coh, sd, met, mkey))
            if row and np.isfinite(row["D"]):
                v = row["D"]
                vals.append(v)
                lo_e.append(max(0.0, v - row["loto_D_min"]) if np.isfinite(row["loto_D_min"]) else 0.0)
                hi_e.append(max(0.0, row["loto_D_max"] - v) if np.isfinite(row["loto_D_max"]) else 0.0)
            else:
                vals.append(0.0)
                lo_e.append(0.0)
                hi_e.append(0.0)
        ax.bar(
            x2 + (idx_m - 0.5) * w2,
            vals,
            width=w2,
            color=col,
            alpha=0.88,
            yerr=[lo_e, hi_e],
            capsize=4,
            label=mlab,
        )
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels([s[3] for s in sel])
    ax.set_ylabel("Interaction D = ΔF11 − ΔF06 (J/kg, bars = LOTO min..max)")
    ax.set_title("B. Runner-by-Shoe Interaction D Survival After Reconstruction")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_audit(
    *,
    subjects: tuple[str, ...] = ("F11", "F06"),
    trials: tuple[str, ...] = CANONICAL_TRIALS,
    c3d_root: Path = DEFAULT_C3D_ROOT,
    v3d_master_root: Path = DEFAULT_V3D_MASTER_ROOT,
    repo_root: Path = DEFAULT_REPO_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    save_npz: bool = True,
) -> dict[str, Any]:
    """Run complete v44.2B plate-wrench, CoP, and inverse-dynamics audit and write all deliverables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audits: list[dict[str, Any]] = []
    cop_rows: list[dict[str, Any]] = []
    work_records: list[dict[str, Any]] = []
    curves_by_key: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}

    for subj in subjects:
        ho_windows = _load_heldout_windows(repo_root, subj)
        for tr in trials:
            res = _audit_single_trial(
                subj,
                tr,
                c3d_root=c3d_root,
                v3d_master_root=v3d_master_root,
                repo_root=repo_root,
                out_dir=out_dir,
                heldout_window=ho_windows.get(tr),
                save_npz=save_npz,
            )
            audits.append(res["audit"])
            cop_rows.extend(res["cop_rows"])
            work_records.extend(res["work_records"])
            curves_by_key[(subj, tr)] = res["phase_curves"]

    # Append CoP summary contrast rows (Delta & D) to cop_comparison.csv when both F11 and F06 present.
    cop_summary_rows: list[dict[str, Any]] = []
    if len(subjects) == 2 and tuple(subjects) == ("F11", "F06"):
        for side_label in ("both", "right", "left"):
            for est in (
                "v3d_exported",
                "vertical_load_proxy",
                "full_3d_global_zero",
                "full_3d_local_zero",
                "full_3d_c3d_corners_z60",
            ):
                for thr in COP_THRESHOLDS_N:
                    for col in ("weighted_contact_median_mm", "unweighted_stance_mean_mm"):
                        tmap: dict[str, dict[str, float]] = {"F11": {}, "F06": {}}
                        for r in cop_rows:
                            if r["side"] == side_label and r["estimator"] == est and r["threshold_n"] == thr:
                                tmap[r["subject"]][r["trial"]] = r[col]
                        cinfo = compute_contrasts_and_loto(tmap, subjects=("F11", "F06"))
                        cop_summary_rows.append(
                            {
                                "side": side_label,
                                "estimator": est,
                                "threshold_n": thr,
                                "summary_stat": col,
                                "delta_F11_all_mm": cinfo["all_trials"]["delta_F11"],
                                "delta_F06_all_mm": cinfo["all_trials"]["delta_F06"],
                                "D_all_mm": cinfo["all_trials"]["D"],
                                "delta_F11_pair1_mm": cinfo["matched_pair_1"]["delta_F11"],
                                "delta_F11_pair2_mm": cinfo["matched_pair_2"]["delta_F11"],
                                "loto_D_min_mm": cinfo["loto_D_min"],
                                "loto_D_max_mm": cinfo["loto_D_max"],
                                "F11_dev3_spread_mm": abs(
                                    tmap["F11"].get("Dev3_2", float("nan"))
                                    - tmap["F11"].get("Dev3_1", float("nan"))
                                ),
                                "F11_fr3_spread_mm": abs(
                                    tmap["F11"].get("FR3_2", float("nan"))
                                    - tmap["F11"].get("FR3_1", float("nan"))
                                ),
                            }
                        )

    # Build LOTO and matched-pair sensitivity rows across cohorts, sides, methods, and work metrics.
    loto_rows_out: list[dict[str, Any]] = []
    if len(subjects) == 2 and tuple(subjects) == ("F11", "F06"):
        cohorts_methods = sorted({(r["cohort"], r["method"]) for r in work_records})
        for cohort, method in cohorts_methods:
            for side in ("right", "left"):
                for metric in ("ank_pos", "ank_neg", "ank_net", "ank_t3_pos", "kne_pos", "kne_neg", "kne_net"):
                    tmap = {"F11": {}, "F06": {}}
                    for r in work_records:
                        if r["cohort"] == cohort and r["method"] == method and r["side"] == side and r["available"]:
                            tmap[r["subject"]][r["trial"]] = r[metric]
                    cinfo = compute_contrasts_and_loto(tmap, subjects=("F11", "F06"))
                    for kind in ("all_trials", "matched_pair_1", "matched_pair_2"):
                        entry = cinfo[kind]
                        loto_rows_out.append(
                            {
                                "cohort": cohort,
                                "side": side,
                                "method": method,
                                "metric": metric,
                                "summary_kind": kind,
                                "dropped_subject": "",
                                "dropped_trial": "",
                                "delta_F11": entry["delta_F11"],
                                "delta_F06": entry["delta_F06"],
                                "D": entry["D"],
                                "loto_D_min": cinfo["loto_D_min"] if kind == "all_trials" else float("nan"),
                                "loto_D_max": cinfo["loto_D_max"] if kind == "all_trials" else float("nan"),
                                "loto_D_sign_consistent": cinfo["loto_D_sign_consistent"] if kind == "all_trials" else "",
                            }
                        )
                    for lr in cinfo["loto_rows"]:
                        loto_rows_out.append(
                            {
                                "cohort": cohort,
                                "side": side,
                                "method": method,
                                "metric": metric,
                                "summary_kind": "loto_drop",
                                "dropped_subject": lr["dropped_subject"],
                                "dropped_trial": lr["dropped_trial"],
                                "delta_F11": lr["delta_F11"],
                                "delta_F06": lr["delta_F06"],
                                "D": lr["D"],
                                "loto_D_min": float("nan"),
                                "loto_D_max": float("nan"),
                                "loto_D_sign_consistent": "",
                            }
                        )

    # Write CSV & JSON artifacts.
    cop_csv = out_dir / "cop_comparison.csv"
    work_csv = out_dir / "recomputed_work_summary.csv"
    loto_csv = out_dir / "loto_sensitivity.csv"
    audit_json = out_dir / "plate_audit.json"
    manifest_json = out_dir / "manifest.json"

    _write_csv(cop_csv, cop_rows)
    _write_csv(work_csv, work_records)
    _write_csv(loto_csv, loto_rows_out)

    plate_audit_payload = {
        "schema": "v44_2b_plate_wrench_audit_1",
        "subjects": list(subjects),
        "trials": list(trials),
        "primary_reconstruction_config": {
            "corners_source": "Visual3D Modify_Force_Platform_Parameters (Z=-27mm)",
            "origin_mm": (V3D_OVERRIDE_ORIGIN_M * 1000.0).tolist(),
            "shear_z_eff_mm": V3D_OBSERVED_SHEAR_Z_M * 1000.0,
            "cop_lab_z_plane_mm": 0.0,
            "filter": "20 Hz 4th-order zero-lag Butterworth (2 bidirectional 2nd-order passes, Winter C=0.65953)",
            "zeroing_primary": "local adjacent flight-phase windows [x-100:x-30, y+30:y+100] (plus global flight median)",
        },
        "cop_contrast_summary": cop_summary_rows,
        "trials_audit": audits,
    }
    audit_json.write_text(json.dumps(plate_audit_payload, indent=2) + "\n", encoding="utf-8")

    # Generate clear diagnostic PNGs.
    png_cop = out_dir / "plate_baseline_and_cop_audit.png"
    png_id = out_dir / "id_validation_and_curves.png"
    png_work = out_dir / "work_contrasts_and_loto.png"
    _plot_plate_and_cop(audits, cop_rows, png_cop)
    _plot_id_and_curves(curves_by_key, audits, png_id)
    if loto_rows_out:
        _plot_work_and_loto(work_records, loto_rows_out, png_work)

    # Write manifest with SHA256 hashes of emitted files and read-only provenance note.
    emitted = [p for p in (audit_json, cop_csv, work_csv, loto_csv, png_cop, png_id, png_work) if p.is_file()]
    manifest = {
        "schema": "v44_2b_manifest_1",
        "out_dir": str(out_dir.resolve()),
        "subjects": list(subjects),
        "trials": list(trials),
        "read_only_sources": {
            "c3d_root": str(c3d_root),
            "v3d_master_root": str(v3d_master_root),
            "repo_root": str(repo_root),
            "original_exports_modified": False,
            "calibrated_v42_modified": False,
        },
        "files": {
            p.name: {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in emitted
        },
    }
    manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest": manifest,
        "plate_audit": plate_audit_payload,
        "cop_rows": cop_rows,
        "work_records": work_records,
        "loto_rows": loto_rows_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", default=["F11", "F06"], help="Subject IDs to audit")
    parser.add_argument("--trials", nargs="+", default=list(CANONICAL_TRIALS), help="Canonical trial names")
    parser.add_argument("--c3d-root", type=Path, default=DEFAULT_C3D_ROOT)
    parser.add_argument("--v3d-master-root", type=Path, default=DEFAULT_V3D_MASTER_ROOT)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-npz", action="store_true", help="Skip saving recomputed per-trial NPZ traces")
    args = parser.parse_args(argv)

    res = run_audit(
        subjects=tuple(args.subjects),
        trials=tuple(args.trials),
        c3d_root=args.c3d_root,
        v3d_master_root=args.v3d_master_root,
        repo_root=args.repo_root,
        out_dir=args.out,
        save_npz=not args.no_npz,
    )
    print(f"v44.2B audit complete -> {args.out}")
    for row in res["plate_audit"]["cop_contrast_summary"]:
        if row["side"] == "both" and row["threshold_n"] == 100 and row["summary_stat"] == "weighted_contact_median_mm":
            print(
                f"  CoP (>100N both, weighted med) {row['estimator']:24s}: "
                f"dF11={row['delta_F11_all_mm']:+6.2f} dF06={row['delta_F06_all_mm']:+6.2f} "
                f"D={row['D_all_mm']:+6.2f} mm | F11 Dev3 spread={row['F11_dev3_spread_mm']:5.2f} mm"
            )
    for row in res["loto_rows"]:
        if row["summary_kind"] == "all_trials" and row["cohort"] == "v3d_assigned_full" and row["side"] == "right" and row["metric"] in ("ank_pos", "kne_pos") and row["method"] in ("v3d_original", "reconstructed_local_exact_inert", "reconstructed_local_full_id"):
            print(
                f"  Work (Right {row['metric']}) {row['method']:32s}: "
                f"dF11={row['delta_F11']:+.4f} dF06={row['delta_F06']:+.4f} D={row['D']:+.4f} "
                f"(LOTO D=[{row['loto_D_min']:+.4f}, {row['loto_D_max']:+.4f}])"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

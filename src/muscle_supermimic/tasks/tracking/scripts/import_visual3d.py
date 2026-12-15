"""Retarget one bilateral Visual3D treadmill clip to MS-Human-700 Locomotion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, resolve_subject_scale
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    foot_scale_from_model,
    load_foot_shoe,
    mounted_anchors,
    scale_shoe_footprint,
)
from muscle_supermimic.tasks.tracking.scripts.retarget_myofullbody import lowest_foot_point
from muscle_supermimic.tasks.tracking.tracking_env_cfg import DECIMATION, TIMESTEP

SIDES = ("R", "L")
PELVIS = ("LASI", "RASI", "LPSI", "RPSI")
FOOT = ("CAL1", "CAL2", "CAL3", "MT1H", "MT5H")
LOWER_HEEL = slice(1, 3)


def estimate_subject_scale(trial: str | Path, manifest: dict | None = None) -> SubjectScale:
    """Estimate anthropometric ``SubjectScale`` from a trial's static joint centers and model mass."""
    trial = Path(trial)
    if manifest is None:
        manifest = json.loads((trial / "visual3d_manifest.json").read_text(encoding="utf-8-sig"))
    to_world = lab_rotation(manifest["forward_axis"], manifest["up_axis"])
    centers = tuple(side + name for side in SIDES for name in ("HIP", "KNEE", "ANKLE"))
    _, vals = read_table(trial / "static_joint_centers.txt", centers, ("X", "Y", "Z"), "LINK_MODEL_BASED", "ORIGINAL")
    sc = np.median(vals @ to_world.T, axis=0).reshape(2, 3, 3)

    mass_kg = 0.0
    mass_path = trial / "model_mass.txt"
    if mass_path.is_file():
        _, mvals = read_table(mass_path, ("MASS",), ("X",), "METRIC", "PROCESSED")
        mass_kg = float(np.median(mvals))

    tmpl = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(tmpl)
    mujoco.mj_kinematics(tmpl, d)
    hip_w_tmpl = float(np.linalg.norm(d.xpos[tmpl.body("femur_l").id] - d.xpos[tmpl.body("femur_r").id]))
    hip_w_subj = float(np.linalg.norm(sc[1, 0] - sc[0, 0]))
    femur_scales, tibia_scales = [], []
    for i, s in enumerate(("r", "l")):
        th_tmpl = float(np.linalg.norm(d.xpos[tmpl.body(f"femur_{s}").id] - d.xpos[tmpl.body(f"tibia_{s}").id]))
        sh_tmpl = float(np.linalg.norm(d.xpos[tmpl.body(f"tibia_{s}").id] - d.xpos[tmpl.body(f"talus_{s}").id]))
        femur_scales.append(round(float(np.linalg.norm(sc[i, 0] - sc[i, 1])) / th_tmpl, 5))
        tibia_scales.append(round(float(np.linalg.norm(sc[i, 1] - sc[i, 2])) / sh_tmpl, 5))

    foot_scales = [1.0, 1.0]
    static_targets_path = trial / "static_all_targets.txt"
    if static_targets_path.is_file():
        try:
            _, fvals = read_table(
                static_targets_path, ("RCAL1", "RTOE", "LCAL1", "LTOE"), ("X", "Y", "Z"), "TARGET", "ORIGINAL"
            )
            fmed = np.nanmedian(fvals, axis=0)
            # Nominal MS-Human-700 outer shoe length (CAL1->TOE) is 0.255 m (matching F01 = 1.00).
            ref_foot_len_m = 0.255
            for i, (ci, ti) in enumerate(((0, 1), (2, 3))):
                flen = float(np.linalg.norm(fmed[ti] - fmed[ci]))
                if np.isfinite(flen) and flen > 0.15:
                    foot_scales[i] = round(float(np.clip(flen / ref_foot_len_m, 0.75, 1.35)), 5)
        except Exception:
            pass

    return SubjectScale(
        mass_kg=round(mass_kg, 4),
        pelvis_width_scale=round(hip_w_subj / hip_w_tmpl, 5),
        femur_scale=tuple(femur_scales),
        tibia_scale=tuple(tibia_scales),
        foot_scale=tuple(foot_scales),
    )


def read_table(
    path: Path,
    signals: tuple[str, ...],
    axes: tuple[str, ...],
    kind: str,
    folder: str,
    *,
    allow_missing: bool = False,
):
    """Read selected Visual3D signals with exact component and frame alignment."""
    with path.open(encoding="utf-8-sig") as stream:
        source, labels, kinds, folders, components = (
            stream.readline().rstrip("\r\n").split("\t") for _ in range(5)
        )
        if components[0] != "ITEM" or len({len(row) for row in (source, labels, kinds, folders, components)}) != 1:
            raise ValueError(f"{path}: invalid Visual3D header")
        col_map: list[int | None] = []
        present_cols: list[int] = []
        for label in signals:
            for axis in axes:
                matches = [
                    i for i in range(1, len(labels))
                    if (labels[i], kinds[i], folders[i], components[i]) == (label, kind, folder, axis)
                ]
                if len(matches) == 1:
                    col_map.append(matches[0])
                    present_cols.append(matches[0])
                elif allow_missing and len(matches) == 0:
                    col_map.append(None)
                else:
                    raise ValueError(f"{path}: expected one {kind}/{folder}/{label}/{axis} column")
        if not present_cols:
            raise ValueError(f"{path}: none of the requested signals were found")
        recordings = {source[i] for i in present_cols}
        if len(recordings) != 1 or "" in recordings:
            raise ValueError(f"{path}: selected signals must come from one recording")
        rows = np.genfromtxt(stream, delimiter="\t", usecols=(0, *present_cols), ndmin=2)
    if len(rows) < 1 or not np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1)):
        raise ValueError(f"{path}: expected consecutive ITEM numbers starting at one")
    if len(present_cols) == len(col_map):
        out = rows[:, 1:]
    else:
        out = np.full((len(rows), len(col_map)), np.nan, dtype=np.float64)
        src_idx = 1
        for dst_idx, col in enumerate(col_map):
            if col is not None:
                out[:, dst_idx] = rows[:, src_idx]
                src_idx += 1
    return source[present_cols[0]], out.reshape(len(rows), len(signals), len(axes))


def lab_rotation(forward: str, up: str) -> np.ndarray:
    axes = dict(zip(("+X", "+Y", "+Z", "-X", "-Y", "-Z"), np.vstack((np.eye(3), -np.eye(3))), strict=True))
    if forward not in axes or up not in axes or forward[1] == up[1]:
        raise ValueError("forward_axis and up_axis must be distinct signed Cartesian axes")
    x, z = axes[forward], axes[up]
    return np.stack((x, np.cross(z, x), z))


def unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-6):
        raise ValueError("Coincident landmarks cannot define a segment frame")
    return v / length


def _anatomical_pelvis_frame(pelvis_markers: np.ndarray) -> np.ndarray:
    """Build an anatomical (+X anterior, +Y left, +Z superior) frame from (LASI, RASI, LPSI, RPSI)."""
    fwd = (pelvis_markers[0] + pelvis_markers[1]) - (pelvis_markers[2] + pelvis_markers[3])
    left = (pelvis_markers[0] + pelvis_markers[2]) - (pelvis_markers[1] + pelvis_markers[3])
    x = unit(fwd)
    z = unit(np.cross(x, left))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def estimate_static_pelvis_tilt_roll_deg(
    trial: str | Path, manifest: dict | None = None
) -> tuple[float, float]:
    """Return static standing pelvis anatomical (pitch_tilt_deg, roll_deg) relative to lab vertical."""
    trial = Path(trial)
    if manifest is None:
        manifest = json.loads((trial / "visual3d_manifest.json").read_text(encoding="utf-8-sig"))
    to_world = lab_rotation(manifest["forward_axis"], manifest["up_axis"])
    _, vals = read_table(trial / "static_all_targets.txt", PELVIS, ("X", "Y", "Z"), "TARGET", "ORIGINAL")
    p_static = np.nanmedian(vals @ to_world.T, axis=0)
    anat = _anatomical_pelvis_frame(p_static)
    horiz = segment_frame((p_static[0] + p_static[2]) - (p_static[1] + p_static[3]), np.array([0.0, 0.0, 1.0]))
    eul = Rotation.from_matrix(horiz.T @ anat).as_euler("yxz", degrees=True)
    return float(eul[0]), float(eul[1])


def segment_frame(left: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = unit(up)
    x = unit(np.cross(left, z))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _kabsch_batch(
    static: np.ndarray,
    motion: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if weights is None:
        reference = static - static.mean(axis=0)
        observed = motion - motion.mean(axis=-2, keepdims=True)
        u, s, vh = np.linalg.svd(observed.swapaxes(-1, -2) @ reference)
        if np.any(s[..., 1] < 1e-7):
            raise ValueError("A marker cluster is too close to collinear")
        u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
        rotation = u @ vh
        error = np.linalg.norm(observed - reference @ rotation.swapaxes(-1, -2), axis=-1)
        return rotation, np.sqrt(np.mean(error**2, axis=-1))
    w = np.asarray(weights, dtype=np.float64)
    w_sum = np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    w_norm = w / w_sum
    ref_mean = np.einsum("tm,mj->tj", w_norm, static)
    obs_mean = np.einsum("tm,tmj->tj", w_norm, motion)
    reference = static[None, :, :] - ref_mean[:, None, :]
    observed = motion - obs_mean[:, None, :]
    cov = np.einsum("tm,tmi,tmj->tij", w_norm, observed, reference)
    u, s, vh = np.linalg.svd(cov)
    if np.any(s[..., 1] < 1e-7):
        raise ValueError("A marker cluster is too close to collinear")
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    rotation = u @ vh
    pred = np.einsum("tij,tmj->tmi", rotation, reference)
    err2 = np.sum((observed - pred) ** 2, axis=-1)
    return rotation, np.sqrt(np.sum(w_norm * err2, axis=-1))


def _smooth_rms_weight(value: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(value, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _smooth_temporal(values: np.ndarray, radius: int) -> np.ndarray:
    """Symmetric Hann-window smoothing along axis 0 that preserves constant values (e.g. all-1.0)."""
    if radius <= 0 or len(values) < 3:
        return values.copy()
    r = min(radius, len(values) - 1)
    k = np.hanning(2 * r + 3)[1:-1]
    k /= k.sum()
    padded = np.pad(values, ((r, r),) + ((0, 0),) * (values.ndim - 1), mode="edge")
    out = np.zeros_like(values, dtype=np.float64)
    for offset, w in enumerate(k):
        out += w * padded[offset : offset + len(values)]
    return out


def _cluster_motion_robust(static: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit proper rotations from the standing marker cluster to each dynamic frame.

    Supports partial marker dropout and C1-continuous single-marker outlier downweighting
    via weighted leave-one-out Kabsch whenever at least 4 finite markers are available.
    Returns ``(rotations, rms, marker_weights)`` with ``marker_weights`` in ``[0, 1]``.
    """
    static_ok = np.isfinite(static).all(axis=-1)
    motion_ok = np.isfinite(motion).all(axis=-1) & static_ok[None, :]
    if np.any(motion_ok.sum(axis=-1) < 3):
        raise ValueError("Selected frames have fewer than 3 finite markers in a rigid cluster")

    def _solve_masked(mask_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if mask_2d.all():
            return _kabsch_batch(static, motion)
        rots = np.empty((len(motion), 3, 3), dtype=np.float64)
        errs = np.empty(len(motion), dtype=np.float64)
        patterns, inv = np.unique(mask_2d, axis=0, return_inverse=True)
        for pat_idx, mask in enumerate(patterns):
            frames = np.flatnonzero(inv == pat_idx)
            r_sub, e_sub = _kabsch_batch(static[mask], motion[frames][:, mask])
            rots[frames] = r_sub
            errs[frames] = e_sub
        return rots, errs

    rotations, rms = _solve_masked(motion_ok)

    # Drop a single persistently loose/misplaced marker across the whole clip if doing so
    # uniquely collapses median cluster RMS (e.g. a bumped foot marker like F18 Dev3_1 RMT1H).
    med_all = float(np.median(rms))
    if motion.shape[1] >= 4 and med_all > 0.006 and np.all(motion_ok.sum(axis=-1) >= 4):
        loo_meds = np.full(motion.shape[1], med_all, dtype=np.float64)
        for drop in range(motion.shape[1]):
            sub_ok = motion_ok.copy()
            sub_ok[:, drop] = False
            if np.any(sub_ok.sum(axis=-1) < 3):
                continue
            try:
                _, e_sub = _solve_masked(sub_ok)
            except ValueError:
                continue
            loo_meds[drop] = float(np.median(e_sub))
        order = np.argsort(loo_meds)
        best_drop = int(order[0])
        second_med = float(loo_meds[order[1]])
        if loo_meds[best_drop] < 0.004 and loo_meds[best_drop] < 0.35 * med_all and second_med > 0.50 * med_all:
            motion_ok = motion_ok.copy()
            motion_ok[:, best_drop] = False
            rotations, rms = _solve_masked(motion_ok)

    weights = motion_ok.astype(np.float64)
    suspect = np.flatnonzero((rms > 0.007) & (motion_ok.sum(axis=-1) >= 4))
    if len(suspect):
        # Require temporal rotation agreement (< 45 deg, trace > 1 + 2*cos(45 deg)) against the
        # nearest trusted neighbor so a 2-marker pair swap on a 4-marker cluster cannot masquerade
        # as a zero-RMS 180-deg-flipped 3-point triangle.
        min_trace = 1.0 + 2.0 * np.cos(np.deg2rad(45.0))
        trusted = rms <= 0.012
        runs = np.split(suspect, np.flatnonzero(np.diff(suspect) > 1) + 1)
        for run in runs:
            a, b = int(run[0]), int(run[-1])
            if a > 0 and trusted[a - 1]:
                order_run, ref_rot = run, rotations[a - 1].copy()
            elif b + 1 < len(motion) and trusted[b + 1]:
                order_run, ref_rot = run[::-1], rotations[b + 1].copy()
            else:
                order_run, ref_rot = run, None
            for fi in order_run:
                mask = motion_ok[fi]
                active = np.flatnonzero(mask)
                if len(active) == 4 and ref_rot is None:
                    continue
                e_all = float(rms[fi])
                e_loo = np.full(len(active), e_all, dtype=np.float64)
                for j, drop in enumerate(active):
                    sub = mask.copy()
                    sub[drop] = False
                    try:
                        r_sub, e_sub = _kabsch_batch(static[sub], motion[fi : fi + 1, sub])
                    except ValueError:
                        continue
                    if ref_rot is not None and float(np.trace(r_sub[0].T @ ref_rot)) < min_trace:
                        continue
                    e_loo[j] = float(e_sub[0])
                e_min = float(e_loo.min())
                if e_min >= 0.012:
                    continue
                excess = np.sqrt(np.maximum(0.0, e_all * e_all - e_loo * e_loo))
                drop_prob = (
                    (1.0 - _smooth_rms_weight(excess, 0.007, 0.015))
                    * _smooth_rms_weight(e_loo, 0.006, 0.012)
                    * _smooth_rms_weight(e_loo - e_min, 0.002, 0.006)
                )
                if np.any(drop_prob > 1e-6):
                    w_fi = weights[fi].copy()
                    w_fi[active] = 1.0 - drop_prob
                    try:
                        r_w, e_w = _kabsch_batch(static[mask], motion[fi : fi + 1, mask], w_fi[mask][None, :])
                    except ValueError:
                        continue
                    if ref_rot is not None and float(np.trace(r_w[0].T @ ref_rot)) < min_trace:
                        continue
                    rotations[fi] = r_w[0]
                    rms[fi] = float(e_w[0])
                    weights[fi] = w_fi
                    if rms[fi] <= 0.012:
                        ref_rot = rotations[fi].copy()
                        trusted[fi] = True

        # Temporally smooth downweighted marker weights so an outlier marker re-entering the
        # cluster cannot tilt the segment in 1-2 frames (preserving exact 0 for dropped/NaN markers).
        if np.any(weights[motion_ok] < 1.0 - 1e-6):
            w_smooth = np.minimum(weights, _smooth_temporal(weights, radius=4)) * motion_ok
            changed = np.flatnonzero(np.any(np.abs(w_smooth - weights) > 1e-4, axis=-1))
            for fi in changed:
                mask = motion_ok[fi]
                w_fi = w_smooth[fi, mask]
                if np.count_nonzero(w_fi > 1e-3) < 3:
                    continue
                try:
                    r_w, e_w = _kabsch_batch(static[mask], motion[fi : fi + 1, mask], w_fi[None, :])
                except ValueError:
                    continue
                rotations[fi] = r_w[0]
                rms[fi] = float(e_w[0])
                weights[fi] = w_smooth[fi]
    return rotations, rms, weights


def cluster_motion(static: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit proper rotations from the standing marker cluster to each dynamic frame."""
    rotations, rms, _ = _cluster_motion_robust(static, motion)
    return rotations, rms


def _predict_rigid_point(
    static_cluster: np.ndarray,
    dynamic_cluster: np.ndarray,
    marker_weights: np.ndarray,
    rotations: np.ndarray,
    static_point: np.ndarray,
) -> np.ndarray:
    """Predict a point rigidly attached to a marker cluster using per-frame marker weights."""
    w = np.asarray(marker_weights, dtype=np.float64)
    if np.all(w == 1.0):
        return dynamic_cluster.mean(axis=1) + np.einsum("tij,j->ti", rotations, static_point - static_cluster.mean(axis=0))
    w_norm = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    sta_clean = np.where(np.isfinite(static_cluster), static_cluster, 0.0)
    dyn_clean = np.where(np.isfinite(dynamic_cluster), dynamic_cluster, 0.0)
    sta_mean = np.einsum("tm,mj->tj", w_norm, sta_clean)
    dyn_mean = np.einsum("tm,tmj->tj", w_norm, dyn_clean)
    return dyn_mean + np.einsum("tij,tj->ti", rotations, static_point[None, :] - sta_mean)


def project_shod(
    root_pos: np.ndarray,
    root_body_quat: np.ndarray,
    reference: np.ndarray,
    foot_pos: np.ndarray,
    foot_rot: np.ndarray,
    subject_scale: SubjectScale | None = None,
    foot_weight: np.ndarray | None = None,
    *,
    trace: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Solve both locked-MTP foot poses together with a regularized pelvis translation."""
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=subject_scale)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    feet = [model.body(f"calcn_{side}").id for side in ("r", "l")]
    positions = np.empty_like(root_pos)
    joints = np.empty_like(reference)
    position_error = np.empty_like(foot_pos)
    rotation_error = np.empty(foot_pos.shape[:2])
    if trace is not None:
        tibiae = [model.body(f"tibia_{side}").id for side in ("r", "l")]
        n_frames = len(root_pos)
        tibia_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
        calcn_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
        nfev_arr = np.empty(n_frames, dtype=np.int32)
        retry_arr = np.zeros(n_frames, dtype=np.int32)
        retry_status0_arr = np.zeros(n_frames, dtype=bool)
        retry_safe_arr = np.zeros(n_frames, dtype=bool)
    prior = np.array([0.0, 0.0, 0.0 if subject_scale is not None else 0.045])
    lo = np.r_[[-0.045, -0.045, -0.04], info.q_lo]
    hi = np.r_[[0.045, 0.045, 0.06 if subject_scale is not None else 0.135], info.q_hi]
    previous = np.clip(np.r_[prior, reference[0]], lo, hi)
    margin = 0.01 * (hi - lo)
    if np.linalg.norm(previous) < 1e-6:
        # An all-neutral seed with knees at their limits gives TRF a near-zero initial trust region.
        previous = np.clip(previous, lo + margin, hi - margin)
    position_weight = np.array([2.0, 2.0, 6.0])
    pelvis_weight = np.array([1.0, 1.0, 1.0]) if subject_scale is not None else np.array([0.45, 0.45, 0.28])
    angle_weight = 0.025
    smooth_pelvis = np.array([0.25, 0.25, 0.25])
    smooth_angle = 0.005
    fw_all = np.ones((len(root_pos), 2), dtype=np.float64) if foot_weight is None else np.asarray(foot_weight, dtype=np.float64)
    basis = np.eye(len(info.indep_ids))
    dofs = model.jnt_dofadr[info.joint_ids]
    jacp, jacr = np.empty((3, model.nv)), np.empty((3, model.nv))

    def pose(x: np.ndarray, root: np.ndarray) -> None:
        data.qpos[:3] = root + x[:3]
        data.qpos[7:] = info.full_joint_pos(x[3:])[0]
        mujoco.mj_kinematics(model, data)

    def _smooth_q_weight(fw: np.ndarray, sa: float) -> float:
        # Damp changes in the shod joint correction (q - angles) during degraded-foot ramps so
        # returning foot constraints cannot snap hip/subtalar DoFs without lagging real swing motion.
        return float(sa + 0.80 * (1.0 - float(np.min(fw))))

    def residual(
        x: np.ndarray, root: np.ndarray, angles: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray,
        prev_x: np.ndarray | None, prev_angles: np.ndarray | None, fw: np.ndarray,
        aw: float = angle_weight, sa: float = smooth_angle,
    ) -> np.ndarray:
        pose(x, root)
        current_rot = data.xmat[feet].reshape(2, 3, 3)
        sq = _smooth_q_weight(fw, sa)
        smooth_p = (x[:3] - prev_x[:3]) * smooth_pelvis if prev_x is not None else np.zeros(3)
        smooth_q = (
            sq * ((x[3:] - angles) - (prev_x[3:] - prev_angles))
            if prev_x is not None and prev_angles is not None
            else np.zeros_like(x[3:])
        )
        return np.r_[
            ((data.xpos[feet] - target_pos) * position_weight * fw[:, None]).ravel(),
            (0.22 * fw[:, None, None] * (current_rot - target_rot)).ravel(),
            (x[:3] - prior) * pelvis_weight,
            aw * (x[3:] - angles),
            smooth_p,
            smooth_q,
        ]

    def jacobian(
        x: np.ndarray, root: np.ndarray, _angles: np.ndarray, _target_pos: np.ndarray, _target_rot: np.ndarray,
        prev_x: np.ndarray | None, _prev_angles: np.ndarray | None, fw: np.ndarray,
        aw: float = angle_weight, sa: float = smooth_angle,
    ) -> np.ndarray:
        pose(x, root)
        mujoco.mj_comPos(model, data)
        # Map the MuJoCo Jacobians through the same knee couplers used for the pose.
        _, joint_rates = info.full_joint_pos(np.broadcast_to(x[3:], basis.shape), basis)
        nq = len(basis)
        jac = np.zeros((30 + 2 * nq, len(x)))
        for side, foot in enumerate(feet):
            w_s = fw[side]
            mujoco.mj_jacBody(model, data, jacp, jacr, int(foot))
            rows = slice(side * 3, (side + 1) * 3)
            jac[rows, :3] = np.diag(position_weight * w_s)
            jac[rows, 3:] = (position_weight * w_s)[:, None] * (jacp[:, dofs] @ joint_rates.T)
            omega = jacr[:, dofs] @ joint_rates.T
            axes = data.xmat[foot].reshape(3, 3).T
            d_rot = np.cross(omega.T[:, None, :], axes[None, :, :]).transpose(2, 1, 0)
            jac[6 + side * 9:15 + side * 9, 3:] = (0.22 * w_s) * d_rot.reshape(9, -1)
        jac[24:27, :3] = np.diag(pelvis_weight)
        jac[27:27 + nq, 3:] = aw * basis
        if prev_x is not None:
            jac[27 + nq:30 + nq, :3] = np.diag(smooth_pelvis)
            jac[30 + nq:, 3:] = _smooth_q_weight(fw, sa) * basis
        return jac

    retries = 0
    prev_ref: np.ndarray | None = None
    for i, (root, quat, angles, target_pos, target_rot, fw) in enumerate(
        zip(root_pos, root_body_quat, reference, foot_pos, foot_rot, fw_all, strict=True)
    ):
        data.qpos[3:7] = quat
        prev_x = previous if i > 0 else None
        args = (root, angles, target_pos, target_rot, prev_x, prev_ref, fw, angle_weight, smooth_angle)
        seed = np.clip(previous, lo + 1e-4, hi - 1e-4)
        result = least_squares(residual, seed, jac=jacobian, args=args, bounds=(lo, hi), ftol=1e-5, max_nfev=55)
        frame_nfev = int(result.nfev) if trace is not None else 0
        if result.status == 0:
            retries += 1
            restart = np.clip(np.r_[prior, angles], lo + margin, hi - margin)
            if np.linalg.norm(residual(result.x, *args)) <= np.linalg.norm(residual(restart, *args)):
                restart = result.x
            result = least_squares(residual, restart, jac=jacobian, args=args, bounds=(lo, hi), ftol=1e-5, max_nfev=300)
            if trace is not None:
                retry_arr[i] += 1
                retry_status0_arr[i] = True
                frame_nfev += int(result.nfev)
        # Surgically re-solve only if TRF drifts onto a joint-bound branch far from mocap or snaps > 8 deg/frame.
        q_res = result.x[3:]
        at_bound = bool(np.any((q_res <= info.q_lo + 1e-3) | (q_res >= info.q_hi - 1e-3)))
        jump_rad = float(np.max(np.abs(q_res - previous[3:]))) if i > 0 else 0.0
        if (at_bound and float(np.max(np.abs(q_res - angles))) > 0.22) or jump_rad > 0.12:
            retries += 1
            args_safe = (root, angles, target_pos, target_rot, prev_x, prev_ref, fw, 0.08, 0.04)
            seed_safe = np.clip(np.r_[previous[:3], angles], lo + 1e-3, hi - 1e-3)
            res_safe = least_squares(
                residual, seed_safe, jac=jacobian, args=args_safe, bounds=(lo, hi), ftol=1e-5, max_nfev=120
            )
            if trace is not None:
                retry_arr[i] += 1
                retry_safe_arr[i] = True
                frame_nfev += int(res_safe.nfev)
            if res_safe.success:
                result = res_safe
        if not result.success:
            raise RuntimeError(f"Shod pose fit failed at clip frame {i}: {result.message}")
        previous = result.x
        prev_ref = angles
        pose(previous, root)
        positions[i] = data.qpos[:3]
        joints[i] = previous[3:]
        position_error[i] = data.xpos[feet] - target_pos
        delta = data.xmat[feet].reshape(2, 3, 3).swapaxes(-1, -2) @ target_rot
        rotation_error[i] = np.rad2deg(Rotation.from_matrix(delta).magnitude())
        if trace is not None:
            nfev_arr[i] = frame_nfev
            tibia_xmat[i] = data.xmat[tibiae].reshape(2, 3, 3)
            calcn_xmat[i] = data.xmat[feet].reshape(2, 3, 3)

    quality = {
        "solver_retries": retries,
        "position_p95_absolute_error_mm": (1000 * np.percentile(np.abs(position_error), 95, axis=0)).tolist(),
        "position_max_absolute_error_mm": (1000 * np.max(np.abs(position_error), axis=0)).tolist(),
        "rotation_p95_error_deg": np.percentile(rotation_error, 95, axis=0).tolist(),
        "pelvis_translation_delta_m_p05_p50_p95": np.percentile(positions - root_pos, [5, 50, 95], axis=0).tolist(),
        "joint_limit_fraction": dict(zip(info.indep_names, np.mean(
            (joints <= info.q_lo + 0.001) | (joints >= info.q_hi - 0.001), axis=0
        ).tolist(), strict=True)),
    }
    if trace is not None:
        trace.update(
            indep_names=list(info.indep_names),
            q_lo=info.q_lo.copy(),
            q_hi=info.q_hi.copy(),
            joint_pos=joints.copy(),
            joint_at_limit=((joints <= info.q_lo + 0.001) | (joints >= info.q_hi - 0.001)),
            nfev=nfev_arr,
            retries=retry_arr,
            retry_status0=retry_status0_arr,
            retry_safe=retry_safe_arr,
            position_error_m=position_error.copy(),
            rotation_error_deg=rotation_error.copy(),
            tibia_xmat=tibia_xmat,
            calcn_xmat=calcn_xmat,
            foot_weight=fw_all.copy(),
        )
    return positions, joints, info.indep_names, quality


def _extract_mtp_angles_from_toe_markers(
    trial: Path,
    window: slice,
    to_world: np.ndarray,
    static_feet: list[np.ndarray],
    dynamic_feet: list[np.ndarray],
    foot_weights: list[np.ndarray],
    foot_rotations: list[np.ndarray],
    toe_rest_deg: tuple[float, float],
    fps: float = 200.0,
) -> np.ndarray | None:
    """Estimate bilateral signed MTP dorsiflexion angles (rad) from RTOE/LTOE markers relative to static standing."""
    toe_labels = ("RTOE", "LTOE")
    try:
        _, s_toe = read_table(
            trial / "static_all_targets.txt", toe_labels, ("X", "Y", "Z"), "TARGET", "ORIGINAL", allow_missing=True
        )
        _, d_toe = read_table(
            trial / "motion_processed_targets.txt",
            toe_labels,
            ("X", "Y", "Z"),
            "TARGET",
            "PROCESSED",
            allow_missing=True,
        )
    except ValueError:
        return None
    s_toe_w = s_toe @ to_world.T  # (S, 2, 3)
    s_toe = np.array([
        np.nanmedian(s_toe_w[:, i], axis=0) if np.isfinite(s_toe_w[:, i]).any() else np.full(3, np.nan)
        for i in range(2)
    ])  # (2, 3)
    d_toe = d_toe[window] @ to_world.T  # (T, 2, 3)
    if not np.isfinite(s_toe).any():
        return None

    n_frames = len(d_toe)
    lo_rad, hi_rad = float(np.deg2rad(-55.0)), float(np.deg2rad(5.0))
    rel_sides: list[np.ndarray | None] = [None, None]
    for side_i in range(2):
        if not np.isfinite(s_toe[side_i]).all() or not np.isfinite(d_toe[:, side_i]).any():
            continue
        # FOOT order: (CAL1, CAL2, CAL3, MT1H, MT5H) -> heel_mid = mean(CAL2, CAL3), ball = mean(MT1H, MT5H).
        sf = static_feet[side_i]
        heel_s = 0.5 * (sf[1] + sf[2])
        ball_s = 0.5 * (sf[3] + sf[4])
        # Lateral->medial axis on right foot (+Y left); medial->lateral on left foot (+Y left) so
        # cross(vr, vt) . ax < 0 matches toe-up dorsiflexion (negative mtp_angle in MS-Human-700).
        ax_s = (sf[3] - sf[4]) if side_i == 0 else (sf[4] - sf[3])
        ax_norm = float(np.linalg.norm(ax_s))
        if ax_norm < 1e-6:
            return None
        ax_s = ax_s / ax_norm

        def _signed_angle(vr: np.ndarray, vt: np.ndarray, ax: np.ndarray) -> np.ndarray:
            vr_p = vr - np.sum(vr * ax, axis=-1, keepdims=True) * ax
            vt_p = vt - np.sum(vt * ax, axis=-1, keepdims=True) * ax
            vr_n = np.linalg.norm(vr_p, axis=-1, keepdims=True)
            vt_n = np.linalg.norm(vt_p, axis=-1, keepdims=True)
            vr_u = vr_p / np.maximum(vr_n, 1e-8)
            vt_u = vt_p / np.maximum(vt_n, 1e-8)
            return np.arctan2(np.sum(np.cross(vr_u, vt_u) * ax, axis=-1), np.sum(vr_u * vt_u, axis=-1))

        ang_static = float(_signed_angle(ball_s - heel_s, s_toe[side_i] - ball_s, ax_s))
        rot = foot_rotations[side_i]
        heel_d = _predict_rigid_point(sf, dynamic_feet[side_i], foot_weights[side_i], rot, heel_s)
        ball_d = _predict_rigid_point(sf, dynamic_feet[side_i], foot_weights[side_i], rot, ball_s)
        ax_d = np.einsum("tij,j->ti", rot, ax_s)
        ang_dyn = _signed_angle(ball_d - heel_d, d_toe[:, side_i] - ball_d, ax_d)
        rel = ang_dyn - ang_static
        valid = np.isfinite(rel)
        if not np.any(valid):
            continue
        if not np.all(valid):
            idx = np.arange(n_frames)
            rel = np.interp(idx, idx[valid], rel[valid])
        rel_sides[side_i] = _smooth_temporal(rel, radius=2)

    # If exactly one side's toe marker is missing (e.g., F08 Dev3 missing RTOE), mirror the
    # contralateral relative MTP waveform at the foot-pitch half-stride phase shift rather than
    # falling back to a flat static rest angle that introduces a large L/R asymmetry.
    if (rel_sides[0] is None) != (rel_sides[1] is None):
        src = 0 if rel_sides[0] is not None else 1
        dst = 1 - src
        rel_src = rel_sides[src]
        assert rel_src is not None
        min_lag = max(1, int(round(0.20 * fps)))
        max_lag = min(n_frames // 2, int(round(0.55 * fps)))
        best_lag = 0
        best_corr = -1.0
        if max_lag >= min_lag and n_frames >= 2 * min_lag:
            p_dst = foot_rotations[dst][:, 2, 0] - float(np.mean(foot_rotations[dst][:, 2, 0]))
            p_src = foot_rotations[src][:, 2, 0] - float(np.mean(foot_rotations[src][:, 2, 0]))
            for lag in range(min_lag, max_lag + 1):
                a, b = p_dst[:-lag], p_src[lag:]
                denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
                if denom < 1e-8:
                    continue
                corr = float(np.dot(a, b) / denom)
                if corr > best_corr:
                    best_corr = corr
                    best_lag = lag
        if best_lag > 0 and best_corr > 0.2:
            split = n_frames - best_lag
            mir = np.empty(n_frames, dtype=np.float64)
            mir[:split] = rel_src[best_lag:]
            mir[split:] = rel_src[split - best_lag : n_frames - best_lag]
            fade = min(15, split - best_lag)
            if fade > 1:
                w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade)))
                s0 = split - fade
                mir[s0:split] = (1.0 - w) * rel_src[s0 + best_lag : split + best_lag] + w * rel_src[s0 - best_lag : split - best_lag]
            rel_sides[dst] = mir
        else:
            rel_sides[dst] = rel_src.copy()

    out = np.empty((n_frames, 2), dtype=np.float64)
    for side_i in range(2):
        rest_rad = float(np.clip(np.deg2rad(float(toe_rest_deg[side_i])), lo_rad, hi_rad))
        if rel_sides[side_i] is None:
            out[:, side_i] = rest_rad
        else:
            out[:, side_i] = np.clip(np.deg2rad(float(toe_rest_deg[side_i])) + rel_sides[side_i], lo_rad, hi_rad)
    return out


_STATIC_EQ_KERNEL = None
_STATIC_EQ_CACHE: dict[tuple, float] = {}


def _get_static_eq_kernel():
    """Lazily compile a 1-frame CPU Pasternak + Hyperfoam solver for standing shoe equilibrium."""
    global _STATIC_EQ_KERNEL
    if _STATIC_EQ_KERNEL is not None:
        return _STATIC_EQ_KERNEL
    import warp as wp
    from digital_shoe.column_bed import _column_forces
    from digital_shoe.contact import column_balance_pressures, pasternak_coupling
    from digital_shoe.runtime import FoundationParams, _hyperfoam_pressure, material_shear_modulus

    globals().update(wp=wp, FoundationParams=FoundationParams)

    @wp.kernel
    def _solve_static_eq_cpu(
        n_cols: int,
        rest_len: wp.array[wp.float32],
        area: wp.array[wp.float32],
        neighbors: wp.array2d[wp.int32],
        order: wp.array[wp.int32],
        color_split: int,
        connection: wp.array[wp.int32],
        top_gap: wp.array[wp.float32],
        clearance: wp.array[wp.float32],
        params: wp.array[FoundationParams],
        top_buf: wp.array[wp.float32],
        bot_buf: wp.array[wp.float32],
        sup_buf: wp.array[wp.int32],
        out_fn: wp.array[wp.float32],
    ):
        p = params[0]
        shear = p.shear_fraction * material_shear_modulus(p)
        any_landed = int(0)
        for c in range(n_cols):
            top_buf[c] = 0.0
            bot_buf[c] = 0.0
            sup_buf[c] = 0
            out_fn[c] = 0.0
            if clearance[c] <= 0.0:
                any_landed = 1
        if any_landed == 0:
            return
        for _sweep in range(200):
            changed = int(0)
            for half in range(2):
                start = 0 if half == 0 else color_split
                end = color_split if half == 0 else n_cols
                for slot in range(start, end):
                    col = order[slot]
                    t_c = rest_len[col]
                    top = top_buf[col]
                    bot = bot_buf[col]
                    k_sum = float(0.0)
                    t_pull = float(0.0)
                    b_pull = float(0.0)
                    for side_i in range(4):
                        j = neighbors[col, side_i]
                        if j >= 0:
                            k = pasternak_coupling(t_c, rest_len[j], shear)
                            k_sum += k
                            t_pull += k * (top - top_buf[j])
                            b_pull += k * (bot - bot_buf[j])
                    comp = top - bot
                    peq = _hyperfoam_pressure(comp / t_c, p)
                    peq_a = _hyperfoam_pressure((comp + 1.0e-3 * t_c) / t_c, p)
                    t_new, b_new, state = column_balance_pressures(
                        top, bot, connection[col], -top_gap[col], clearance[col],
                        0.95 * t_c, k_sum, t_pull, b_pull, t_c,
                        0.0, 0.0, area[col], peq, peq_a, 1.0,
                    )
                    if wp.abs(t_new - top) > 1.0e-6 * t_c or wp.abs(b_new - bot) > 1.0e-6 * t_c:
                        changed = 1
                    top_buf[col] = t_new
                    bot_buf[col] = b_new
                    sup_buf[col] = state
            if changed == 0:
                break
        for col in range(n_cols):
            t_c = rest_len[col]
            top = top_buf[col]
            bot = bot_buf[col]
            comp = wp.max(top - bot, 0.0)
            peq = _hyperfoam_pressure(comp / t_c, p)
            on_top = float(0.0)
            on_bot = float(0.0)
            for side_i in range(4):
                j = neighbors[col, side_i]
                if j >= 0:
                    k = pasternak_coupling(t_c, rest_len[j], shear)
                    on_top += k * (top - top_buf[j])
                    on_bot += k * (bot - bot_buf[j])
            _, reaction = _column_forces(wp.max(area[col] * peq, 0.0), on_top, on_bot, comp, 0.0, 0.0, sup_buf[col])
            out_fn[col] = wp.max(reaction, 0.0)

    _STATIC_EQ_KERNEL = _solve_static_eq_cpu
    return _STATIC_EQ_KERNEL


def _shoe_static_equilibrium_pitch_rad(
    shoe,
    shoe_artifact: Path,
    side: str,
    anchors: np.ndarray,
    rest_calcn_pos: np.ndarray,
    rest_ankle_pos: np.ndarray,
    rest_calcn_rot: np.ndarray,
    model: mujoco.MjModel,
    neutral_data: mujoco.MjData,
    mount: tuple[float, ...],
    plantar_mesh: Path | None = None,
    toe_rest_deg: float = 0.0,
) -> float:
    """Sagittal calcn pitch (rad, + = toes-down) at loaded quiet-standing equilibrium (0.5 BW, CoP 46 mm anterior to ankle)."""
    s_foot = foot_scale_from_model(model, side)
    target_fz = 0.5 * float(model.body_mass.sum()) * 9.81
    target_cop_x = float(rest_ankle_pos[0] - rest_calcn_pos[0]) + 0.046 * s_foot
    pm_key = str(Path(plantar_mesh).resolve()) if plantar_mesh is not None else None
    cache_key = (
        str(Path(shoe_artifact).resolve()),
        side,
        round(s_foot, 5),
        round(target_fz, 2),
        round(target_cop_x, 5),
        tuple(round(float(x), 6) for x in mount),
        pm_key,
        round(float(toe_rest_deg), 3),
    )
    if cache_key in _STATIC_EQ_CACHE:
        return _STATIC_EQ_CACHE[cache_key]

    import warp as wp
    from digital_shoe.column_bed import (
        PLANTAR_RAY_MAX_GAP_M,
        TOP_BONDED,
        TOP_FREE,
        TOP_PRESSED,
        _raycast_plantar,
        column_colors,
    )
    from digital_shoe.runtime import FoundationConfig, FoundationParams, set_material_block

    wp.init()
    bed = shoe.column_bed
    n = len(anchors)
    if plantar_mesh is not None and Path(plantar_mesh).is_file():
        import trimesh
        from muscle_supermimic.tasks.tracking.mdp.shoe_contact import _moving_plantar_rays, _ToeSurface

        with np.load(plantar_mesh, allow_pickle=False) as pm:
            verts = pm["vertices_m"] * s_foot if abs(s_foot - 1.0) >= 1e-3 else pm["vertices_m"]
            faces = pm["triangles"]
            up = np.asarray(pm["axis_local"], dtype=np.float64)
        toe_joint = model.joint(f"mtp_angle_{side}").id
        heel_body = model.body(f"calcn_{side}").id
        heel_basis = neutral_data.xmat[heel_body].reshape(3, 3)
        pivot = (neutral_data.xanchor[toe_joint] - neutral_data.xpos[heel_body]) @ heel_basis
        axis = neutral_data.xaxis[toe_joint] @ heel_basis
        normal = np.cross(axis, up)
        heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, -normal, pivot)
        toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, normal, pivot)
        hv32 = np.ascontiguousarray(heel_v, dtype=np.float32)
        tv32 = np.ascontiguousarray(toe_v, dtype=np.float32)
        h_mesh = wp.Mesh(points=wp.array(hv32, dtype=wp.vec3, device="cpu"), indices=wp.array(heel_f.astype(np.int32).ravel(), device="cpu"))
        t_mesh = wp.Mesh(points=wp.array(tv32, dtype=wp.vec3, device="cpu"), indices=wp.array(toe_f.astype(np.int32).ravel(), device="cpu"))
        h_ctr = 0.5 * (hv32.max(0) + hv32.min(0))
        h_rad = float(np.linalg.norm(hv32 - h_ctr, axis=1).max() + 0.001)
        anc_wp = wp.array(anchors.astype(np.float32), dtype=wp.vec3, device="cpu")
        rl_wp = wp.array(bed.rest_length_m.astype(np.float32), device="cpu")
        h_conn = wp.empty(n, dtype=wp.int32, device="cpu")
        h_gap = wp.empty(n, dtype=wp.float32, device="cpu")
        wp.launch(_raycast_plantar, n, inputs=[h_mesh.id, wp.vec3(*h_ctr), h_rad, wp.vec3(*up), anc_wp, rl_wp], outputs=[h_conn, h_gap], device="cpu")
        t_ctr = 0.5 * (tv32.max(0) + tv32.min(0))
        t_rad = float(np.linalg.norm(tv32 - t_ctr, axis=1).max() + 0.001)
        mtp = _ToeSurface()
        mtp.mesh = t_mesh.id
        mtp.center = wp.vec3(*t_ctr)
        mtp.radius = t_rad
        mtp.pivot = wp.vec3(*pivot)
        mtp.axis = wp.vec3(*axis)
        mtp.qadr = 0
        mtp.q0 = 0.0
        mtp.cutoff = float(PLANTAR_RAY_MAX_GAP_M)
        mtp.free = int(TOP_FREE)
        mtp.pressed = int(TOP_PRESSED)
        q_arr = wp.array(np.array([[np.deg2rad(toe_rest_deg)]], dtype=np.float32), device="cpu")
        env_wp = wp.array(np.array([0], dtype=np.int32), device="cpu")
        c_out = wp.empty(n, dtype=wp.int32, device="cpu")
        g_out = wp.empty(n, dtype=wp.float32, device="cpu")
        ot_out = wp.empty(n, dtype=wp.bool, device="cpu")
        wp.launch(_moving_plantar_rays, (1, n), inputs=[env_wp, mtp, q_arr, wp.vec3(*up), n, anc_wp, rl_wp, h_conn, h_gap], outputs=[c_out, g_out, ot_out], device="cpu")
        conn_np = c_out.numpy()
        gap_np = np.where(conn_np == int(TOP_PRESSED), g_out.numpy(), 0.0).astype(np.float32)
    else:
        conn_np = np.where(bed.top_bonded, int(TOP_BONDED), int(TOP_FREE)).astype(np.int32)
        gap_np = np.zeros(n, dtype=np.float32)

    kernel = _get_static_eq_kernel()
    color = column_colors(bed.neighbors)
    order = np.argsort(color, kind="stable").astype(np.int32)
    split = int(np.count_nonzero(color == 0))
    fcfg = FoundationConfig(ground_height_m=0.0, mu=0.8, normal_damping=0.0)
    fp = FoundationParams()
    set_material_block(fp, shoe.material)
    fp.inv_h2 = 1.0 / float(bed.spacing_m) ** 2
    fp.stretch_floor = fcfg.stretch_floor
    fp.normal_damping = 0.0
    fp.mu = 0.8

    rl_wp = wp.array(bed.rest_length_m.astype(np.float32), device="cpu")
    ar_wp = wp.array(np.broadcast_to(bed.area_m2, (n,)).astype(np.float32).copy(), device="cpu")
    nb_wp = wp.array(np.asarray(bed.neighbors, dtype=np.int32), device="cpu")
    ord_wp = wp.array(order, device="cpu")
    conn_wp = wp.array(conn_np, device="cpu")
    gap_wp = wp.array(gap_np, device="cpu")
    params_wp = wp.array([fp], dtype=FoundationParams, device="cpu")
    top_b = wp.zeros(n, dtype=wp.float32, device="cpu")
    bot_b = wp.zeros(n, dtype=wp.float32, device="cpu")
    sup_b = wp.zeros(n, dtype=wp.int32, device="cpu")
    out_fn = wp.zeros(n, dtype=wp.float32, device="cpu")
    pts0 = anchors @ rest_calcn_rot.T
    z_init = float(-pts0[:, 2].min() - 0.005)

    def _obj(x: np.ndarray) -> float:
        z_m, p_deg = float(x[0]), float(x[1])
        th = np.deg2rad(p_deg)
        c, s = float(np.cos(th)), float(np.sin(th))
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        pw = pts0 @ rot.T
        clr_wp = wp.array((z_m + pw[:, 2]).astype(np.float32), device="cpu")
        wp.launch(
            kernel, 1,
            inputs=[n, rl_wp, ar_wp, nb_wp, ord_wp, split, conn_wp, gap_wp, clr_wp, params_wp, top_b, bot_b, sup_b, out_fn],
            device="cpu",
        )
        fn = out_fn.numpy()
        fz = float(fn.sum())
        if fz < 1.0:
            return 1.0e6 + (z_m - z_init) ** 2 * 1.0e4
        cop_x = float((fn * pw[:, 0]).sum() / fz)
        return ((fz - target_fz) / 20.0) ** 2 + ((cop_x - target_cop_x) / 0.002) ** 2

    res = minimize(_obj, x0=np.array([z_init, 1.5]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4})
    pitch_rad = float(np.deg2rad(float(res.x[1])))
    _STATIC_EQ_CACHE[cache_key] = pitch_rad
    return pitch_rad


def _shoe_static_level_pitch_rad(
    anchors: np.ndarray, top_bonded: np.ndarray, rest_rot: np.ndarray
) -> float:
    """Sagittal pitch (rad, + = toes-down around +Y left) resting the shoe outsole flat on z = 0."""
    pts = anchors[top_bonded] @ rest_rot.T if np.any(top_bonded) else anchors @ rest_rot.T
    if len(pts) < 4:
        return 0.0
    x, z = pts[:, 0], pts[:, 2]
    xmin, xmax = float(x.min()), float(x.max())
    length = xmax - xmin
    if length < 1e-4:
        return 0.0
    hull = ConvexHull(np.column_stack((x, z)))
    verts = hull.vertices
    for k in range(len(verts)):
        p0, p1 = pts[verts[k]], pts[verts[(k + 1) % len(verts)]]
        if p0[0] > p1[0]:
            p0, p1 = p1, p0
        dx = float(p1[0] - p0[0])
        if dx < 0.15 * length:
            continue
        slope = float(p1[2] - p0[2]) / dx
        if float(np.min(z - (p0[2] + slope * (x - p0[0])))) >= -1e-4:
            s0 = (float(p0[0]) - xmin) / length
            s1 = (float(p1[0]) - xmin) / length
            if s0 <= 0.45 and s1 >= 0.50:
                return float(np.arctan(slope))
    return 0.0


def _static_foot_frame_and_sole_z(
    static_foot: np.ndarray,
    static_ankle: np.ndarray,
    shoe_artifact: Path,
    side: str,
    model: mujoco.MjModel,
    rest_calcn_pos: np.ndarray,
    rest_ankle_pos: np.ndarray,
    rest_calcn_rot: np.ndarray,
    shoe_mount: tuple[float, ...] | None = None,
    *,
    neutral_data: mujoco.MjData | None = None,
    plantar_mesh: Path | None = None,
    toe_rest_deg: float = 0.0,
    trace: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute leveled standing foot frame, mounted anchors, static calcn pos, sole_z, and level pitch [deg]."""
    up = np.array([0.0, 0.0, 1.0])
    heel = static_foot[LOWER_HEEL].mean(axis=0)
    foot_forward = static_foot[3:].mean(axis=0) - heel
    foot_frame = segment_frame(np.cross(up, foot_forward), up)
    if trace is not None:
        trace["foot_frame_unleveled"] = foot_frame.copy()
    shoe = scale_shoe_footprint(load_foot_shoe(shoe_artifact, side), foot_scale_from_model(model, side))
    mount = (0.0,) * 6 if shoe_mount is None else shoe_mount
    anchors = mounted_anchors(shoe, side, mount[:3], *mount[3:], model=model)
    # In static standing on a flat floor, solve loaded half-BW equilibrium pitch (accounting for
    # plantar gaps and heel vs forefoot foam compression); fall back to lower-hull slope for mock shoes.
    if (
        neutral_data is not None
        and hasattr(shoe, "material")
        and hasattr(shoe.column_bed, "neighbors")
        and hasattr(shoe.column_bed, "area_m2")
    ):
        level_pitch = _shoe_static_equilibrium_pitch_rad(
            shoe, shoe_artifact, side, anchors, rest_calcn_pos, rest_ankle_pos, rest_calcn_rot,
            model, neutral_data, mount, plantar_mesh=plantar_mesh, toe_rest_deg=toe_rest_deg,
        )
    else:
        level_pitch = _shoe_static_level_pitch_rad(anchors, shoe.column_bed.top_bonded, rest_calcn_rot)
    if trace is not None:
        hull_pitch = _shoe_static_level_pitch_rad(anchors, shoe.column_bed.top_bonded, rest_calcn_rot)
        trace["hull_pitch_deg"] = float(np.rad2deg(hull_pitch))
        trace["level_pitch_deg"] = float(np.rad2deg(level_pitch))
    c, s = float(np.cos(level_pitch)), float(np.sin(level_pitch))
    foot_frame = foot_frame @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    static_rotation = foot_frame @ rest_calcn_rot
    static_calcn = static_ankle + foot_frame @ (rest_calcn_pos - rest_ankle_pos)
    sole_z = float((anchors @ static_rotation.T)[:, 2].min() + static_calcn[2])
    return foot_frame, anchors, static_calcn, sole_z, float(np.rad2deg(level_pitch))


def estimate_static_shod_ground_offset_m(
    trial: str | Path,
    shoe_artifacts: tuple[Path, Path],
    subject_scale: SubjectScale | str | Path | None = None,
    *,
    shoe_mounts: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    manifest: dict | None = None,
    plantar_meshes: tuple[Path, Path] | None = None,
    shoe_toe_rest_deg: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return standing shod sole_z (right, left) in lab metres for subject-level consensus datum."""
    trial = Path(trial)
    if manifest is None:
        manifest = json.loads((trial / "visual3d_manifest.json").read_text(encoding="utf-8-sig"))
    to_world = lab_rotation(manifest["forward_axis"], manifest["up_axis"])
    foot_names = tuple(side + label for side in SIDES for label in FOOT)
    _, fvals = read_table(trial / "static_all_targets.txt", foot_names, ("X", "Y", "Z"), "TARGET", "ORIGINAL")
    _, avals = read_table(
        trial / "static_joint_centers.txt", ("RANKLE", "LANKLE"), ("X", "Y", "Z"), "LINK_MODEL_BASED", "ORIGINAL"
    )
    static_feet = np.nanmedian(fvals @ to_world.T, axis=0).reshape(2, len(FOOT), 3)
    static_ankles = np.median(avals @ to_world.T, axis=0)
    resolved_scale = (
        estimate_subject_scale(trial, manifest)
        if isinstance(subject_scale, str) and subject_scale.lower() == "auto"
        else resolve_subject_scale(subject_scale)
    )
    model = mshuman700.compiled_model(locomotion=True, subject_scale=resolved_scale)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    data.qpos[7:] = info.full_joint_pos(model.qpos0[model.jnt_qposadr[info.indep_ids]])[0]
    mujoco.mj_kinematics(model, data)
    soles = []
    for i, side in enumerate(("r", "l")):
        calcn_id = model.body(f"calcn_{side}").id
        talus_id = model.body(f"talus_{side}").id
        _, _, _, sole_z, _ = _static_foot_frame_and_sole_z(
            static_feet[i],
            static_ankles[i],
            shoe_artifacts[i],
            side,
            model,
            data.xpos[calcn_id],
            data.xpos[talus_id],
            data.xmat[calcn_id].reshape(3, 3),
            None if shoe_mounts is None else shoe_mounts[i],
            neutral_data=data,
            plantar_mesh=None if plantar_meshes is None else plantar_meshes[i],
            toe_rest_deg=0.0 if shoe_toe_rest_deg is None else float(shoe_toe_rest_deg[i]),
        )
        soles.append(sole_z)
    return float(soles[0]), float(soles[1])


def _estimate_functional_knee_axis(
    hip_knee_ankle_side: np.ndarray,
    thigh_rot: np.ndarray,
    shank_rot: np.ndarray,
    thigh_rms: np.ndarray,
    shank_rms: np.ndarray,
    static_femur_up: np.ndarray,
    static_shank_up: np.ndarray,
    anat_femur_left: np.ndarray,
    anat_shank_left: np.ndarray,
    *,
    min_flex_deg: float = 35.0,
    min_frames: int = 10,
    min_concentration: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Estimate the functional knee flexion hinge axis (+Y left) in static thigh and shank frames.

    Falls back to anatomical epicondyle/malleolus axes on static or low-flexion clips.
    """
    u_th = unit(hip_knee_ankle_side[:, 0] - hip_knee_ankle_side[:, 1])
    u_sh = unit(hip_knee_ankle_side[:, 1] - hip_knee_ankle_side[:, 2])
    cr = np.cross(u_sh, u_th)
    sin_k = np.linalg.norm(cr, axis=-1)
    cos_k = np.sum(u_th * u_sh, axis=-1)
    knee_deg = np.rad2deg(np.arctan2(sin_k, cos_k))
    w_th = _smooth_rms_weight(thigh_rms, 0.008, 0.016)
    w_sh = _smooth_rms_weight(shank_rms, 0.008, 0.016)
    valid = (knee_deg >= min_flex_deg) & (w_th > 0.8) & (w_sh > 0.8) & np.isfinite(sin_k) & (sin_k > 1e-6)
    n_valid = int(np.sum(valid))
    if n_valid < min_frames:
        return anat_femur_left, anat_shank_left, False, n_valid

    n_dyn = cr[valid] / sin_k[valid, None]
    n_th = np.einsum("tji,tj->ti", thigh_rot[valid], n_dyn)
    n_sh = np.einsum("tji,tj->ti", shank_rot[valid], n_dyn)
    w = sin_k[valid] * w_th[valid] * w_sh[valid]
    w_sum = float(np.sum(w))
    v_th = np.sum(w[:, None] * n_th, axis=0)
    v_sh = np.sum(w[:, None] * n_sh, axis=0)
    norm_th = float(np.linalg.norm(v_th))
    norm_sh = float(np.linalg.norm(v_sh))
    if norm_th / max(w_sum, 1e-12) < min_concentration or norm_sh / max(w_sum, 1e-12) < min_concentration:
        return anat_femur_left, anat_shank_left, False, n_valid

    ax_th = v_th / norm_th
    ax_sh = v_sh / norm_sh
    if float(np.dot(ax_th, anat_femur_left)) < 0.0:
        ax_th = -ax_th
    if float(np.dot(ax_sh, anat_shank_left)) < 0.0:
        ax_sh = -ax_sh
    if abs(float(np.dot(ax_th, unit(static_femur_up)))) > 0.7 or abs(float(np.dot(ax_sh, unit(static_shank_up)))) > 0.7:
        return anat_femur_left, anat_shank_left, False, n_valid
    return ax_th, ax_sh, True, n_valid


def import_clip(
    trial: Path, output: Path | None, start: int, frames: int | None, speed: float | None,
    shoe_artifacts: tuple[Path, Path] | None = None, shoe_height_offset: float = 0.0,
    zero_slip: bool = False, subject_scale: SubjectScale | str | Path | None = None,
    *, shoe_mounts: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    shoe_toe_rest_deg: tuple[float, float] | None = None,
    pelvis_neutral_tilt_roll_deg: tuple[float, float] | None = None,
    shod_ground_offset_m: float | None = None,
    plantar_meshes: tuple[Path, Path] | None = None,
    stage_trace: dict | None = None,
) -> dict:
    if not np.isfinite(shoe_height_offset) or (shoe_artifacts is None and shoe_height_offset != 0.0):
        raise ValueError("A finite shoe height offset requires both shoe artifacts")
    if shod_ground_offset_m is not None and (shoe_artifacts is None or not np.isfinite(shod_ground_offset_m)):
        raise ValueError("A finite shod_ground_offset_m requires both shoe artifacts")
    if shoe_mounts is not None and (shoe_artifacts is None or len(shoe_mounts) != 2 or any(
        len(mount) != 6 or not np.isfinite(mount).all() for mount in shoe_mounts
    )):
        raise ValueError("Calibrated mounts require two shoes and finite XYZ, pitch, roll and yaw")
    manifest_path = trial / "visual3d_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("schema") != "visual3d_export_manifest_1":
        raise ValueError("Expected a visual3d_export_manifest_1 manifest")
    if manifest.get("time_units") != "s" or manifest.get("marker_units") != "m":
        raise ValueError("The Visual3D export must declare seconds and metres")
    fps = float(manifest["point_rate_hz"])
    belt_speed = float(manifest["belt_speed_m_s"] if speed is None else speed)
    if not np.isfinite([fps, belt_speed]).all() or fps <= 0 or belt_speed <= 0:
        raise ValueError("Expected positive point rate and belt speed")
    to_world = lab_rotation(manifest["forward_axis"], manifest["up_axis"])
    time_name = manifest.get("marker_time_file", "motion_time.txt")
    source, time = read_table(trial / time_name, ("TIME",), ("0",), "FRAME_NUMBERS", "ORIGINAL")
    time = time[:, 0, 0]
    expected = time[0] + np.arange(len(time)) / fps
    if not np.allclose(time, expected, atol=1e-5, rtol=0):
        raise ValueError("The motion clock does not match the declared point rate")
    end = len(time) if frames is None else start + frames
    if start < 0 or end > len(time) or end - start < 2:
        raise ValueError("Select at least two frames within the motion trial (zero-based start)")
    if (end - start - 1) / fps < DECIMATION * TIMESTEP:
        raise ValueError("The selected window needs at least two frames at the task's 100 Hz control rate")
    window = slice(start, end)
    clock = time[window] - time[start]

    clusters = (PELVIS,) + tuple(
        tuple(side + name for name in group)
        for side in SIDES
        for group in (("TH1", "TH2", "TH3", "TH4"), ("SH1", "SH2", "SH3", "SH4"), FOOT)
    )
    dynamic_names = sum(clusters, ())
    axes = ("X", "Y", "Z")
    landmarks = tuple(side + name for side in SIDES for name in ("LFC", "MFC", "LMAL", "MMAL"))
    centers = tuple(side + name for side in SIDES for name in ("HIP", "KNEE", "ANKLE"))
    files = [manifest_path.name, time_name]
    tables = {}
    static_record = None
    for filename, names, kind, folder in (
        ("motion_processed_targets.txt", dynamic_names, "TARGET", "PROCESSED"),
        ("static_all_targets.txt", dynamic_names + landmarks, "TARGET", "ORIGINAL"),
        ("motion_joint_centers.txt", centers, "LINK_MODEL_BASED", "ORIGINAL"),
        ("static_joint_centers.txt", centers, "LINK_MODEL_BASED", "ORIGINAL"),
    ):
        allow_missing = filename in ("motion_processed_targets.txt", "static_all_targets.txt")
        signal_source, values = read_table(
            trial / filename, names, axes, kind, folder, allow_missing=allow_missing
        )
        if filename.startswith("motion"):
            if len(values) != len(time) or signal_source != source:
                raise ValueError(f"{filename}: kinematics do not match the motion clock's trial")
            values = values[window]
        elif static_record is None:
            static_record = (signal_source, len(values))
        elif static_record != (signal_source, len(values)):
            raise ValueError("Static markers and joint centers must come from the same calibration trial")
        if filename != "motion_processed_targets.txt" and filename != "static_all_targets.txt":
            if not np.isfinite(values).all():
                raise ValueError(f"{filename}: selected frames contain missing or nonfinite kinematics")
        tables[filename] = values @ to_world.T
        files.append(filename)

    dynamic = tables["motion_processed_targets.txt"]
    static = np.nanmedian(tables["static_all_targets.txt"], axis=0)
    if not np.isfinite(static[len(dynamic_names):]).all():
        raise ValueError("static_all_targets.txt: required anatomical landmarks are nonfinite")
    hip_knee_ankle = tables["motion_joint_centers.txt"].reshape(-1, 2, 3, 3)
    static_centers = np.median(tables["static_joint_centers.txt"], axis=0).reshape(2, 3, 3)
    rotations, rms, inliers, cluster_slices = [], [], [], []
    column = 0
    for cluster in clusters:
        cols = slice(column, column + len(cluster))
        rotation, error, inlier = _cluster_motion_robust(static[cols], dynamic[:, cols])
        rotations.append(rotation)
        rms.append(error)
        inliers.append(inlier)
        cluster_slices.append(cols)
        column += len(cluster)

    # Track hip joint centers rigidly from the pelvis cluster (avoiding thigh soft-tissue drift
    # and binary threshold jumps), and smoothly fall back to adjacent-segment rigid predictions
    # for knee (from thigh) and ankle (from shank) whenever a distal cluster swaps or corrupts.
    w_pelvis = _smooth_rms_weight(rms[0], 0.015, 0.025)
    pel_sl = cluster_slices[0]
    for side_i in range(2):
        hip_pred = _predict_rigid_point(
            static[pel_sl], dynamic[:, pel_sl], inliers[0], rotations[0], static_centers[side_i, 0]
        )
        hip_knee_ankle[:, side_i, 0] = (
            w_pelvis[:, None] * hip_pred + (1.0 - w_pelvis[:, None]) * hip_knee_ankle[:, side_i, 0]
        )
        th_idx, sh_idx, ft_idx = 1 + 3 * side_i, 2 + 3 * side_i, 3 + 3 * side_i
        w_th = _smooth_rms_weight(rms[th_idx], 0.008, 0.016)
        w_sh = _smooth_rms_weight(rms[sh_idx], 0.008, 0.016)
        knee_pred = _predict_rigid_point(
            static[cluster_slices[th_idx]], dynamic[:, cluster_slices[th_idx]],
            inliers[th_idx], rotations[th_idx], static_centers[side_i, 1],
        )
        knee_dev = np.linalg.norm(hip_knee_ankle[:, side_i, 1] - knee_pred, axis=-1)
        femur_err = np.abs(
            np.linalg.norm(hip_knee_ankle[:, side_i, 0] - hip_knee_ankle[:, side_i, 1], axis=-1)
            - np.linalg.norm(static_centers[side_i, 0] - static_centers[side_i, 1])
        )
        bad_knee = np.maximum.reduce((
            1.0 - _smooth_rms_weight(rms[sh_idx], 0.008, 0.015),
            1.0 - _smooth_rms_weight(knee_dev, 0.035, 0.065),
            1.0 - _smooth_rms_weight(femur_err, 0.035, 0.065),
        ))
        blend_k = bad_knee * w_th
        hip_knee_ankle[:, side_i, 1] = (
            blend_k[:, None] * knee_pred + (1.0 - blend_k[:, None]) * hip_knee_ankle[:, side_i, 1]
        )
        ankle_pred = _predict_rigid_point(
            static[cluster_slices[sh_idx]], dynamic[:, cluster_slices[sh_idx]],
            inliers[sh_idx], rotations[sh_idx], static_centers[side_i, 2],
        )
        ankle_dev = np.linalg.norm(hip_knee_ankle[:, side_i, 2] - ankle_pred, axis=-1)
        bad_ankle = np.maximum(
            1.0 - _smooth_rms_weight(rms[ft_idx], 0.008, 0.015),
            1.0 - _smooth_rms_weight(ankle_dev, 0.035, 0.065),
        )
        blend_a = bad_ankle * w_sh
        hip_knee_ankle[:, side_i, 2] = (
            blend_a[:, None] * ankle_pred + (1.0 - blend_a[:, None]) * hip_knee_ankle[:, side_i, 2]
        )

    resolved_scale = (
        estimate_subject_scale(trial, manifest)
        if isinstance(subject_scale, str) and subject_scale.lower() == "auto"
        else resolve_subject_scale(subject_scale)
    )
    model = mshuman700.compiled_model(locomotion=True, subject_scale=resolved_scale)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    rest = model.qpos0.copy()
    q_neutral = rest[model.jnt_qposadr[info.indep_ids]]
    data.qpos[7:] = info.full_joint_pos(q_neutral)[0]
    mujoco.mj_kinematics(model, data)
    segment_ids = np.array([[model.body(f"{body}_{side.lower()}").id for body in ("femur", "tibia", "calcn")]
                            for side in SIDES])
    center_ids = np.array([[model.body(f"{body}_{side.lower()}").id for body in ("femur", "tibia", "talus")]
                           for side in SIDES])
    rest_rot = data.xmat[segment_ids].reshape(2, 3, 3, 3)
    rest_centers = data.xpos[center_ids]
    pelvis_to_hips = rest_centers[:, 0].mean(axis=0) - rest[:3]
    up = np.array([0.0, 0.0, 1.0])
    if pelvis_neutral_tilt_roll_deg is not None:
        r_neut = Rotation.from_euler("yx", pelvis_neutral_tilt_roll_deg, degrees=True).as_matrix()
        pelvis_static = _anatomical_pelvis_frame(static[:4]) @ r_neut.T
    else:
        pelvis_static = segment_frame((static[0] + static[2]) - (static[1] + static[3]), up)
    root_rotation = rotations[0] @ pelvis_static
    lab_pelvis = hip_knee_ankle[:, :, 0].mean(axis=1) - root_rotation @ pelvis_to_hips
    root_pos = lab_pelvis.copy()
    root_pos[:, :2] -= root_pos[0, :2].copy()
    root_pos[:, 0] += belt_speed * clock

    static_targets = np.empty_like(rest_rot)
    targets = np.empty((len(clock), *rest_rot.shape))
    shoe_targets = []
    shoe_level_pitches_deg = [0.0, 0.0]
    func_knee_qc: dict[str, dict[str, object]] = {}
    if stage_trace is not None:
        tr_static_shank = np.empty((2, 3, 3), dtype=np.float64)
        tr_static_foot_unleveled = np.empty((2, 3, 3), dtype=np.float64)
        tr_static_foot_leveled = np.empty((2, 3, 3), dtype=np.float64)
        tr_static_outsole_vec = np.empty((2, 3), dtype=np.float64)
        tr_frames_at_rest = np.empty((2, 3, 3, 3), dtype=np.float64)
        tr_hull_pitches_deg = [0.0, 0.0]
    leg_markers = static[column:].reshape(2, 4, 3)
    for i in range(2):
        hip, knee, ankle = static_centers[i]
        lat_knee, med_knee, lat_ankle, med_ankle = leg_markers[i]
        sign = -1 if i == 0 else 1
        anat_femur_left = sign * (lat_knee - med_knee)
        anat_shank_left = sign * (lat_ankle - med_ankle)
        femur_left, shank_left, used_func_knee, n_func_frames = _estimate_functional_knee_axis(
            hip_knee_ankle[:, i],
            rotations[1 + 3 * i],
            rotations[2 + 3 * i],
            rms[1 + 3 * i],
            rms[2 + 3 * i],
            hip - knee,
            knee - ankle,
            anat_femur_left,
            anat_shank_left,
        )
        femur = segment_frame(femur_left, hip - knee)
        shank = segment_frame(shank_left, knee - ankle)
        anat_femur = segment_frame(anat_femur_left, hip - knee)
        anat_shank = segment_frame(anat_shank_left, knee - ankle)
        femur_shift_deg = float(np.rad2deg(Rotation.from_matrix(anat_femur.T @ femur).magnitude()))
        shank_shift_deg = float(np.rad2deg(Rotation.from_matrix(anat_shank.T @ shank).magnitude()))
        foot_cols = [dynamic_names.index(SIDES[i] + label) for label in FOOT]
        foot = static[foot_cols]
        heel_markers = LOWER_HEEL if shoe_artifacts is not None else slice(0, 3)
        heel = foot[heel_markers].mean(axis=0)
        anchors = None
        static_calcn = None
        sole_z = 0.0
        foot_trace: dict | None = {} if stage_trace is not None else None
        if shoe_artifacts is not None:
            foot_frame, anchors, static_calcn, sole_z, level_pitch_deg = _static_foot_frame_and_sole_z(
                foot,
                ankle,
                shoe_artifacts[i],
                SIDES[i].lower(),
                model,
                data.xpos[segment_ids[i, 2]],
                rest_centers[i, 2],
                rest_rot[i, 2],
                None if shoe_mounts is None else shoe_mounts[i],
                neutral_data=data,
                plantar_mesh=None if plantar_meshes is None else plantar_meshes[i],
                toe_rest_deg=0.0 if shoe_toe_rest_deg is None else float(shoe_toe_rest_deg[i]),
                trace=foot_trace,
            )
            shoe_level_pitches_deg[i] = level_pitch_deg
        else:
            foot_forward = foot[3:].mean(axis=0) - heel
            foot_frame = segment_frame(np.cross(up, foot_forward), up)
        # MS-Human-700 has zero built-in tibial torsion between the knee hinge and calcn;
        # remove static anatomical tibial torsion about the shank's longitudinal axis so
        # ankle dorsiflexion and subtalar roll transfer without cross-talk or solver retries.
        torsion_rad = 0.0
        foot_frame_ik = foot_frame
        if used_func_knee:
            ft_in_shank = shank.T @ foot_frame[:, 0]
            cand_torsion = float(np.arctan2(ft_in_shank[1], ft_in_shank[0]))
            if abs(cand_torsion) < np.deg2rad(45.0):
                torsion_rad = cand_torsion
                r_z_neg = Rotation.from_euler("z", -torsion_rad).as_matrix()
                foot_frame_ik = (shank @ r_z_neg @ shank.T) @ foot_frame
        func_knee_qc["right" if i == 0 else "left"] = {
            "used": used_func_knee,
            "valid_frames": n_func_frames,
            "femur_axis_shift_deg": round(femur_shift_deg, 3),
            "shank_axis_shift_deg": round(shank_shift_deg, 3),
            "tibial_torsion_deg": round(float(np.rad2deg(torsion_rad)), 3),
        }
        rest_hip, rest_knee, rest_ankle = rest_centers[i]
        frames_at_rest = np.stack((
            segment_frame(np.array([0.0, 1.0, 0.0]), rest_hip - rest_knee),
            segment_frame(np.array([0.0, 1.0, 0.0]), rest_knee - rest_ankle),
            np.eye(3),
        ))
        if stage_trace is not None:
            tr_static_shank[i] = shank
            tr_static_foot_unleveled[i] = (
                foot_trace["foot_frame_unleveled"] if foot_trace and "foot_frame_unleveled" in foot_trace else foot_frame
            )
            tr_static_foot_leveled[i] = foot_frame
            tr_static_outsole_vec[i] = unit(foot[3:].mean(axis=0) - heel)
            tr_frames_at_rest[i] = frames_at_rest
            if foot_trace and "hull_pitch_deg" in foot_trace:
                tr_hull_pitches_deg[i] = float(foot_trace["hull_pitch_deg"])
        static_targets[i] = np.stack((femur, shank, foot_frame_ik)) @ frames_at_rest.swapaxes(-1, -2) @ rest_rot[i]
        targets[:, i, 0] = rotations[1 + 3 * i] @ static_targets[i, 0]
        targets[:, i, 1] = rotations[2 + 3 * i] @ static_targets[i, 1]
        if torsion_rad != 0.0:
            r_z_neg = Rotation.from_euler("z", -torsion_rad).as_matrix()
            r_sh_dyn = rotations[2 + 3 * i] @ shank
            r_untwist_dyn = r_sh_dyn @ r_z_neg @ r_sh_dyn.swapaxes(-1, -2)
            targets[:, i, 2] = r_untwist_dyn @ rotations[3 + 3 * i] @ foot_frame @ rest_rot[i, 2]
        else:
            targets[:, i, 2] = rotations[3 + 3 * i] @ static_targets[i, 2]
        if anchors is not None:
            assert static_calcn is not None
            heel_dyn = dynamic[:, foot_cols[LOWER_HEEL]]
            foot_w = inliers[3 + 3 * i]
            heel_w = np.min(foot_w[:, LOWER_HEEL], axis=-1)
            if np.all(heel_w == 1.0):
                heel_pos = heel_dyn.mean(axis=1)
            else:
                foot_dyn = dynamic[:, foot_cols]
                heel_rigid = _predict_rigid_point(foot, foot_dyn, foot_w, rotations[3 + 3 * i], heel)
                heel_raw = np.where(np.isfinite(heel_dyn).all(axis=(-1, -2))[:, None], np.nan_to_num(heel_dyn).mean(axis=1), heel_rigid)
                heel_pos = heel_w[:, None] * heel_raw + (1.0 - heel_w[:, None]) * heel_rigid
            # When a subject-level consensus sole datum is supplied, remove per-trial static
            # malleolus height jitter from static_calcn[2] before rotating the heel->calcn lever
            # arm, while still anchoring static outsole height identically to z = 0.
            if shod_ground_offset_m is not None:
                calcn_dyn = static_calcn.copy()
                calcn_dyn[2] -= sole_z - float(shod_ground_offset_m)
                foot_pos = heel_pos + rotations[3 + 3 * i] @ (calcn_dyn - heel)
                foot_pos[:, 2] -= float(shod_ground_offset_m)
            else:
                foot_pos = heel_pos + rotations[3 + 3 * i] @ (static_calcn - heel)
                foot_pos[:, 2] -= sole_z
            shoe_targets.append((foot_pos, sole_z))

    # Fit the independent leg coordinates with the model's joint limits and knee couplers.
    # The shoe marker cluster observes a single foot orientation, so MTP stays at neutral.
    fit = np.array([not name.startswith("mtp_") for name in info.indep_names])
    rest_body = Rotation.from_quat(rest[3:7], scalar_first=True).as_matrix()
    previous = np.clip(q_neutral[fit], info.q_lo[fit], info.q_hi[fit])
    q = q_neutral.copy()
    joint_pos = np.empty((len(clock), len(q)))
    segment_error = np.empty((len(clock), 2, 3))
    center_error = np.empty_like(segment_error)

    leg_rms = np.stack(rms[1:], axis=1).reshape(len(clock), 2, 3)
    leg_weights = _smooth_rms_weight(leg_rms, 0.008, 0.016)
    for side_i in range(2):
        for seg_i in range(2):
            sta_dir = unit(static_centers[side_i, seg_i + 1] - static_centers[side_i, seg_i])
            meas_dir = unit(hip_knee_ankle[:, side_i, seg_i + 1] - hip_knee_ankle[:, side_i, seg_i])
            pred_dir = np.einsum("tij,j->ti", rotations[1 + 3 * side_i + seg_i], sta_dir)
            cos_align = np.sum(pred_dir * meas_dir, axis=-1)
            leg_weights[:, side_i, seg_i] *= _smooth_rms_weight(1.0 - cos_align, 0.25, 0.50)
    leg_weights = _smooth_temporal(leg_weights, max(1, int(round(0.030 * fps))))

    def fit_pose(
        root: np.ndarray,
        target: np.ndarray,
        center: np.ndarray,
        seg_weights: np.ndarray | None = None,
        smooth_weight: float = 0.0,
        max_nfev: int = 50,
    ) -> tuple[int, int]:
        nonlocal previous
        data.qpos[3:7] = Rotation.from_matrix(root @ rest_body).as_quat(scalar_first=True)
        directions = unit(np.diff(center, axis=1))
        w = np.ones((2, 3, 1, 1)) if seg_weights is None else seg_weights[:, :, None, None]
        prev = previous.copy()

        def residual(angles: np.ndarray) -> np.ndarray:
            q[fit] = angles
            data.qpos[7:] = info.full_joint_pos(q)[0]
            mujoco.mj_kinematics(model, data)
            body_rot = data.xmat[segment_ids].reshape(2, 3, 3, 3)
            bone_dir = unit(np.diff(data.xpos[center_ids], axis=1))
            parts = [(w * (body_rot - target)).ravel(), 2.0 * (bone_dir - directions).ravel()]
            if smooth_weight > 0.0:
                parts.append(smooth_weight * (angles - prev))
            return np.concatenate(parts)

        result = least_squares(residual, previous, bounds=(info.q_lo[fit], info.q_hi[fit]), ftol=1e-5, max_nfev=max_nfev)
        nfev = int(result.nfev)
        n_retry = 0
        if not result.success:
            n_retry = 1
            result = least_squares(residual, result.x, bounds=(info.q_lo[fit], info.q_hi[fit]), ftol=1e-4, max_nfev=200)
            nfev += int(result.nfev)
        if not result.success:
            raise RuntimeError(f"Leg pose fit failed: {result.message}")
        previous = result.x
        residual(previous)
        return nfev, n_retry

    fit_pose(pelvis_static, static_targets, static_centers)
    static_root = static_centers[:, 0].mean(axis=0) - pelvis_static @ pelvis_to_hips
    static_quat = Rotation.from_matrix(pelvis_static).as_quat(scalar_first=True)
    ground_offset = lowest_foot_point(model, static_root[None], static_quat[None], q[None])[0]
    root_pos[:, 2] -= ground_offset
    # Nudge the initial dynamic seed strictly off joint bounds (standing knees sit at q_lo = 0, which
    # traps scipy TRF's trust region for ~15 frames at the start of running clips).
    fit_margin = 0.05 * (info.q_hi[fit] - info.q_lo[fit])
    previous = np.clip(previous, info.q_lo[fit] + fit_margin, info.q_hi[fit] - fit_margin)
    if stage_trace is not None:
        tr_ik_nfev = np.empty(len(clock), dtype=np.int32)
        tr_ik_retries = np.empty(len(clock), dtype=np.int32)
        tr_ik_tibia_xmat = np.empty((len(clock), 2, 3, 3), dtype=np.float64)
        tr_ik_calcn_xmat = np.empty((len(clock), 2, 3, 3), dtype=np.float64)
    for i, (root, target, center) in enumerate(zip(root_rotation, targets, hip_knee_ankle, strict=True)):
        data.qpos[:3] = root_pos[i]
        # Smoothly downweight corrupted or flipped marker-cluster orientations so fit_pose tracks
        # clean joint-center bone vectors + continuity without binary threshold snaps.
        sw = leg_weights[i]
        smooth_w = (0.05 + 0.35 * (1.0 - float(np.min(sw)))) if i > 0 else 0.0
        ik_nfev, ik_retry = fit_pose(root, target, center, seg_weights=sw, smooth_weight=smooth_w, max_nfev=200 if i == 0 else 50)
        joint_pos[i] = q
        relative = data.xmat[segment_ids].reshape(2, 3, 3, 3).swapaxes(-1, -2) @ target
        segment_error[i] = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(2, 3)
        # Compare to measured centers in the same reference frame; remove only the common pelvis translation.
        measured = center - center[:, 0].mean(axis=0)
        predicted = data.xpos[center_ids]
        predicted = predicted - predicted[:, 0].mean(axis=0)
        center_error[i] = np.linalg.norm(predicted - measured, axis=-1)
        if stage_trace is not None:
            tr_ik_nfev[i] = ik_nfev
            tr_ik_retries[i] = ik_retry
            tr_ik_tibia_xmat[i] = data.xmat[segment_ids[:, 1]].reshape(2, 3, 3)
            tr_ik_calcn_xmat[i] = data.xmat[segment_ids[:, 2]].reshape(2, 3, 3)

    root_quat = Rotation.from_matrix(root_rotation).as_quat(scalar_first=True)
    lowest = lowest_foot_point(model, root_pos, root_quat, joint_pos)
    report = {
        "source_trial": str(trial.resolve()),
        "source_recording": source,
        "source_sha256": {name: hashlib.sha256((trial / name).read_bytes()).hexdigest() for name in files},
        "model": "MS-Human-700 Locomotion",
        "source_start_frame_zero_based": start,
        "source_time_s": [float(time[start]), float(time[end - 1])],
        "frames": len(clock),
        "fps": fps,
        "belt_speed_m_s": belt_speed,
        "belt_speed_source": "manifest" if speed is None else "command-line override",
        "static_ground_offset_m": float(ground_offset),
        "shoe_static_level_pitch_deg_r_l": [round(p, 3) for p in shoe_level_pitches_deg],
        "functional_knee_calibration": func_knee_qc,
        "cluster_median_rms_mm_pelvis_r_thigh_shank_foot_l_thigh_shank_foot": (1000 * np.median(rms, axis=1)).tolist(),
        "leg_segment_order": ["right thigh/shank/foot", "left thigh/shank/foot"],
        "segment_median_error_deg": np.median(segment_error, axis=0).tolist(),
        "segment_p95_error_deg": np.percentile(segment_error, 95, axis=0).tolist(),
        "joint_center_p95_error_mm_hip_knee_ankle_right_then_left": (1000 * np.percentile(center_error, 95, axis=0)).tolist(),
        "lowest_foot_height_m_p01_p50_p99": np.percentile(lowest, [1, 50, 99]).tolist(),
        "foot_below_minus_10mm_fraction": float(np.mean(lowest < -0.01)),
        "joint_limit_fraction": dict(zip(info.indep_names, (
            (np.isclose(joint_pos, info.q_lo, atol=1e-3) | np.isclose(joint_pos, info.q_hi, atol=1e-3)).mean(axis=0)
        ).tolist(), strict=True)),
    }
    if stage_trace is not None:
        tr_ik_joint_pos = joint_pos.copy()
        tr_ik_joint_at_limit = (np.isclose(joint_pos, info.q_lo, atol=1e-3) | np.isclose(joint_pos, info.q_hi, atol=1e-3))
        tr_ik_shank_rot = np.einsum(
            "tsij,skj,skl->tsil", tr_ik_tibia_xmat, rest_rot[:, 1], tr_frames_at_rest[:, 1]
        )
        tr_ik_calcn_rot = np.einsum("tsij,skj->tsik", tr_ik_calcn_xmat, rest_rot[:, 2])
        tr_mkr_shank_rot = np.stack(
            [rotations[2 + 3 * s] @ tr_static_shank[s] for s in range(2)], axis=1
        )
        tr_mkr_calcn_rot = np.stack(
            [rotations[3 + 3 * s] @ tr_static_foot_unleveled[s] for s in range(2)], axis=1
        )
        tr_mkr_outsole_vec = np.stack(
            [rotations[3 + 3 * s] @ tr_static_outsole_vec[s] for s in range(2)], axis=1
        )
        tr_lvl_calcn_rot = np.stack(
            [rotations[3 + 3 * s] @ tr_static_foot_leveled[s] for s in range(2)], axis=1
        )
        stage_trace.update(
            fps=fps,
            start=start,
            end=end,
            frames=len(clock),
            side_names=("right", "left"),
            to_world=to_world.copy(),
            rest_rot=rest_rot.copy(),
            frames_at_rest=tr_frames_at_rest,
            shoe_level_pitches_deg=np.asarray(shoe_level_pitches_deg, dtype=np.float64),
            shoe_hull_pitches_deg=np.asarray(tr_hull_pitches_deg, dtype=np.float64),
            static_shank_rot=tr_static_shank,
            static_foot_unleveled_rot=tr_static_foot_unleveled,
            static_foot_leveled_rot=tr_static_foot_leveled,
            static_marker_outsole_vec=tr_static_outsole_vec,
            cluster_rms_m=np.stack(rms, axis=1),
            leg_weights=leg_weights.copy(),
            stage_marker_recon={
                "shank_rot": tr_mkr_shank_rot,
                "calcn_rot": tr_mkr_calcn_rot,
                "marker_outsole_vec": tr_mkr_outsole_vec,
            },
            stage_static_leveling={
                "shank_rot": tr_mkr_shank_rot.copy(),
                "calcn_rot": tr_lvl_calcn_rot,
            },
            stage_ik={
                "shank_rot": tr_ik_shank_rot,
                "calcn_rot": tr_ik_calcn_rot,
                "joint_pos": tr_ik_joint_pos,
                "indep_names": list(info.indep_names),
                "q_lo": info.q_lo.copy(),
                "q_hi": info.q_hi.copy(),
                "joint_at_limit": tr_ik_joint_at_limit,
                "nfev": tr_ik_nfev,
                "retries": tr_ik_retries,
                "segment_error_deg": segment_error.copy(),
                "center_error_m": center_error.copy(),
            },
        )
    joint_names = info.indep_names
    if shoe_artifacts is not None:
        shod_ground_offset = (
            float(shod_ground_offset_m)
            if shod_ground_offset_m is not None
            else float(np.mean([sz for _, sz in shoe_targets]))
        )
        # Align root_pos to the shod sole datum (not barefoot ground_offset) so root_pos and
        # foot_pos share the same vertical floor reference without compressing leg length.
        root_pos[:, 2] += ground_offset - shod_ground_offset
        foot_pos = np.stack([pos for pos, _ in shoe_targets], axis=1) + (root_pos - lab_pelvis)[:, None]
        # Each standing shoe already defines its own sole datum.
        foot_pos[:, :, 2] += shod_ground_offset
        # Smoothly ramp degraded foot weights (~100 ms) and cube so re-entry stiffness grows gradually.
        foot_w = _smooth_temporal(leg_weights[:, :, 2], max(1, int(round(0.050 * fps)))) ** 3
        shod_trace: dict | None = {} if stage_trace is not None else None
        root_pos, joint_pos, joint_names, quality = project_shod(
            root_pos, Rotation.from_matrix(root_rotation @ rest_body).as_quat(scalar_first=True),
            joint_pos[:, fit], foot_pos, targets[:, :, 2], subject_scale=resolved_scale,
            foot_weight=foot_w,
            trace=shod_trace,
        )
        if stage_trace is not None and shod_trace is not None:
            tr_shod_shank_rot = np.einsum(
                "tsij,skj,skl->tsil", shod_trace["tibia_xmat"], rest_rot[:, 1], tr_frames_at_rest[:, 1]
            )
            tr_shod_calcn_rot = np.einsum("tsij,skj->tsik", shod_trace["calcn_xmat"], rest_rot[:, 2])
            shank_delta = shod_trace["tibia_xmat"].swapaxes(-1, -2) @ targets[:, :, 1]
            shod_shank_err_deg = np.rad2deg(
                Rotation.from_matrix(shank_delta.reshape(-1, 3, 3)).magnitude()
            ).reshape(len(clock), 2)
            stage_trace["stage_shod_projection"] = {
                "shank_rot": tr_shod_shank_rot,
                "calcn_rot": tr_shod_calcn_rot,
                "joint_pos": shod_trace["joint_pos"],
                "indep_names": shod_trace["indep_names"],
                "q_lo": shod_trace["q_lo"],
                "q_hi": shod_trace["q_hi"],
                "joint_at_limit": shod_trace["joint_at_limit"],
                "nfev": shod_trace["nfev"],
                "retries": shod_trace["retries"],
                "retry_status0": shod_trace["retry_status0"],
                "retry_safe": shod_trace["retry_safe"],
                "position_error_m": shod_trace["position_error_m"],
                "rotation_error_deg": shod_trace["rotation_error_deg"],
                "shank_rotation_error_deg": shod_shank_err_deg,
                "foot_weight": shod_trace["foot_weight"],
                "shod_ground_offset_m": shod_ground_offset,
                "standing_sole_z_m": np.asarray([z for _, z in shoe_targets], dtype=np.float64),
            }
        root_pos[:, 2] += shoe_height_offset
        if zero_slip:
            from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import zero_slip_reference

            shod_model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=resolved_scale)
            shoes_map = {
                s: scale_shoe_footprint(load_foot_shoe(p, s), foot_scale_from_model(model, s))
                for s, p in zip(("r", "l"), shoe_artifacts, strict=True)
            }
            angles = shoe_mounts if shoe_mounts is not None else ((0.,) * 6,) * 2
            mounts_map = {side: (mount[:3], *mount[3:]) for side, mount in zip(("r", "l"), angles, strict=True)}
            fixed, slip_report = zero_slip_reference(
                {
                    "fps": fps,
                    "root_pos": root_pos,
                    "root_quat": root_quat,
                    "joint_pos": joint_pos,
                    "joint_names": np.asarray(joint_names),
                },
                shoes_map,
                mounts_map,
                model=shod_model,
            )
            root_pos = fixed["root_pos"]
            quality["zero_slip"] = slip_report
        report["model"] = "MS-Human-700 Locomotion Digital Shoe"
        if resolved_scale is not None:
            report["subject_scale"] = resolved_scale.to_dict()
        report["pre_projection_qc"] = {
            key: report.pop(key) for key in (
                "segment_median_error_deg", "segment_p95_error_deg", "joint_center_p95_error_mm_hip_knee_ankle_right_then_left",
                "lowest_foot_height_m_p01_p50_p99", "foot_below_minus_10mm_fraction", "joint_limit_fraction",
            )
        }
        report["shod_projection"] = {
            **quality,
            "standing_sole_z_in_lab_m_right_then_left": [z for _, z in shoe_targets],
            "shod_ground_offset_m": shod_ground_offset,
            "shod_ground_offset_source": "consensus" if shod_ground_offset_m is not None else "trial",
            "position_anchor_markers": list(FOOT[LOWER_HEEL]),
            "uniform_reference_height_offset_m": shoe_height_offset,
            "shoe_sha256_right_then_left": {
                str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in shoe_artifacts
            },
            "joint_velocity_abs_p99_rad_s": float(np.percentile(np.abs(np.gradient(joint_pos, 1 / fps, axis=0)), 99)),
        }
        if pelvis_neutral_tilt_roll_deg is not None:
            report["pelvis_neutral_tilt_roll_deg"] = [round(float(v), 3) for v in pelvis_neutral_tilt_roll_deg]
        if shoe_mounts is not None:
            report["shod_projection"]["fixed_mounts_xyz_pitch_roll_yaw_right_then_left"] = shoe_mounts
        if shoe_toe_rest_deg is not None:
            mtp_angles = _extract_mtp_angles_from_toe_markers(
                trial,
                window,
                to_world,
                [static[cluster_slices[3 + 3 * i]] for i in range(2)],
                [dynamic[:, cluster_slices[3 + 3 * i]] for i in range(2)],
                [inliers[3 + 3 * i] for i in range(2)],
                [rotations[3 + 3 * i] for i in range(2)],
                shoe_toe_rest_deg,
                fps=fps,
            )
            if mtp_angles is not None and "mtp_angle_r" not in joint_names:
                joint_pos = np.concatenate((joint_pos, mtp_angles), axis=1)
                joint_names = list(joint_names) + ["mtp_angle_r", "mtp_angle_l"]
                report["shod_projection"]["mtp_from_toe_markers_deg_p05_p50_p95"] = {
                    "right": np.round(np.rad2deg(np.percentile(mtp_angles[:, 0], [5, 50, 95])), 2).tolist(),
                    "left": np.round(np.rad2deg(np.percentile(mtp_angles[:, 1], [5, 50, 95])), 2).tolist(),
                }
    if output is not None:
        report_path = output.with_suffix(".qc.json")
        report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez_compressed(stream, fps=fps, root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos,
                                joint_names=np.asarray(joint_names))
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write(report_json)
    return report


def _save_stage_trace_npz(path: Path, stage_trace: dict) -> None:
    """Flatten a stage_trace dict into a compressed .npz archive."""
    flat: dict[str, np.ndarray] = {}
    for key, val in stage_trace.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                flat[f"{key}__{sub_key}"] = np.asarray(sub_val)
        else:
            flat[key] = np.asarray(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **flat)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Visual3D export folder containing visual3d_manifest.json")
    parser.add_argument("output", type=Path, help="New canonical .npz clip path")
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based source frame")
    parser.add_argument("--frames", type=int, help="Number of source frames to import (default: rest of trial)")
    parser.add_argument("--belt-speed", type=float, help="Override the manifest's belt speed in m/s")
    parser.add_argument("--shoe-artifacts", type=Path, nargs=2, metavar=("RIGHT", "LEFT"),
                        help="Use standing shoe markers to project a clip onto the locked-MTP model")
    parser.add_argument("--shoe-height-offset", type=float, default=0.0,
                        help="Add a calibrated uniform vertical offset to the shod reference in metres")
    parser.add_argument("--zero-slip", action="store_true",
                        help="Remove residual stance sole sliding in world XY after shod projection")
    parser.add_argument("--subject-scale", help="SubjectScale JSON path, inline JSON, or 'auto'")
    parser.add_argument("--stage-trace", type=Path,
                        help="Optional new .npz path to write opt-in per-stage retargeting diagnostics")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists() or args.output.with_suffix(".qc.json").exists():
        parser.error("output must be a new .npz path with no existing .qc.json sidecar")
    if args.stage_trace is not None and (args.stage_trace.suffix != ".npz" or args.stage_trace.exists()):
        parser.error("--stage-trace must be a new .npz path")
    stage_trace: dict | None = {} if args.stage_trace is not None else None
    report = import_clip(
        args.trial, args.output, args.start_frame, args.frames, args.belt_speed,
        tuple(args.shoe_artifacts) if args.shoe_artifacts else None, args.shoe_height_offset,
        zero_slip=args.zero_slip, subject_scale=args.subject_scale,
        stage_trace=stage_trace,
    )
    if args.stage_trace is not None and stage_trace is not None:
        _save_stage_trace_npz(args.stage_trace, stage_trace)
    print(f"{args.output}: {report['frames']} frames at {report['fps']:g} Hz")
    print(f"QC: {args.output.with_suffix('.qc.json')}")


if __name__ == "__main__":
    main()

"""Retarget one bilateral Visual3D treadmill clip to MS-Human-700 Locomotion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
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


def segment_frame(left: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = unit(up)
    x = unit(np.cross(left, z))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _kabsch_batch(static: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = static - static.mean(axis=0)
    observed = motion - motion.mean(axis=-2, keepdims=True)
    u, s, vh = np.linalg.svd(observed.swapaxes(-1, -2) @ reference)
    if np.any(s[..., 1] < 1e-7):
        raise ValueError("A marker cluster is too close to collinear")
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    rotation = u @ vh
    error = np.linalg.norm(observed - reference @ rotation.swapaxes(-1, -2), axis=-1)
    return rotation, np.sqrt(np.mean(error**2, axis=-1))


def cluster_motion(static: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit proper rotations from the standing marker cluster to each dynamic frame.

    Supports partial marker dropout by solving Kabsch per unique finite-marker pattern
    whenever at least 3 non-collinear markers in the cluster are finite on each frame.
    """
    static_ok = np.isfinite(static).all(axis=-1)
    motion_ok = np.isfinite(motion).all(axis=-1) & static_ok[None, :]
    if motion_ok.all():
        return _kabsch_batch(static, motion)
    if np.any(motion_ok.sum(axis=-1) < 3):
        raise ValueError("Selected frames have fewer than 3 finite markers in a rigid cluster")
    n_frames = len(motion)
    rotations = np.empty((n_frames, 3, 3), dtype=np.float64)
    rms = np.empty(n_frames, dtype=np.float64)
    patterns, inv = np.unique(motion_ok, axis=0, return_inverse=True)
    for pat_idx, mask in enumerate(patterns):
        frames = np.flatnonzero(inv == pat_idx)
        r_sub, e_sub = _kabsch_batch(static[mask], motion[frames][:, mask])
        rotations[frames] = r_sub
        rms[frames] = e_sub
    return rotations, rms


def project_shod(
    root_pos: np.ndarray,
    root_body_quat: np.ndarray,
    reference: np.ndarray,
    foot_pos: np.ndarray,
    foot_rot: np.ndarray,
    subject_scale: SubjectScale | None = None,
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
    angle_weight = 0.15
    smooth_pelvis = np.array([1.5, 1.5, 1.5])
    smooth_angle = 0.12
    basis = np.eye(len(info.indep_ids))
    dofs = model.jnt_dofadr[info.joint_ids]
    jacp, jacr = np.empty((3, model.nv)), np.empty((3, model.nv))

    def pose(x: np.ndarray, root: np.ndarray) -> None:
        data.qpos[:3] = root + x[:3]
        data.qpos[7:] = info.full_joint_pos(x[3:])[0]
        mujoco.mj_kinematics(model, data)

    def residual(
        x: np.ndarray, root: np.ndarray, angles: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray,
        prev_x: np.ndarray | None,
    ) -> np.ndarray:
        pose(x, root)
        current_rot = data.xmat[feet].reshape(2, 3, 3)
        smooth_p = (x[:3] - prev_x[:3]) * smooth_pelvis if prev_x is not None else np.zeros(3)
        smooth_q = smooth_angle * (x[3:] - prev_x[3:]) if prev_x is not None else np.zeros_like(x[3:])
        return np.r_[
            ((data.xpos[feet] - target_pos) * position_weight).ravel(),
            (0.22 * (current_rot - target_rot)).ravel(),
            (x[:3] - prior) * pelvis_weight,
            angle_weight * (x[3:] - angles),
            smooth_p,
            smooth_q,
        ]

    def jacobian(
        x: np.ndarray, root: np.ndarray, _angles: np.ndarray, _target_pos: np.ndarray, _target_rot: np.ndarray,
        prev_x: np.ndarray | None,
    ) -> np.ndarray:
        pose(x, root)
        mujoco.mj_comPos(model, data)
        # Map the MuJoCo Jacobians through the same knee couplers used for the pose.
        _, joint_rates = info.full_joint_pos(np.broadcast_to(x[3:], basis.shape), basis)
        nq = len(basis)
        jac = np.zeros((30 + 2 * nq, len(x)))
        for side, foot in enumerate(feet):
            mujoco.mj_jacBody(model, data, jacp, jacr, int(foot))
            rows = slice(side * 3, (side + 1) * 3)
            jac[rows, :3] = np.diag(position_weight)
            jac[rows, 3:] = position_weight[:, None] * (jacp[:, dofs] @ joint_rates.T)
            omega = jacr[:, dofs] @ joint_rates.T
            axes = data.xmat[foot].reshape(3, 3).T
            d_rot = np.cross(omega.T[:, None, :], axes[None, :, :]).transpose(2, 1, 0)
            jac[6 + side * 9:15 + side * 9, 3:] = 0.22 * d_rot.reshape(9, -1)
        jac[24:27, :3] = np.diag(pelvis_weight)
        jac[27:27 + nq, 3:] = angle_weight * basis
        if prev_x is not None:
            jac[27 + nq:30 + nq, :3] = np.diag(smooth_pelvis)
            jac[30 + nq:, 3:] = smooth_angle * basis
        return jac

    retries = 0
    for i, (root, quat, angles, target_pos, target_rot) in enumerate(
        zip(root_pos, root_body_quat, reference, foot_pos, foot_rot, strict=True)
    ):
        data.qpos[3:7] = quat
        prev_x = previous if i > 0 else None
        args = (root, angles, target_pos, target_rot, prev_x)
        result = least_squares(residual, previous, jac=jacobian, args=args, bounds=(lo, hi), ftol=1e-5, max_nfev=55)
        if result.status == 0:
            retries += 1
            restart = np.clip(np.r_[prior, angles], lo + margin, hi - margin)
            if np.linalg.norm(residual(result.x, *args)) <= np.linalg.norm(residual(restart, *args)):
                restart = result.x
            result = least_squares(residual, restart, jac=jacobian, args=args, bounds=(lo, hi), ftol=1e-5, max_nfev=300)
        if not result.success:
            raise RuntimeError(f"Shod pose fit failed at clip frame {i}: {result.message}")
        previous = result.x
        pose(previous, root)
        positions[i] = data.qpos[:3]
        joints[i] = previous[3:]
        position_error[i] = data.xpos[feet] - target_pos
        delta = data.xmat[feet].reshape(2, 3, 3).swapaxes(-1, -2) @ target_rot
        rotation_error[i] = np.rad2deg(Rotation.from_matrix(delta).magnitude())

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
    return positions, joints, info.indep_names, quality


def import_clip(
    trial: Path, output: Path, start: int, frames: int | None, speed: float | None,
    shoe_artifacts: tuple[Path, Path] | None = None, shoe_height_offset: float = 0.0,
    zero_slip: bool = False, subject_scale: SubjectScale | str | Path | None = None,
    *, shoe_mounts: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> dict:
    if not np.isfinite(shoe_height_offset) or (shoe_artifacts is None and shoe_height_offset != 0.0):
        raise ValueError("A finite shoe height offset requires both shoe artifacts")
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
        allow_missing = filename == "motion_processed_targets.txt"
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
    rotations, rms = [], []
    column = 0
    for cluster in clusters:
        cols = slice(column, column + len(cluster))
        rotation, error = cluster_motion(static[cols], dynamic[:, cols])
        rotations.append(rotation)
        rms.append(error)
        column += len(cluster)

    # Guard hip joint centers against thigh-cluster label swaps in Visual3D: only substitute the
    # rigid pelvis-tracked hip center when the thigh cluster is corrupted (>12 mm RMS) or the
    # hip socket jumps >60 mm away from the pelvis (avoiding soft-tissue threshold chatter).
    pelvis_sta = static[: len(PELVIS)]
    pelvis_dyn = dynamic[:, : len(PELVIS)]
    pelvis_ok = np.isfinite(pelvis_sta).all(axis=-1)
    thigh_rms = (rms[1], rms[4])
    if np.isfinite(pelvis_dyn[:, pelvis_ok]).all():
        pelvis_sta_mean = pelvis_sta[pelvis_ok].mean(axis=0)
        pelvis_dyn_mean = pelvis_dyn[:, pelvis_ok].mean(axis=1)
        for side_i in range(2):
            hip_pred = pelvis_dyn_mean + np.einsum("tij,j->ti", rotations[0], static_centers[side_i, 0] - pelvis_sta_mean)
            bad_hip = (thigh_rms[side_i] > 0.012) | (np.linalg.norm(hip_knee_ankle[:, side_i, 0] - hip_pred, axis=-1) > 0.060)
            if np.any(bad_hip):
                hip_knee_ankle[bad_hip, side_i, 0] = hip_pred[bad_hip]
    else:
        for fi in range(len(clock)):
            ok = pelvis_ok & np.isfinite(pelvis_dyn[fi]).all(axis=-1)
            if ok.sum() < 3:
                continue
            p_sta_m, p_dyn_m = pelvis_sta[ok].mean(axis=0), pelvis_dyn[fi, ok].mean(axis=0)
            for side_i in range(2):
                hip_pred = p_dyn_m + rotations[0][fi] @ (static_centers[side_i, 0] - p_sta_m)
                if thigh_rms[side_i][fi] > 0.012 or np.linalg.norm(hip_knee_ankle[fi, side_i, 0] - hip_pred) > 0.060:
                    hip_knee_ankle[fi, side_i, 0] = hip_pred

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
    pelvis_static = segment_frame((static[0] + static[2]) - (static[1] + static[3]), up)
    root_rotation = rotations[0] @ pelvis_static
    lab_pelvis = hip_knee_ankle[:, :, 0].mean(axis=1) - root_rotation @ pelvis_to_hips
    root_pos = lab_pelvis.copy()
    root_pos[:, :2] -= root_pos[0, :2].copy()
    root_pos[:, 0] += belt_speed * clock

    static_targets = np.empty_like(rest_rot)
    targets = np.empty((len(clock), *rest_rot.shape))
    shoe_targets = []
    leg_markers = static[column:].reshape(2, 4, 3)
    for i in range(2):
        hip, knee, ankle = static_centers[i]
        lat_knee, med_knee, lat_ankle, med_ankle = leg_markers[i]
        sign = -1 if i == 0 else 1
        femur = segment_frame(sign * (lat_knee - med_knee), hip - knee)
        shank = segment_frame(sign * (lat_ankle - med_ankle), knee - ankle)
        foot_cols = [dynamic_names.index(SIDES[i] + label) for label in FOOT]
        foot = static[foot_cols]
        heel_markers = LOWER_HEEL if shoe_artifacts is not None else slice(0, 3)
        heel = foot[heel_markers].mean(axis=0)
        foot_forward = foot[3:].mean(axis=0) - heel
        foot_frame = segment_frame(np.cross(up, foot_forward), up)
        rest_hip, rest_knee, rest_ankle = rest_centers[i]
        frames_at_rest = np.stack((
            segment_frame(np.array([0.0, 1.0, 0.0]), rest_hip - rest_knee),
            segment_frame(np.array([0.0, 1.0, 0.0]), rest_knee - rest_ankle),
            np.eye(3),
        ))
        static_targets[i] = np.stack((femur, shank, foot_frame)) @ frames_at_rest.swapaxes(-1, -2) @ rest_rot[i]
        targets[:, i] = np.stack(rotations[1 + 3 * i:4 + 3 * i], axis=1) @ static_targets[i]
        if shoe_artifacts is not None:
            side = SIDES[i].lower()
            shoe = scale_shoe_footprint(load_foot_shoe(shoe_artifacts[i], side), foot_scale_from_model(model, side))
            mount = (0.,) * 6 if shoe_mounts is None else shoe_mounts[i]
            anchors = mounted_anchors(shoe, side, mount[:3], *mount[3:], model=model)
            static_rotation = static_targets[i, 2]
            static_calcn = ankle + foot_frame @ (data.xpos[segment_ids[i, 2]] - rest_ankle)
            sole_z = float((anchors @ static_rotation.T)[:, 2].min() + static_calcn[2])
            heel_dyn = dynamic[:, foot_cols[LOWER_HEEL]]
            if np.isfinite(heel_dyn).all():
                heel_pos = heel_dyn.mean(axis=1)
            else:
                foot_dyn = dynamic[:, foot_cols]
                heel_pos = np.empty((len(clock), 3), dtype=np.float64)
                f_rot = rotations[3 + 3 * i]
                static_ok = np.isfinite(foot).all(axis=-1)
                for fi in range(len(clock)):
                    if np.isfinite(heel_dyn[fi]).all():
                        heel_pos[fi] = heel_dyn[fi].mean(axis=0)
                    else:
                        ok = static_ok & np.isfinite(foot_dyn[fi]).all(axis=-1)
                        heel_pos[fi] = foot_dyn[fi, ok].mean(axis=0) + f_rot[fi] @ (heel - foot[ok].mean(axis=0))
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

    def fit_pose(
        root: np.ndarray,
        target: np.ndarray,
        center: np.ndarray,
        seg_weights: np.ndarray | None = None,
        smooth_weight: float = 0.0,
        max_nfev: int = 50,
    ):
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
        if not result.success:
            result = least_squares(residual, result.x, bounds=(info.q_lo[fit], info.q_hi[fit]), ftol=1e-4, max_nfev=200)
        if not result.success:
            raise RuntimeError(f"Leg pose fit failed: {result.message}")
        previous = result.x
        residual(previous)

    fit_pose(pelvis_static, static_targets, static_centers)
    static_root = static_centers[:, 0].mean(axis=0) - pelvis_static @ pelvis_to_hips
    static_quat = Rotation.from_matrix(pelvis_static).as_quat(scalar_first=True)
    ground_offset = lowest_foot_point(model, static_root[None], static_quat[None], q[None])[0]
    root_pos[:, 2] -= ground_offset
    # Nudge the initial dynamic seed strictly off joint bounds (standing knees sit at q_lo = 0, which
    # traps scipy TRF's trust region for ~15 frames at the start of running clips).
    fit_margin = 0.05 * (info.q_hi[fit] - info.q_lo[fit])
    previous = np.clip(previous, info.q_lo[fit] + fit_margin, info.q_hi[fit] - fit_margin)
    for i, (root, target, center) in enumerate(zip(root_rotation, targets, hip_knee_ankle, strict=True)):
        data.qpos[:3] = root_pos[i]
        # Ignore corrupted marker-cluster orientations (e.g. QTM label swaps with >12 mm Kabsch RMS)
        # so fit_pose tracks clean joint-center bone vectors + continuity instead of flipping 180 deg.
        sw = (leg_rms[i] <= 0.012).astype(np.float64)
        fit_pose(root, target, center, seg_weights=sw, smooth_weight=0.05 if i > 0 else 0.0, max_nfev=200 if i == 0 else 50)
        joint_pos[i] = q
        relative = data.xmat[segment_ids].reshape(2, 3, 3, 3).swapaxes(-1, -2) @ target
        segment_error[i] = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(2, 3)
        # Compare to measured centers in the same reference frame; remove only the common pelvis translation.
        measured = center - center[:, 0].mean(axis=0)
        predicted = data.xpos[center_ids]
        predicted = predicted - predicted[:, 0].mean(axis=0)
        center_error[i] = np.linalg.norm(predicted - measured, axis=-1)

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
    joint_names = info.indep_names
    if shoe_artifacts is not None:
        foot_pos = np.stack([pos for pos, _ in shoe_targets], axis=1) + (root_pos - lab_pelvis)[:, None]
        # Each standing shoe already defines its own sole datum.
        foot_pos[:, :, 2] += ground_offset
        root_pos, joint_pos, joint_names, quality = project_shod(
            root_pos, Rotation.from_matrix(root_rotation @ rest_body).as_quat(scalar_first=True),
            joint_pos[:, fit], foot_pos, targets[:, :, 2], subject_scale=resolved_scale,
        )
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
            "position_anchor_markers": list(FOOT[LOWER_HEEL]),
            "uniform_reference_height_offset_m": shoe_height_offset,
            "shoe_sha256_right_then_left": {
                str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in shoe_artifacts
            },
            "joint_velocity_abs_p99_rad_s": float(np.percentile(np.abs(np.gradient(joint_pos, 1 / fps, axis=0)), 99)),
        }
        if shoe_mounts is not None:
            report["shod_projection"]["fixed_mounts_xyz_pitch_roll_yaw_right_then_left"] = shoe_mounts
    report_path = output.with_suffix(".qc.json")
    report_json = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, fps=fps, root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos,
                            joint_names=np.asarray(joint_names))
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write(report_json)
    return report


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
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists() or args.output.with_suffix(".qc.json").exists():
        parser.error("output must be a new .npz path with no existing .qc.json sidecar")
    report = import_clip(
        args.trial, args.output, args.start_frame, args.frames, args.belt_speed,
        tuple(args.shoe_artifacts) if args.shoe_artifacts else None, args.shoe_height_offset,
        zero_slip=args.zero_slip, subject_scale=args.subject_scale,
    )
    print(f"{args.output}: {report['frames']} frames at {report['fps']:g} Hz")
    print(f"QC: {args.output.with_suffix('.qc.json')}")


if __name__ == "__main__":
    main()

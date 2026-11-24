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
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors
from muscle_supermimic.tasks.tracking.scripts.retarget_myofullbody import lowest_foot_point
from muscle_supermimic.tasks.tracking.tracking_env_cfg import DECIMATION, TIMESTEP

SIDES = ("R", "L")
PELVIS = ("LASI", "RASI", "LPSI", "RPSI")
FOOT = ("CAL1", "CAL2", "CAL3", "MT1H", "MT5H")


def read_table(path: Path, signals: tuple[str, ...], axes: tuple[str, ...], kind: str, folder: str):
    """Read selected Visual3D signals with exact component and frame alignment."""
    with path.open(encoding="utf-8-sig") as stream:
        source, labels, kinds, folders, components = (
            stream.readline().rstrip("\r\n").split("\t") for _ in range(5)
        )
        if components[0] != "ITEM" or len({len(row) for row in (source, labels, kinds, folders, components)}) != 1:
            raise ValueError(f"{path}: invalid Visual3D header")
        columns = []
        for label in signals:
            for axis in axes:
                matches = [
                    i for i in range(1, len(labels))
                    if (labels[i], kinds[i], folders[i], components[i]) == (label, kind, folder, axis)
                ]
                if len(matches) != 1:
                    raise ValueError(f"{path}: expected one {kind}/{folder}/{label}/{axis} column")
                columns.append(matches[0])
        recordings = {source[i] for i in columns}
        if len(recordings) != 1 or "" in recordings:
            raise ValueError(f"{path}: selected signals must come from one recording")
        rows = np.genfromtxt(stream, delimiter="\t", usecols=(0, *columns), ndmin=2)
    if len(rows) < 2 or not np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1)):
        raise ValueError(f"{path}: expected consecutive ITEM numbers starting at one")
    return source[columns[0]], rows[:, 1:].reshape(len(rows), len(signals), len(axes))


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


def cluster_motion(static: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit proper rotations from the standing marker cluster to each dynamic frame."""
    reference = static - static.mean(axis=0)
    observed = motion - motion.mean(axis=-2, keepdims=True)
    u, s, vh = np.linalg.svd(observed.swapaxes(-1, -2) @ reference)
    if np.any(s[..., 1] < 1e-7):
        raise ValueError("A marker cluster is too close to collinear")
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    rotation = u @ vh
    error = np.linalg.norm(observed - reference @ rotation.swapaxes(-1, -2), axis=-1)
    return rotation, np.sqrt(np.mean(error**2, axis=-1))


def project_shod(
    root_pos: np.ndarray, root_body_quat: np.ndarray, reference: np.ndarray, foot_pos: np.ndarray, foot_rot: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Solve both locked-MTP foot poses together with a regularized pelvis translation."""
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    feet = [model.body(f"calcn_{side}").id for side in ("r", "l")]
    positions = np.empty_like(root_pos)
    joints = np.empty_like(reference)
    position_error = np.empty_like(foot_pos)
    rotation_error = np.empty(foot_pos.shape[:2])
    prior = np.array([0.0, 0.0, 0.045])
    lo = np.r_[[-0.045, -0.045, -0.04], info.q_lo]
    hi = np.r_[[0.045, 0.045, 0.135], info.q_hi]
    previous = np.r_[prior, reference[0]]

    def residual(x: np.ndarray, root: np.ndarray, angles: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
        data.qpos[:3] = root + x[:3]
        data.qpos[7:] = info.full_joint_pos(x[3:])[0]
        mujoco.mj_kinematics(model, data)
        current_rot = data.xmat[feet].reshape(2, 3, 3)
        return np.r_[
            ((data.xpos[feet] - target_pos) * np.array([2.0, 2.0, 6.0])).ravel(),
            (0.22 * (current_rot - target_rot)).ravel(),
            (x[:3] - prior) * np.array([0.45, 0.45, 0.28]),
            0.018 * (x[3:] - angles),
        ]

    for i, (root, quat, angles, target_pos, target_rot) in enumerate(
        zip(root_pos, root_body_quat, reference, foot_pos, foot_rot, strict=True)
    ):
        data.qpos[3:7] = quat
        args = (root, angles, target_pos, target_rot)
        result = least_squares(residual, np.clip(previous, lo, hi), args=args, bounds=(lo, hi), ftol=1e-5, max_nfev=55)
        if not result.success:
            raise RuntimeError(f"Shod pose fit failed at clip frame {i}: {result.message}")
        previous = result.x
        residual(previous, *args)
        positions[i] = data.qpos[:3]
        joints[i] = previous[3:]
        position_error[i] = data.xpos[feet] - target_pos
        delta = data.xmat[feet].reshape(2, 3, 3).swapaxes(-1, -2) @ target_rot
        rotation_error[i] = np.rad2deg(Rotation.from_matrix(delta).magnitude())

    quality = {
        "position_p95_absolute_error_mm": (1000 * np.percentile(np.abs(position_error), 95, axis=0)).tolist(),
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
) -> dict:
    if not np.isfinite(shoe_height_offset) or (shoe_artifacts is None and shoe_height_offset != 0.0):
        raise ValueError("A finite shoe height offset requires both shoe artifacts")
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
        signal_source, values = read_table(trial / filename, names, axes, kind, folder)
        if filename.startswith("motion"):
            if len(values) != len(time) or signal_source != source:
                raise ValueError(f"{filename}: kinematics do not match the motion clock's trial")
            values = values[window]
        elif static_record is None:
            static_record = (signal_source, len(values))
        elif static_record != (signal_source, len(values)):
            raise ValueError("Static markers and joint centers must come from the same calibration trial")
        if not np.isfinite(values).all():
            raise ValueError(f"{filename}: selected frames contain missing or nonfinite kinematics")
        tables[filename] = values @ to_world.T
        files.append(filename)

    dynamic = tables["motion_processed_targets.txt"]
    static = np.median(tables["static_all_targets.txt"], axis=0)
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

    model = mshuman700.compiled_model(locomotion=True)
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
        foot_forward = foot[3:].mean(axis=0) - foot[:3].mean(axis=0)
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
            shoe = load_foot_shoe(shoe_artifacts[i], side)
            anchors = mounted_anchors(shoe, side, (0.0, 0.0, 0.0))
            static_rotation = static_targets[i, 2]
            static_calcn = ankle + foot_frame @ (data.xpos[segment_ids[i, 2]] - rest_ankle)
            sole_z = float((anchors @ static_rotation.T)[:, 2].min() + static_calcn[2])
            foot_pos = dynamic[:, foot_cols].mean(axis=1) + rotations[3 + 3 * i] @ (static_calcn - foot.mean(axis=0))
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

    def fit_pose(root: np.ndarray, target: np.ndarray, center: np.ndarray):
        nonlocal previous
        data.qpos[3:7] = Rotation.from_matrix(root @ rest_body).as_quat(scalar_first=True)
        directions = unit(np.diff(center, axis=1))

        def residual(angles: np.ndarray) -> np.ndarray:
            q[fit] = angles
            data.qpos[7:] = info.full_joint_pos(q)[0]
            mujoco.mj_kinematics(model, data)
            body_rot = data.xmat[segment_ids].reshape(2, 3, 3, 3)
            bone_dir = unit(np.diff(data.xpos[center_ids], axis=1))
            return np.concatenate(((body_rot - target).ravel(), 2.0 * (bone_dir - directions).ravel()))

        result = least_squares(residual, previous, bounds=(info.q_lo[fit], info.q_hi[fit]), ftol=1e-5, max_nfev=50)
        if not result.success:
            raise RuntimeError(f"Leg pose fit failed: {result.message}")
        previous = result.x
        residual(previous)

    fit_pose(pelvis_static, static_targets, static_centers)
    static_root = static_centers[:, 0].mean(axis=0) - pelvis_static @ pelvis_to_hips
    static_quat = Rotation.from_matrix(pelvis_static).as_quat(scalar_first=True)
    ground_offset = lowest_foot_point(model, static_root[None], static_quat[None], q[None])[0]
    root_pos[:, 2] -= ground_offset
    for i, (root, target, center) in enumerate(zip(root_rotation, targets, hip_knee_ankle, strict=True)):
        data.qpos[:3] = root_pos[i]
        fit_pose(root, target, center)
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
            joint_pos[:, fit], foot_pos, targets[:, :, 2],
        )
        root_pos[:, 2] += shoe_height_offset
        report["model"] = "MS-Human-700 Locomotion Digital Shoe"
        report["pre_projection_qc"] = {
            key: report.pop(key) for key in (
                "segment_median_error_deg", "segment_p95_error_deg", "joint_center_p95_error_mm_hip_knee_ankle_right_then_left",
                "lowest_foot_height_m_p01_p50_p99", "foot_below_minus_10mm_fraction", "joint_limit_fraction",
            )
        }
        report["shod_projection"] = {
            **quality,
            "standing_sole_z_in_lab_m_right_then_left": [z for _, z in shoe_targets],
            "uniform_reference_height_offset_m": shoe_height_offset,
            "shoe_sha256_right_then_left": {
                str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in shoe_artifacts
            },
            "joint_velocity_abs_p99_rad_s": float(np.percentile(np.abs(np.gradient(joint_pos, 1 / fps, axis=0)), 99)),
        }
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
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists() or args.output.with_suffix(".qc.json").exists():
        parser.error("output must be a new .npz path with no existing .qc.json sidecar")
    report = import_clip(
        args.trial, args.output, args.start_frame, args.frames, args.belt_speed,
        tuple(args.shoe_artifacts) if args.shoe_artifacts else None, args.shoe_height_offset,
    )
    print(f"{args.output}: {report['frames']} frames at {report['fps']:g} Hz")
    print(f"QC: {args.output.with_suffix('.qc.json')}")


if __name__ == "__main__":
    main()

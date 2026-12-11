"""Attach measured vertical force targets to a calibrated Visual3D motion clip."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.scripts.import_visual3d import (
    FOOT,
    LOWER_HEEL,
    _cluster_motion_robust,
    _predict_rigid_point,
    lab_rotation,
    read_table,
    segment_frame,
)


def _calibrate_horizontal_shear(
    analog: np.ndarray,
    force: np.ndarray,
    horizontal: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Detect 2x horizontal amplifier gain and remove steady-state DC shear tare offset.

    In steady-state level treadmill running across complete stances:
    - The dimensionless AP braking/propulsion impulse ratio R_AP = 0.5*int|Fx-mean| / int(Fz)
      lies in [0.054, 0.068] with peak |Fx|/Fz in [0.11, 0.16]; a 2x horizontal force-plate
      amplifier gain mismatch doubles both to [0.119, 0.141] and [0.22, 0.35] while Fz stays 1x.
    - Over paired bilateral stances, net AP and ML horizontal force must average to zero, so
      any nonzero mean over an even number of interior stances is a force-plate DC tare offset.
    """
    loaded = np.flatnonzero(force > 50.0)
    groups = np.split(loaded, np.flatnonzero(np.diff(loaded) > 8) + 1) if len(loaded) else []
    valid_groups = []
    r_aps, pk_rats = [], []
    for g in groups:
        if len(g) < 10 or g[0] == 0 or g[-1] == len(analog) - 1:
            continue
        dur = float(analog[g[-1]] - analog[g[0]])
        if not 0.100 <= dur <= 0.330:
            continue
        fzg = force[g]
        hxg = horizontal[g, 0]
        if not (np.isfinite(fzg).all() and np.isfinite(horizontal[g]).all()):
            continue
        imp_z = float(np.sum(fzg))
        max_z = float(np.max(fzg))
        if imp_z <= 1e-6 or max_z <= 1e-6:
            continue
        hx0 = hxg - float(np.mean(hxg))
        r_aps.append(0.5 * float(np.sum(np.abs(hx0))) / imp_z)
        pk_rats.append(float(np.max(np.abs(hx0))) / max_z)
        valid_groups.append(g)

    if len(valid_groups) < 4:
        return horizontal.copy(), {
            "horizontal_gain_divisor": 1.0,
            "horizontal_ap_impulse_ratio": round(float(np.median(r_aps)), 4) if r_aps else None,
            "horizontal_peak_ratio": round(float(np.median(pk_rats)), 4) if pk_rats else None,
            "horizontal_tare_offset_n_ap_ml": [0.0, 0.0],
            "horizontal_calibration_stances": len(valid_groups),
        }

    med_r_ap = float(np.median(r_aps))
    med_pk_rat = float(np.median(pk_rats))
    gain_divisor = 2.0 if (med_r_ap > 0.095 and med_pk_rat > 0.20) else 1.0
    cal = horizontal / gain_divisor

    n_even = 2 * (len(valid_groups) // 2)
    idx_even = np.concatenate(valid_groups[:n_even])
    dc_xy = np.mean(cal[idx_even], axis=0)
    loaded_mask = force > 50.0
    cal = np.where(loaded_mask[:, None], cal - dc_xy[None, :], cal)
    return cal, {
        "horizontal_gain_divisor": gain_divisor,
        "horizontal_ap_impulse_ratio": round(med_r_ap, 4),
        "horizontal_peak_ratio": round(med_pk_rat, 4),
        "horizontal_tare_offset_n_ap_ml": [round(float(dc_xy[0]), 2), round(float(dc_xy[1]), 2)],
        "horizontal_calibration_stances": n_even,
    }


def prepare(
    clip: Path, output: Path, *, full_contact: bool = False, force_source: Path | None = None
) -> dict:
    if output.resolve() == clip.resolve() or output.suffix != ".npz":
        raise ValueError("Choose a separate .npz output for the force-supervised clip")
    if force_source is not None:
        force_source = force_source.resolve()
    qc_path = clip.with_suffix(".qc.json")
    qc = json.loads(qc_path.read_text(encoding="utf-8-sig"))
    trial = Path(qc["source_trial"])
    manifest_path = trial / "visual3d_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    up = manifest["up_axis"]
    if (manifest["time_units"], manifest["marker_units"], manifest["cop_units"], manifest["force_units"]) != (
        "s", "m", "m", "N",
    ) or up not in ("+Z", "-Z"):
        raise ValueError("Expected seconds, metres, newtons and a vertical Z axis")
    inputs = [clip, qc_path, manifest_path]

    def read(filename, signals, axes, kind, folder="ORIGINAL", *, allow_missing: bool = False):
        path = filename if isinstance(filename, Path) else (trial / filename)
        inputs.append(path)
        return read_table(path, signals, axes, kind, folder, allow_missing=allow_missing)

    name, point = read(manifest.get("marker_time_file", "motion_time.txt"), ("TIME",), ("0",), "FRAME_NUMBERS")
    analog_name, analog = read(
        manifest.get("analog_time_file", "motion_analog_time.txt"), ("ANALOGTIME",), ("0",), "FRAME_NUMBERS"
    )
    force_name, force = read("FORCE/motion_FP1_Z.txt", ("FP1",), ("Z",), "FORCE")
    shear = []
    if full_contact:
        if force_source is not None:
            for filename in (manifest.get("analog_time_file", "motion_analog_time.txt"), "FORCE/motion_FP1_Z.txt"):
                archived = force_source / filename
                if archived.read_bytes() != (trial / filename).read_bytes():
                    raise ValueError(f"{archived}: archived clock or vertical force differs from the calibrated source")
                inputs.append(archived)
        for axis in "XY":
            shear_name, values = read((force_source or trial) / f"FORCE/motion_FP1_{axis}.txt", ("FP1",), (axis,), "FORCE")
            if shear_name != name or len(values) != len(analog):
                raise ValueError(f"{trial}: horizontal force clock or recording mismatch")
            shear.append(values[:, 0, 0])
    cop = []
    for axis in ("X", "Y"):
        cop_name, values = read(f"COFP/motion_FP1_{axis}.txt", ("FP1",), (axis,), "COFP")
        if cop_name != name or len(values) != len(analog):
            raise ValueError(f"{trial}: center of pressure clock or recording mismatch")
        cop.append(values[:, 0, 0])
    cop = np.column_stack(cop)
    feet = tuple(side + marker for side in "RL" for marker in (*FOOT, "TOE"))
    feet_name, markers = read(
        "motion_processed_targets.txt", feet, ("X", "Y", "Z"), "TARGET", "PROCESSED", allow_missing=True
    )
    if not name == analog_name == force_name == feet_name or len(analog) != len(force) or len(point) != len(markers):
        raise ValueError(f"{trial}: force and motion exports do not share the same recording and clocks")
    point, analog, force = point[:, 0, 0], analog[:, 0, 0], force[:, 0, 0]
    if up == "-Z":
        force = -force
    for clock in (point, analog):
        if not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
            raise ValueError(f"{trial}: expected increasing finite timestamps")
    centroids = np.nanmean(markers.reshape(len(point), 2, len(FOOT) + 1, 3), axis=2)
    z_floor = float(np.nanpercentile(centroids[..., 2], 5))
    cop_3d = np.column_stack((cop, np.full(len(cop), z_floor, dtype=cop.dtype)))
    with np.load(clip, allow_pickle=False) as data:
        motion = dict(data)
    frames = len(motion["root_pos"])
    start_frame = qc["source_start_frame_zero_based"]
    time = qc["source_time_s"][0] + np.arange(frames) / float(motion["fps"])
    if (
        start_frame < 0 or start_frame + frames > len(point)
        or not np.allclose(time, point[start_frame:start_frame + frames], rtol=0, atol=1e-5)
        or time[0] < analog[0] or time[-1] > analog[-1]
    ):
        raise ValueError(f"{clip}: clip and plate timestamps do not cover the same source frames")
    scale_cfg = qc.get("subject_scale")
    shear_diag: dict = {}
    if full_contact:
        axes = ("X", "Y", "Z")
        to_world = lab_rotation(manifest["forward_axis"], up)
        horizontal = np.column_stack(shear) @ to_world[:2, :2].T
        horizontal, shear_diag = _calibrate_horizontal_shear(analog, force, horizontal)
        cop_world = cop @ to_world[:2, :2].T
        foot_markers = tuple(side + marker for side in "RL" for marker in FOOT)
        dynamic_name, dynamic = read(
            "motion_processed_targets.txt", foot_markers, axes, "TARGET", "PROCESSED", allow_missing=True
        )
        static_name, static = read("static_all_targets.txt", foot_markers, axes, "TARGET")
        ankle_name, ankles = read("static_joint_centers.txt", ("RANKLE", "LANKLE"), axes, "LINK_MODEL_BASED")
        if dynamic_name != name or len(dynamic) != len(point) or (static_name, len(static)) != (ankle_name, len(ankles)):
            raise ValueError(f"{trial}: calcaneus landmarks do not match the motion and static calibration")
        dynamic = (dynamic[start_frame:start_frame + frames] @ to_world.T).reshape(frames, 2, len(FOOT), 3)
        static = np.median(static @ to_world.T, axis=0).reshape(2, len(FOOT), 3)
        ankles = np.median(ankles @ to_world.T, axis=0)
        model = mshuman700.compiled_model(locomotion=True, subject_scale=scale_cfg)
        info, pose = ModelInfo(model), mujoco.MjData(model)
        pose.qpos[7:] = info.full_joint_pos(model.qpos0[model.jnt_qposadr[info.indep_ids]])[0]
        mujoco.mj_kinematics(model, pose)
        heel_xy = []
        up_world = np.array([0.0, 0.0, 1.0])
        lower_heel = qc.get("shod_projection", {}).get("position_anchor_markers") == list(FOOT[LOWER_HEEL])
        heel_markers = LOWER_HEEL if lower_heel else slice(0, 3)
        origin_markers = LOWER_HEEL if lower_heel else slice(None)
        for side, suffix in enumerate("rl"):
            foot = static[side]
            forward = foot[3:].mean(axis=0) - foot[heel_markers].mean(axis=0)
            foot_frame = segment_frame(np.cross(up_world, forward), up_world)
            offset = pose.xpos[model.body(f"calcn_{suffix}").id] - pose.xpos[model.body(f"talus_{suffix}").id]
            static_heel = ankles[side] + foot_frame @ offset
            rotation, _, weights = _cluster_motion_robust(foot, dynamic[:, side])
            origin = dynamic[:, side, origin_markers].mean(axis=1)
            if np.isfinite(origin).all():
                heel_pos = origin + rotation @ (static_heel - foot[origin_markers].mean(axis=0))
            else:
                heel_rigid = _predict_rigid_point(foot, dynamic[:, side], weights, rotation, static_heel)
                origin_ok = np.isfinite(origin).all(axis=-1, keepdims=True)
                heel_pos = np.where(origin_ok, np.nan_to_num(origin) + rotation @ (static_heel - foot[origin_markers].mean(axis=0)), heel_rigid)
            heel_xy.append(heel_pos[:, :2])
        vector = np.zeros((frames, 2, 3), dtype=np.float32)
        cop_target = np.zeros((frames, 2, 2), dtype=np.float32)
        cop_valid = np.zeros((frames, 2), dtype=bool)
        # Optional unnormalized Visual3D joint moments (LAB frame, N*m; stored as external torque = -V3D internal moment).
        moments_path = trial / "motion_joint_moments.txt"
        ank_mom, knee_mom, mom_valid = None, None, None
        if moments_path.is_file():
            m_name, m_raw = read(
                moments_path,
                ("RAnkleMoment", "LAnkleMoment", "RKneeMoment", "LKneeMoment"),
                axes,
                "LINK_MODEL_BASED",
                "ORIGINAL",
            )
            if m_name != name or len(m_raw) != len(point):
                raise ValueError(f"{moments_path}: recording or frame mismatch")
            m_world = -(m_raw[start_frame : start_frame + frames] @ to_world.T)
            ank_mom = np.zeros((frames, 2, 3), dtype=np.float32)
            knee_mom = np.zeros((frames, 2, 3), dtype=np.float32)
            mom_valid = np.zeros((frames, 2), dtype=bool)
            m_src_ank = m_world[:, 0:2]
            m_src_knee = m_world[:, 2:4]
    target = np.zeros((frames, 2), dtype=np.float32)
    valid = np.zeros_like(target, dtype=bool)
    counts = [0, 0]
    loaded = np.flatnonzero(force > 50.0)
    for group in np.split(loaded, np.flatnonzero(np.diff(loaded) > 8) + 1):
        if not len(group):
            continue
        start, stop = analog[group[[0, -1]]]
        if (
            group[0] == 0
            or group[-1] == len(analog) - 1
            or stop < time[0]
            or start > time[-1]
            or not 0.100 <= stop - start <= 0.330
        ):
            continue
        measured = (time >= start - 0.001) & (time <= stop + 0.001)
        if not np.any(measured):
            continue
        # Apply 3D foot-to-CoP distance (using floor Z) so a fast overhead swing foot never steals mid-stance frames.
        peak = group[force[group] > 0.5 * np.max(force[group])]
        centers = np.stack([np.interp(analog[peak], point, c) for c in centroids.reshape(len(point), 6).T], axis=-1)
        centers = centers.reshape(-1, 2, 3)
        distances_3d = np.linalg.norm(centers - cop_3d[peak, None], axis=-1)
        distances_xy = np.linalg.norm(centers[..., :2] - cop[peak, None], axis=-1)
        fin = np.isfinite(distances_3d).all(axis=1)
        distances_3d, distances_xy = distances_3d[fin], distances_xy[fin]
        if len(distances_3d) < 20:
            continue
        median_3d = np.median(distances_3d, axis=0)
        median_xy = np.median(distances_xy, axis=0)
        side = int(np.argmin(median_3d))
        agreement = float((np.argmin(distances_3d, axis=1) == side).mean())
        if median_xy[side] > 0.145 or median_3d[1 - side] - median_3d[side] < 0.035 or agreement < 0.95:
            continue
        values = np.interp(time[measured], analog, force)
        if not np.isfinite(values).all():
            continue
        target[measured, side] = values.clip(min=0)
        valid[measured, side] = True
        if full_contact:
            shear_values = np.stack([np.interp(time[measured], analog, axis) for axis in horizontal.T], axis=-1)
            if not np.isfinite(shear_values).all():
                raise ValueError(f"{trial}: nonfinite horizontal forces during a labeled stance")
            vector[measured, side, :2] = shear_values
            vector[measured, side, 2] = target[measured, side]
            cop_xy = np.stack([np.interp(time[measured], analog, axis) for axis in cop_world.T], axis=-1)
            cop_xy -= heel_xy[side][measured]  # common treadmill translation cancels in this offset
            cop_ok = np.isfinite(cop_xy).all(axis=1) & (values >= 50.0)
            cop_target[measured, side] = np.where(cop_ok[:, None], cop_xy, 0.0)
            cop_valid[measured, side] = cop_ok
            if ank_mom is not None:
                a_ok = np.isfinite(m_src_ank[measured, side]).all(axis=1) & np.isfinite(m_src_knee[measured, side]).all(axis=1)
                ank_mom[measured, side] = np.where(a_ok[:, None], m_src_ank[measured, side], 0.0)
                knee_mom[measured, side] = np.where(a_ok[:, None], m_src_knee[measured, side], 0.0)
                mom_valid[measured, side] = a_ok
        counts[side] += 1
    if not valid.any():
        raise ValueError(f"{clip}: no confidently assigned plate stances")
    motion.update(grf_z_n=target, grf_z_valid=valid)
    if full_contact:
        if not cop_valid.any():
            raise ValueError(f"{clip}: no valid center-of-pressure samples")
        motion.update(grf_xyz_n=vector, cop_xy_m=cop_target, cop_valid=cop_valid)
        if ank_mom is not None and mom_valid.any():
            motion.update(ankle_moment_nm=ank_mom, knee_moment_nm=knee_mom, moment_valid=mom_valid)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **motion)
    report = {
        "clip": str(clip), "output": str(output), "order": ["right", "left"],
        "source_time_s": [float(time[0]), float(time[-1])], "fps": float(motion["fps"]),
        "stances": counts, "valid_samples": valid.sum(axis=0).tolist(),
        "peak_n": target.max(axis=0).tolist(),
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
    }
    if full_contact:
        report.update(force_axes=["AP", "ML", "vertical"], cop_origin="marker-registered calcaneus",
                      cop_axes=["AP", "ML"], cop_valid_samples=cop_valid.sum(axis=0).tolist(),
                      **shear_diag)
    output.with_suffix(".grf.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="calibrated clip with its original .qc.json alongside it")
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-contact", action="store_true", help="include signed AP/ML forces and CoP")
    parser.add_argument("--force-source", type=Path, help="alternate raw export containing the complete force channels")
    args = parser.parse_args()
    result = prepare(args.clip, args.output, full_contact=args.full_contact, force_source=args.force_source)
    print(f"{result['output']}: {result['stances']} right/left stances, {result['valid_samples']} labeled samples")

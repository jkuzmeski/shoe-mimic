"""Attach measured vertical force targets to a calibrated Visual3D motion clip."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from muscle_supermimic.tasks.tracking.scripts.import_visual3d import FOOT, read_table


def prepare(clip: Path, output: Path) -> dict:
    if output.resolve() == clip.resolve() or output.suffix != ".npz":
        raise ValueError("Choose a separate .npz output for the force-supervised clip")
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

    def read(filename, signals, axes, kind, folder="ORIGINAL"):
        path = trial / filename
        inputs.append(path)
        return read_table(path, signals, axes, kind, folder)

    name, point = read(manifest.get("marker_time_file", "motion_time.txt"), ("TIME",), ("0",), "FRAME_NUMBERS")
    analog_name, analog = read(
        manifest.get("analog_time_file", "motion_analog_time.txt"), ("ANALOGTIME",), ("0",), "FRAME_NUMBERS"
    )
    force_name, force = read("FORCE/motion_FP1_Z.txt", ("FP1",), ("Z",), "FORCE")
    cop = []
    for axis in ("X", "Y"):
        cop_name, values = read(f"COFP/motion_FP1_{axis}.txt", ("FP1",), (axis,), "COFP")
        if cop_name != name or len(values) != len(analog):
            raise ValueError(f"{trial}: center of pressure clock or recording mismatch")
        cop.append(values[:, 0, 0])
    cop = np.column_stack(cop)
    feet = tuple(side + marker for side in "RL" for marker in (*FOOT, "TOE"))
    feet_name, markers = read("motion_processed_targets.txt", feet, ("X", "Y"), "TARGET", "PROCESSED")
    if not name == analog_name == force_name == feet_name or len(analog) != len(force) or len(point) != len(markers):
        raise ValueError(f"{trial}: force and motion exports do not share the same recording and clocks")
    point, analog, force = point[:, 0, 0], analog[:, 0, 0], force[:, 0, 0]
    if up == "-Z":
        force = -force
    for clock in (point, analog):
        if not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
            raise ValueError(f"{trial}: expected increasing finite timestamps")
    centroids = markers.reshape(len(point), 2, len(FOOT) + 1, 2).mean(axis=2)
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
    target = np.zeros((frames, 2), dtype=np.float32)
    valid = np.zeros_like(target, dtype=bool)
    counts = [0, 0]
    loaded = np.flatnonzero(force > 50.0)
    for group in np.split(loaded, np.flatnonzero(np.diff(loaded) > 8) + 1):
        if not len(group):
            continue
        start, stop = analog[group[[0, -1]]]
        if start < time[0] or stop > time[-1] or not 0.100 <= stop - start <= 0.330:
            continue
        # Apply the same plate-side checks as the prescribed-pose force fit.
        peak = group[force[group] > 0.5 * np.max(force[group])]
        centers = np.stack([np.interp(analog[peak], point, c) for c in centroids.reshape(len(point), 4).T], axis=-1)
        distances = np.linalg.norm(centers.reshape(-1, 2, 2) - cop[peak, None], axis=-1)
        distances = distances[np.isfinite(distances).all(axis=1)]
        if len(distances) < 20:
            continue
        median = np.median(distances, axis=0)
        side = int(np.argmin(median))
        agreement = float((np.argmin(distances, axis=1) == side).mean())
        if median[side] > 0.145 or median[1 - side] - median[side] < 0.035 or agreement < 0.95:
            continue
        measured = (time >= start - 0.001) & (time <= stop + 0.001)
        values = np.interp(time[measured], analog, force)
        if not np.isfinite(values).all():
            continue
        target[measured, side] = values.clip(min=0)
        valid[measured, side] = True
        counts[side] += 1
    if not valid.any():
        raise ValueError(f"{clip}: no confidently assigned plate stances")
    motion.update(grf_z_n=target, grf_z_valid=valid)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **motion)
    report = {
        "clip": str(clip), "output": str(output), "order": ["right", "left"],
        "source_time_s": [float(time[0]), float(time[-1])], "fps": float(motion["fps"]),
        "stances": counts, "valid_samples": valid.sum(axis=0).tolist(),
        "peak_n": target.max(axis=0).tolist(),
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
    }
    output.with_suffix(".grf.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="calibrated clip with its original .qc.json alongside it")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = prepare(args.clip, args.output)
    print(f"{result['output']}: {result['stances']} right/left stances, {result['valid_samples']} labeled samples")

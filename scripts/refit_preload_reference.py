"""Rebuild the FR3 references with frozen plantar mounts and fit ground contact."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from muscle_supermimic.assets.robots.mshuman700 import compiled_model
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, load_plantar_contact
from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import _clip_kinematics, evaluate_mount_candidates
from muscle_supermimic.tasks.tracking.scripts.import_visual3d import import_clip
from prepare_grf_reference import prepare


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def retarget_window(qc_path, rel, output, artifacts, mounts, scale):
    old = read_json(qc_path)
    retargeted = output / "retargeted" / rel
    qc = retargeted.with_suffix(".qc.json")
    if retargeted.is_file() and qc.is_file():
        result = read_json(qc)
        if result["shod_projection"]["fixed_mounts_xyz_pitch_roll_yaw_right_then_left"] != [list(m) for m in mounts]:
            raise ValueError(f"Existing clip has a different shoe mount: {retargeted}")
    else:
        speed = None if old["belt_speed_source"] == "manifest" else old["belt_speed_m_s"]
        result = import_clip(Path(old["source_trial"]), retargeted, old["source_start_frame_zero_based"], old["frames"],
                             speed, artifacts, subject_scale=scale, shoe_mounts=mounts)
    force = output / "force-reference" / rel
    if force.is_file() and force.with_suffix(".grf.json").is_file():
        force_report = read_json(force.with_suffix(".grf.json"))
    else:
        force_report = prepare(retargeted, force, full_contact=True)
    return str(rel), result["shod_projection"], force_report["stances"]


def fit_contact(output, bundle, mounts, rels):
    config = bundle["shoe_mount"]
    model = compiled_model(locomotion=True, digital_shoes=True, subject_scale=bundle["subject_scale"])
    info = ModelInfo(model)
    dt = .0005
    shoes, setups = {}, {}
    for side, word in (("r", "right"), ("l", "left")):
        shoes[side] = load_foot_shoe(config[f"{word}_artifact"], side)
        setups[side] = load_plantar_contact(config[f"{word}_plantar_contact"], shoes[side], mounts[side])

    def read_clip(rel):
        with np.load(output / "force-reference" / rel, allow_pickle=False) as archive:
            return dict(archive)

    def evaluate(kinematics, mm, bf, mu):
        shifted = [dict(k, poses=k["poses"].copy(), talus_pos=k["talus_pos"].copy()) for k in kinematics]
        for kin in shifted:
            kin["poses"][:, :, 2] -= mm * .001
            kin["talus_pos"][:, :, 2] -= mm * .001
        sides = {s: evaluate_mount_candidates(model, shoes[s], s, shifted, [mounts[s]], bf=bf, mu=mu,
                                             nd=config["normal_damping"], dt=dt, top_contact=setups[s],
                                             report_substep_peak=True)[0] for s in ("r", "l")}
        # Optimize force and plate-derived moments. The substep term guards
        # against large narrow peaks that the 200 Hz trials can miss.
        error = []
        for r in sides.values():
            peak_excess = max(0., r["substep_max_positive_excess_n"] - 150.)
            error.append(np.mean(np.square(r["rmse_n"])) + np.mean(np.square(np.asarray(r["moment_xy_rmse_nm"]) / .1))
                         + .25 * peak_excess**2)
        return {"reference_lowering_mm": mm, "bristle_shear_fraction": bf, "friction": mu,
                "objective_n": float(np.sqrt(np.mean(error))), "sides": sides}

    train = [r for r in rels if r.parts[0] == "train"]
    holdout = [r for r in rels if r.parts[0] == "held-out"]
    train_kin = [_clip_kinematics(model, info, read_clip(r), dt) for r in train]
    bf0, mu0 = config["bristle_shear_fraction"], config["friction"]
    rows = []
    visited = set()

    def run_grid(candidates):
        for mm, bf, mu in candidates:
            key = float(mm), float(bf), float(mu)
            if key in visited:
                continue
            visited.add(key)
            row = evaluate(train_kin, *key)
            rows.append(row)
            print("FR3_1", key, "score", round(row["objective_n"], 1),
                  "vertical RMSE", [round(row["sides"][s]["fz_rmse_n"]) for s in ("r", "l")], flush=True)
        return min(rows, key=lambda r: r["objective_n"])

    best = run_grid((mm, bf0, mu0) for mm in range(-8, 41, 2))
    height = best["reference_lowering_mm"]
    best = run_grid((height, bf, mu) for bf, mu in product((.08, bf0, .30), (.60, mu0, 1.)))
    height, bf, mu = best["reference_lowering_mm"], best["bristle_shear_fraction"], best["friction"]
    best = run_grid((mm, bf, mu) for mm in np.arange(max(-8., height-2.), min(40., height+2.)+.01, .5))
    height, bf, mu = best["reference_lowering_mm"], best["bristle_shear_fraction"], best["friction"]

    # The held-out trial is opened only after freezing the parameters.
    eval_kin = [_clip_kinematics(model, info, read_clip(r), dt) for r in holdout]
    baseline_eval = evaluate(eval_kin, 0., bf0, mu0)
    frozen_eval = evaluate(eval_kin, height, bf, mu)
    written = []
    for rel in rels:
        clip = read_clip(rel)
        clip["root_pos"][:, 2] -= height * .001
        dest = output / "calibrated" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **clip)
        written.append(str(dest))
    (output / "train.txt").write_text("\n".join((Path("calibrated") / r).as_posix() for r in train) + "\n", encoding="utf-8")
    final_config = dict(config, bristle_shear_fraction=bf, friction=mu)
    summary = {**bundle, "shoe_mount": final_config, "reference_lowering_mm": height,
               "fit_objective": "3D force and xy plate moment RMSE with an excess-peak penalty at the physics timestep",
               "fit_windows": [str(r) for r in train], "held_out_windows": [str(r) for r in holdout],
               "fit_sweep": rows, "fit": best, "held_out_before_fit": baseline_eval, "held_out": frozen_eval,
               "calibrated_clips": written}
    write_json(output / "summary.json", summary)
    print("selected", height, bf, mu, "held-out results", frozen_eval, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preload_summary", type=Path)
    parser.add_argument("previous_retargeted", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retarget-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    preload = read_json(args.preload_summary)
    registration = read_json(preload["source_registration"])
    source = read_json(registration["source_mount"])
    config = source["shoe_mount"].copy()
    mount_by_side = {}
    hashes = {}
    axes = ("pitch", "roll", "yaw")
    for side, word in (("r", "right"), ("l", "left")):
        path = args.preload_summary.resolve().with_name(f"{word}-contacts.npz")
        with np.load(path, allow_pickle=False) as archive:
            mount = tuple(archive["mount"].tolist())
        if list(mount) != preload["sides"][word]["mount"]:
            raise ValueError(f"{path}: contact map differs from the validated mount")
        mount_by_side[side] = mount
        config[f"{word}_offset_m"] = mount[:3]
        for axis, angle in zip(axes, mount[3:], strict=True):
            config[f"{word}_{axis}_deg"] = angle
        config[f"{word}_plantar_contact"] = str(path)
        hashes[word] = hashlib.sha256(path.read_bytes()).hexdigest()
    artifacts = tuple(Path(config[f"{word}_artifact"]) for word in ("right", "left"))
    mounts = tuple(mount_by_side[s] for s in ("r", "l"))
    scale = source["subject_scale"]
    files = sorted(args.previous_retargeted.rglob("*.qc.json"))
    rels = [qc.relative_to(args.previous_retargeted).with_suffix("").with_suffix(".npz") for qc in files]
    if not any(r.parts[0] == "held-out" for r in rels) or not any(r.parts[0] == "train" for r in rels):
        raise ValueError("Expected both training and held-out reference windows")
    windows = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(retarget_window, q, r, output, artifacts, mounts, scale) for q, r in zip(files, rels, strict=True)]
        for job in jobs:
            filename, qc, stances = job.result()
            windows[filename] = {"retarget_qc": qc, "force_stances": stances}
            print("retargeted", filename, "stance counts", stances, flush=True)
    bundle = {"subject_scale": scale, "shoe_mount": config, "preload_summary": str(args.preload_summary.resolve()),
              "validated_preload_n_combined": preload["validated_preload_n_combined"], "contact_map_sha256": hashes,
              "windows": windows}
    write_json(output / "retargeting.json", bundle)
    if not args.retarget_only:
        fit_contact(output, bundle, mount_by_side, rels)


if __name__ == "__main__":
    main()

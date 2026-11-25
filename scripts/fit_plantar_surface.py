"""Register a FeetFinder plantar template to F01 and replay FR3 contact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, TOP_PRESSED
from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mount_rotation, mounted_anchors
from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import _clip_kinematics, evaluate_mount_candidates
from muscle_supermimic.tasks.tracking.scripts.import_visual3d import lab_rotation, read_table, segment_frame
from seat_shoe import GAP_M, clearance, plantar_capsules, plantar_lower_z, seat, top_grid


# Approximate projected landmarks on the detailed FeetFinder template, read
# from the plantar raster. Its +X runs heel to toe and the hallux is at -Y.
TEMPLATE_LANDMARKS_M = 0.001 * np.array([[4., 7.], [191., -38.], [159., 46.]])
TEMPLATE_PAD_M = 0.001 * np.array([[40., 7.], [182., -18.], [169., 18.]])


def register_plantar(model, data, side, static_trial, raster, inset_m):
    prefix = side.upper()
    manifest = json.loads((static_trial / "visual3d_manifest.json").read_text(encoding="utf-8-sig"))
    to_world = lab_rotation(manifest["forward_axis"], manifest["up_axis"])
    labels = tuple(prefix + label for label in ("CAL2", "CAL3", "MT1H", "MT5H"))
    _, markers = read_table(static_trial / "static_all_targets.txt", labels, ("X", "Y", "Z"), "TARGET", "ORIGINAL")
    _, ankle = read_table(static_trial / "static_joint_centers.txt", (prefix + "ANKLE",), ("X", "Y", "Z"),
                          "LINK_MODEL_BASED", "ORIGINAL")
    markers = np.median(markers, axis=0) @ to_world.T
    ankle = np.median(ankle[:, 0], axis=0) @ to_world.T
    heel = markers[:2].mean(axis=0)
    up = np.array([0., 0., 1.])
    frame = segment_frame(np.cross(up, markers[2:].mean(axis=0) - heel), up)
    neutral = (np.vstack((heel, markers[2:])) - ankle) @ frame + data.body(f"talus_{side}").xpos
    target = neutral[:, :2].copy()
    transverse = target[1] - target[2]
    transverse /= np.linalg.norm(transverse)
    target[1] -= inset_m * transverse
    target[2] += inset_m * transverse

    # Mirror the left template for the right foot. Affine XY registration
    # matches the projected landmarks without treating marker height as skin.
    handedness = np.array([1., -1. if side == "r" else 1.])
    source = TEMPLATE_LANDMARKS_M * handedness
    transform = np.linalg.solve(np.column_stack((source, np.ones(3))), target)
    linear, translation = transform[:2], transform[2]
    if np.linalg.det(linear) <= 0:
        raise ValueError(f"{side}: plantar registration reverses the expected handedness")
    inv = np.linalg.inv(linear)

    x = raster["x_mm"] * .001
    y = raster["y_mm"] * .001
    height = raster["surface_height_mm"] * .001
    interp = RegularGridInterpolator((y, x), height, bounds_error=False, fill_value=np.nan)
    pad = (TEMPLATE_PAD_M * handedness) @ linear + translation
    reference_z = plantar_lower_z(*pad.T, plantar_capsules(model, data, side))
    pad_z = interp(TEMPLATE_PAD_M[:, ::-1])
    valid = np.isfinite(reference_z) & np.isfinite(pad_z)
    if not valid[0] or not valid[1:].any():
        raise ValueError(f"{side}: heel or forefoot height anchor misses the neutral plantar envelope")
    z_offset = float(np.mean((reference_z - pad_z)[valid]))

    def surface(x, y):
        native = (np.stack((x, y), axis=-1) - translation) @ inv * handedness
        z = interp(native[..., ::-1]) + z_offset
        return np.where(np.isfinite(z), z, np.inf)

    return surface, {
        "template_landmarks_xy_m": source.tolist(), "target_landmarks_xy_m": target.tolist(),
        "upper_marker_landmarks_xy_m": neutral[:, :2].tolist(), "xy_linear": linear.tolist(),
        "xy_translation_m": translation.tolist(), "z_translation_m": z_offset,
        "vertical_anchor_residual_mm": ((reference_z - pad_z - z_offset)[valid] * 1000).tolist(),
    }


def column_contacts(grid, origin, capsules, mount, surface, rest_length_m):
    dx, dy, dz, *angles = mount
    gap = clearance((dx, dy, *angles), grid, origin, capsules, surface=surface) - dz
    median = np.partition(gap, gap.shape[1] // 2, axis=1)[:, gap.shape[1] // 2]
    # Treat upward hits on the side or ankle as unsupported when they lie
    # beyond a column's full thickness from its top.
    pressed = median <= rest_length_m
    return gap, (np.where(pressed, TOP_PRESSED, TOP_FREE), np.where(pressed, np.maximum(0., median), 0.))


def plot_overlay(path, geometry):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), layout="constrained")
    for row, (side, (surface, origin, examples, areas)) in enumerate(geometry.items()):
        for ax, (tops, near) in zip(axes[row], examples, strict=True):
            xy = (tops[:, :2] - origin[:2]) * 1000
            x = np.arange(xy[:, 0].min() - 25, xy[:, 0].max() + 25, 1.)
            y = np.arange(xy[:, 1].min() - 25, xy[:, 1].max() + 25, 1.)
            gx, gy = np.meshgrid(x, y)
            envelope = np.isfinite(surface(gx * .001 + origin[0], gy * .001 + origin[1]))
            ax.contourf(x, y, envelope, levels=[.5, 1.5], colors=["#e7eff4"])
            ax.scatter(*xy.T, c=near, s=14, marker="s", linewidths=0, cmap="viridis", vmin=0, vmax=1)
            ax.contour(x, y, envelope, levels=[.5], colors=["#54717f"], linewidths=.8)
            ax.set_aspect("equal")
            ax.set_axis_off()
        axes[row, 0].text(.02, .92, "Right" if side == "r" else "Left", transform=axes[row, 0].transAxes,
                          fontweight="bold")
        for col, ax in enumerate(axes[row]):
            ax.text(.98, .07, f"{areas[col]:.1f} cm²", transform=ax.transAxes, ha="right", fontweight="bold")
    for ax, text in zip(axes[0], ("Existing mount", "Reseated to the mesh"), strict=True):
        ax.set_title(text, loc="left", fontweight="bold")
    bar = fig.colorbar(ScalarMappable(cmap="viridis"), ax=axes.ravel(), shrink=.75)
    bar.set_label("Fraction of column top within 5 mm")
    fig.suptitle("FeetFinder plantar outline over the FR3 columns", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seating", type=Path, help="Existing rotated-mount summary JSON")
    parser.add_argument("raster", type=Path, help="FeetFinder plantar surface NPZ")
    parser.add_argument("static_trial", type=Path, help="Visual3D static marker export directory")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--marker-inset-mm", type=float, default=8.)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.seating.read_text(encoding="utf-8"))
    config = source["shoe_mount"]
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=source["subject_scale"])
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    with np.load(args.raster, allow_pickle=False) as archive:
        raster = dict(archive)
    with np.load(source["held_out_clip"], allow_pickle=False) as archive:
        clip = dict(archive)
    dt = .0005
    kin = _clip_kinematics(model, ModelInfo(model), clip, dt)
    contact = dict(bf=config["bristle_shear_fraction"], nd=config["normal_damping"], mu=config["friction"],
                   dt=dt, report_substep_peak=True)
    report = {
        "source_mount": str(args.seating.resolve()), "template": str(args.raster.resolve()),
        "static_trial": str(args.static_trial.resolve()), "held_out_clip": source["held_out_clip"],
        "assumed_inset_from_each_metatarsal_marker_mm": args.marker_inset_mm,
        "method": "Generic left skin template mirrored for right; horizontal static landmark fit; vertical reference from neutral foot proxies",
        "sides": {},
    }
    plot = {}
    for side, word in (("r", "right"), ("l", "left")):
        shoe = load_foot_shoe(config[f"{word}_artifact"], side)
        bed = shoe.column_bed
        previous = (*config[f"{word}_offset_m"], *(config[f"{word}_{a}_deg"] for a in ("pitch", "roll", "yaw")))
        surface, registration = register_plantar(model, data, side, args.static_trial, raster, args.marker_inset_mm * .001)
        print(word, "registered", registration, flush=True)
        fitted, metrics, _ = seat(model, data, shoe, side, previous, surface=surface)
        print(word, "seating", metrics, flush=True)
        foot = data.body(f"calcn_{side}")
        origin = foot.xpos.copy()
        center = mounted_anchors(shoe, side, (0., 0., 0.), model=model) @ foot.xmat.reshape(3, 3).T
        center[:, 2] += bed.rest_length_m
        grid = top_grid(center, np.sqrt(bed.area_m2), 15)
        capsules = plantar_capsules(model, data, side)
        old_gap, mesh = column_contacts(grid, origin, capsules, previous, surface, bed.rest_length_m)
        new_gap, full = column_contacts(grid, origin, capsules, fitted, surface, bed.rest_length_m)
        x = bed.anchor_bottom_m[:, 0]
        edge = bed.top_bonded & (x >= x[bed.top_bonded].max() - .0100001)
        _, capsule = column_contacts(grid, origin, capsules, previous, None, bed.rest_length_m)
        bonded = np.where(bed.top_bonded, TOP_BONDED, TOP_FREE)
        capsule_edge = (np.where(edge, capsule[0], bonded), np.where(edge, capsule[1], 0.))
        mesh_edge = (np.where(edge, mesh[0], bonded), np.where(edge, mesh[1], 0.))
        cases = {"capsule_edge_existing_mount": (previous, capsule_edge),
                 "mesh_edge_existing_mount": (previous, mesh_edge),
                 "mesh_entire_surface_reseated": (fitted, full)}
        row = {"registration": registration, "geometry": metrics, "replay": {}}
        for mm in (0., 6.):
            poses, talus = kin["poses"].copy(), kin["talus_pos"].copy()
            poses[:, :, 2] -= mm * .001
            talus[:, :, 2] -= mm * .001
            shifted = dict(kin, poses=poses, talus_pos=talus)
            row["replay"][str(mm)] = {
                name: evaluate_mount_candidates(model, shoe, side, [shifted], [mount], top_contact=top, **contact)[0]
                for name, (mount, top) in cases.items()
            }
        report["sides"][word] = row
        examples, areas = [], []
        for mount, gap in ((previous, old_gap), (fitted, new_gap)):
            tops = center @ mount_rotation(*mount[3:]).T + origin + mount[:3]
            fraction = ((gap >= 0) & (gap <= GAP_M)).mean(axis=1)
            examples.append((tops, fraction))
            areas.append(float((bed.area_m2 * fraction).sum() * 1e4))
        plot[side] = (surface, origin, examples, areas)
        np.savez_compressed(args.output_dir / f"{word}-contacts.npz", connection=full[0], top_gap_m=full[1],
                            mount=np.asarray(fitted), finite_overlap=np.isfinite(new_gap).mean(axis=1))
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_overlay(args.output_dir / "mesh-shoe-overlay.png", plot)


if __name__ == "__main__":
    main()

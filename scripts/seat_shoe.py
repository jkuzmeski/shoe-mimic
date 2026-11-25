"""Seat Digital Shoes against the neutral plantar envelope and replay a reference clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import differential_evolution

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mount_rotation, mounted_anchors
from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import _clip_kinematics, _score_pair


GAP_M = 0.005
SEARCH_BOUNDS = {
    "x_m": (-0.025, 0.005), "y_m": (-0.012, 0.012), "pitch_deg": (-15., 15.),
    "roll_deg": (-15., 15.), "yaw_deg": (-15., 15.),
}
REGIONS = {"heel": (0., 0.30), "midfoot": (0.30, 0.60), "forefoot": (0.60, 1.)}


def plantar_capsules(model, data, side):
    bodies = {model.body(f"{part}_{side}").id for part in ("calcn", "toes")}
    capsules = []
    for geom, body in enumerate(model.geom_bodyid):
        if body not in bodies or "skin_" not in model.geom(geom).name:
            continue
        radius, half_length, _ = model.geom_size[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE:
            half_length = 0.0
        elif model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            raise ValueError(f"Unsupported plantar shape: {model.geom(geom).name}")
        axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
        capsules.append((data.geom_xpos[geom].copy(), radius, half_length, axis.copy()))
    if not capsules:
        raise ValueError(f"Missing plantar capsules for {side}")
    return capsules


def plantar_lower_z(x, y, capsules):
    """Lowest point of the capsule union on each vertical ray, or +inf on a miss."""
    lower = np.full_like(x, np.inf)
    for center, radius, half_length, axis in capsules:
        dx, dy = x - center[0], y - center[1]
        horizontal = np.hypot(*axis[:2])
        if half_length == 0 or horizontal < 1e-12:
            radicand = radius**2 - dx**2 - dy**2
            z = center[2] - half_length * abs(axis[2]) - np.sqrt(np.maximum(radicand, 0))
            lower = np.minimum(lower, np.where(radicand >= 0, z, np.inf))
            continue

        along = (dx * axis[0] + dy * axis[1]) / horizontal
        across = (dy * axis[0] - dx * axis[1]) / horizontal
        radicand = radius**2 - across**2
        span = np.sqrt(np.maximum(radicand, 0))
        start = np.maximum(-half_length, (along - span) / horizontal)
        end = np.minimum(half_length, (along + span) / horizontal)
        t = np.clip((along - axis[2] * span) / horizontal, start, end)
        z = center[2] + t * axis[2] - np.sqrt(np.maximum(radicand - (t * horizontal - along)**2, 0))
        lower = np.minimum(lower, np.where((radicand >= 0) & (start <= end), z, np.inf))
    return lower


def top_grid(center, size, samples):
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    xy = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    grid = np.repeat(center[:, None, :], len(xy), axis=1)
    grid[:, :, :2] += size[:, None, None] * xy
    return grid


def clearance(parameters, grid, origin, capsules, *, surface=None):
    dx, dy, *angles = parameters
    world = grid @ mount_rotation(*angles).T + origin + (dx, dy, 0.)
    x, y, z = np.moveaxis(world, -1, 0)
    lower = plantar_lower_z(x, y, capsules) if surface is None else surface(x, y)
    return lower - z


def bonded_regions(bed):
    x = bed.anchor_bottom_m[:, 0]
    bonded = bed.top_bonded
    start, stop = x[bonded].min(), x[bonded].max()
    u = (x - start) / (stop - start)
    return {name: bonded & (u >= low) & ((u < high) if high < 1 else (u <= high))
            for name, (low, high) in REGIONS.items()}


def seat(model, data, shoe, side, previous, *, surface=None):
    foot = model.body(f"calcn_{side}").id
    origin = data.xpos[foot]
    neutral_rotation = data.xmat[foot].reshape(3, 3)
    bed = shoe.column_bed
    center = mounted_anchors(shoe, side, (0., 0., 0.), model=model) @ neutral_rotation.T
    center[:, 2] += bed.rest_length_m
    capsules = plantar_capsules(model, data, side)
    # Each column represents a square of its exported tributary area. The
    # vertical translation can be solved exactly for any sampled footprint.
    area = bed.area_m2[:, None] * 1e4
    bonded = bed.top_bonded[:, None]
    size = np.sqrt(bed.area_m2)
    regions = bonded_regions(bed)
    region_areas = np.stack([bed.area_m2 * mask * 1e4 for mask in regions.values()])
    bounds = tuple(SEARCH_BOUNDS.values())

    def objective(parameters, grid):
        gap = clearance(parameters, grid, origin, capsules, surface=surface)
        dz = gap.min()
        if not np.isfinite(dz):
            return np.inf
        gap -= dz - 1e-9
        heel, midfoot, forefoot = region_areas @ (gap <= GAP_M).mean(axis=1)
        # Extra weight for the smaller of heel and forefoot support avoids a
        # large isolated patch at either end dominating the fit.
        return -(heel + midfoot + forefoot + 2 * min(heel, forefoot))

    # Search the complete bounded range cheaply, then refine the best basins
    # with area quadrature across the column tops.
    coarse = top_grid(center, size, 1)
    searches = [
        differential_evolution(objective, bounds, args=(coarse,), seed=seed, popsize=20,
                               maxiter=130, tol=0., polish=False)
        for seed in (13, 29, 59)
    ]
    seed_points = np.vstack([search.population[np.argsort(search.population_energies)[:20]] for search in searches]
                            + [np.delete(previous, 2)])
    rng = np.random.default_rng(43)
    limits = np.array(bounds).T
    seed_points = np.vstack((seed_points, rng.uniform(*limits, size=(39, 5))))
    grid = top_grid(center, size, 3)
    result = differential_evolution(objective, bounds, args=(grid,), seed=43, init=seed_points,
                                    maxiter=110, tol=0., polish=False)

    # Audit at finer sampling. Keep the best audited candidate and give its
    # reported transform a small clearance margin against rounding.
    audit_grid = top_grid(center, size, 15)
    points = np.unique(np.vstack((result.population, seed_points)), axis=0)
    best = min(points, key=lambda p: objective(p, audit_grid))
    dx, dy, *angles = best
    dz = float(clearance(best, audit_grid, origin, capsules, surface=surface).min() - 1e-9)
    picked = (float(dx), float(dy), dz, *map(float, angles))

    def summarize(mount):
        dx, dy, dz, *angles = mount
        gap = clearance((dx, dy, *angles), audit_grid, origin, capsules, surface=surface) - dz
        covered = np.isfinite(gap)
        near = (gap >= 0) & (gap <= GAP_M)
        penetrated = gap < 0
        direction = mount_rotation(*angles)[:, 2]
        tops = mounted_anchors(shoe, side, (dx, dy, dz), *angles, model=model) @ neutral_rotation.T + origin
        tops += bed.rest_length_m[:, None] * direction
        x, y, z = tops.T
        center_gap = (plantar_lower_z(x, y, capsules) if surface is None else surface(x, y)) - z
        np.testing.assert_allclose(center_gap, gap[:, gap.shape[1] // 2], atol=1e-12, rtol=0)
        return {
            "mount": list(mount),
            "projected_bonded_area_cm2": float((area * bonded * covered.mean(axis=1, keepdims=True)).sum()),
            "within_5mm_bonded_area_cm2": float((area * bonded * near.mean(axis=1, keepdims=True)).sum()),
            "within_5mm_by_region_cm2": dict(zip(regions, (region_areas @ near.mean(axis=1)).tolist(), strict=True)),
            "penetrating_top_area_cm2": float((area * penetrated.mean(axis=1, keepdims=True)).sum()),
            "minimum_clearance_mm": float(gap.min() * 1000),
            "within_5mm_bonded_center_area_cm2": float(area[(bed.top_bonded & (center_gap >= 0)
                                                            & (center_gap <= GAP_M))].sum()),
        }, near.mean(axis=1)

    baseline, baseline_fraction = summarize(previous)
    seated, seated_fraction = summarize(picked)
    assert seated["penetrating_top_area_cm2"] == 0
    assert seated["within_5mm_bonded_area_cm2"] >= baseline["within_5mm_bonded_area_cm2"]
    return picked, {"baseline": baseline, "seated": seated}, (baseline_fraction, seated_fraction)


def plot_coverage(path, shoes, coverage):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), layout="constrained", sharex=True, sharey=True)
    for row, (side, shoe) in enumerate(shoes.items()):
        bed = shoe.column_bed
        x, y = (1000 * bed.anchor_bottom_m[:, :2]).T
        y -= y.mean()
        bonded = bed.top_bonded
        for col, ax in enumerate(axes[row]):
            values = coverage[side][col]
            ax.scatter(x, y, s=14, marker="s", c="#e8ecf1", edgecolors="none")
            ax.scatter(x[bonded], y[bonded], s=14, marker="s", c=values[bonded], edgecolors="none",
                       cmap="YlGnBu", vmin=0, vmax=1)
            ax.set_aspect("equal")
            ax.set_axis_off()
    for ax, title in zip(axes[0], ("Previous seating", "Three-axis seating"), strict=True):
        ax.set_title(title, loc="left", fontweight="bold")
    for row, word in enumerate(("Right", "Left")):
        axes[row, 0].text(0, 0.94, word, transform=axes[row, 0].transAxes, fontweight="bold")
    colorbar = fig.colorbar(ScalarMappable(cmap="YlGnBu"), ax=axes.ravel(), shrink=0.72, ticks=[0, 0.5, 1])
    colorbar.set_ticklabels(["0%", "50%", "100%"])
    colorbar.set_label("Fraction of bonded column top within 5 mm")
    fig.suptitle("FR3 plantar clearance by column", fontsize=16, fontweight="bold")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Shoe calibration summary JSON")
    parser.add_argument("held_out_clip", type=Path, help="Calibrated force-supervised reference clip")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    source = json.loads(args.baseline.read_text(encoding="utf-8"))
    config = source["shoe_mount"].copy()
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=source["subject_scale"])
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    shoes, baseline, seated, geometry, fractions = {}, {}, {}, {}, {}
    axes = ("pitch", "roll", "yaw")
    for side, word in (("r", "right"), ("l", "left")):
        shoes[side] = load_foot_shoe(config[f"{word}_artifact"], side)
        angles = tuple(config.get(f"{word}_{axis}_deg", 0.) for axis in axes)
        baseline[side] = (*config[f"{word}_offset_m"], *angles)
        seated[side], geometry[word], fractions[side] = seat(model, data, shoes[side], side, baseline[side])
        config[f"{word}_offset_m"] = seated[side][:3]
        for axis, angle in zip(axes, seated[side][3:], strict=True):
            config[f"{word}_{axis}_deg"] = angle
        print(word, geometry[word], flush=True)

    dt = 0.0005
    with np.load(args.held_out_clip, allow_pickle=False) as archive:
        clip = dict(archive)
    kins = [_clip_kinematics(model, ModelInfo(model), clip, dt)]
    contact = dict(bf=config["bristle_shear_fraction"], nd=config["normal_damping"], mu=config["friction"],
                   dt=dt, device=args.device)
    replay = {label: _score_pair(model, shoes, kins, mounts, **contact)[1]
              for label, mounts in (("baseline", baseline), ("seated", seated))}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "subject_scale": source["subject_scale"],
        "shoe_mount": config,
        "source_mount": str(args.baseline.resolve()),
        "held_out_clip": str(args.held_out_clip.resolve()),
        "geometry": geometry,
        "search": {**SEARCH_BOUNDS, "clearance_m": [0., GAP_M], "regions_fraction_of_bonded_length": REGIONS,
                   "objective": "total area plus twice the smaller of heel and forefoot area",
                   "final_samples_per_column": 225, "shoe_motion": "rigid", "mtp": "locked"},
        "held_out_replay_unchanged_kinematics": replay,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_coverage(args.output_dir / "plantar-clearance.png", shoes, fractions)


if __name__ == "__main__":
    main()

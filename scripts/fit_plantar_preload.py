"""Maximize seated FR3 column area subject to a bilateral assembly preload cap."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import warp as wp
from scipy.optimize import differential_evolution

from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, TOP_PRESSED, ColumnBed
from digital_shoe.material import SOLID_MODULUS_PA, densification_onset, hyperfoam_pressure_numpy
from digital_shoe.runtime import FoundationConfig
from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors
from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import _clip_kinematics, evaluate_mount_candidates

from fit_plantar_surface import register_plantar
from seat_shoe import REGIONS, SEARCH_BOUNDS, clearance, top_grid


def solve_fixture(geometry, material):
    """With column bottoms supported, solve unilateral stops and shared top shear."""
    length, area = geometry.rest_length_m, geometry.area_m2
    adjacent = np.maximum(geometry.neighbors, 0)
    shear = material.shear_layer_fraction * material.equilibrium_shear_modulus_pa
    k = (geometry.neighbors >= 0) * (2 * shear * length[:, None] * length[adjacent]) / (length[:, None] + length[adjacent])
    diagonal = k.sum(axis=1)
    strain = np.linspace(0., 1., 8193)
    nu = material.effective_poisson_ratio
    terms = (material.instantaneous_shear_modulus_pa, material.hyperfoam_exponent,
             material.instantaneous_shear_modulus_2_pa, material.hyperfoam_exponent_2,
             nu / (1 - 2 * nu), 1 - 2 * nu)
    stress = hyperfoam_pressure_numpy(strain, *terms, .05)
    onset, onset_pressure = densification_onset(*terms)
    if 0. < onset < .05:
        stress += SOLID_MODULUS_PA * np.maximum(strain - .95, 0.)
    elif onset >= .05:
        stress = np.where(strain > 1. - onset, onset_pressure + SOLID_MODULUS_PA * (strain - (1. - onset)), stress)
    stress += np.minimum(material.slider_modulus_pa * strain, material.slider_yield_pa)
    derivative = np.gradient(stress, strain)
    stiffness = area * derivative[0] / length

    def reaction(gap):
        stop = np.maximum(-gap, 0.)
        u = stop.copy()
        for _ in range(80):
            eps = u / length
            axial = area * np.interp(eps, strain, stress)
            tangent = area * np.interp(eps, strain, derivative) / length
            balance = axial + diagonal * u - np.sum(k * u[adjacent], axis=1)
            updated = np.maximum(stop, u - balance / (tangent + diagonal))
            if np.max(np.abs(updated - u)) < 1e-10:
                u = updated
                break
            u = updated
        axial = area * np.interp(u / length, strain, stress)
        load = axial + diagonal * u - np.sum(k * u[adjacent], axis=1)
        active = (gap <= 0.) & (u <= stop + 2e-9) & (load > 1e-4)
        return float(load[active].sum()), active, u

    return stiffness, reaction


def independent_approach(gap, stiffness, forces):
    finite = np.flatnonzero(np.isfinite(gap))
    ids = finite[np.argsort(gap[finite])]
    f = np.cumsum(stiffness[ids]) * gap[ids] - np.cumsum(stiffness[ids] * gap[ids])
    j = np.searchsorted(f, forces, side="right").clip(1, len(ids)) - 1
    return gap[ids[j]] + (forces - f[j]) / np.cumsum(stiffness[ids])[j]


def candidate_mounts(model, data, shoe, side, previous, surface, cap):
    g = shoe.column_bed
    foot = data.body(f"calcn_{side}")
    origin = foot.xpos.copy()
    rotation = foot.xmat.reshape(3, 3)
    tops = mounted_anchors(shoe, side, (0., 0., 0.), model=model) @ rotation.T
    tops[:, 2] += g.rest_length_m
    stiffness, reaction = solve_fixture(g, shoe.material)
    area = g.area_m2 * 1e4
    x = g.anchor_bottom_m[:, 0]
    start, stop = x[g.top_bonded].min(), x[g.top_bonded].max()
    position = np.clip((x - start) / (stop - start), 0., 1.)
    regions = {name: (position >= low) & ((position < high) if high < 1 else (position <= high))
               for name, (low, high) in REGIONS.items()}
    bounds = tuple(SEARCH_BOUNDS.values())
    coarse = top_grid(tops, np.sqrt(g.area_m2), 1)
    refined = top_grid(tops, np.sqrt(g.area_m2), 3)

    def gaps(params, grid):
        samples = clearance(params, grid, origin, None, surface=surface)
        mid = samples.shape[1] // 2
        return np.partition(samples, mid, axis=1)[:, mid]

    def objective(params, grid, budget):
        gap = gaps(params, grid)
        dz = independent_approach(gap, stiffness, budget)
        active = gap < dz - 1e-8
        return -area[active].sum()

    primary = []
    for seed, portion in enumerate((.25, .50, .75), start=9):
        result = differential_evolution(objective, bounds, args=(coarse, portion * cap), seed=seed,
                                        popsize=16, maxiter=100, tol=0., polish=False)
        rows = result.population[np.argsort(result.population_energies)[:7]]
        primary.extend(rows)
    candidates = [np.delete(previous, 2), *primary]
    result = differential_evolution(objective, bounds, args=(refined, .5 * cap), seed=11, init=candidates,
                                    maxiter=80, tol=0., polish=False)
    candidates.extend(result.population[np.argsort(result.population_energies)[:10]])
    audit = top_grid(tops, np.sqrt(g.area_m2), 15)

    options = []
    for params in np.unique(candidates, axis=0):
        gap = gaps(params, audit)
        for dz in independent_approach(gap, stiffness, np.linspace(.01 * cap, 1.15 * cap, 65)):
            signed_gap = gap - dz
            force, active, deflection = reaction(signed_gap)
            if force > cap:
                break
            dx, dy, *angles = params
            finite = signed_gap <= g.rest_length_m
            mode = np.where(active, TOP_BONDED, np.where(finite, TOP_PRESSED, TOP_FREE))
            stops = np.where(finite, signed_gap, 0.)
            footprint = (area * active).sum()
            options.append({"load": force, "area": float(footprint), "mask": active, "stop": stops, "mode": mode,
                            "deflection": deflection, "mount": np.array([dx, dy, dz, *angles]),
                            "by_region": {name: float(area[mask & active].sum()) for name, mask in regions.items()}})
    if not options:
        raise ValueError(f"{side}: no feasible preload poses")
    return options


def verify_fixture(shoe, option, device):
    """Independent Warp check with an unrelaxed loading law and fixed-height bases."""
    g = shoe.column_bed
    flat = g.anchor_bottom_m.copy()
    flat[:, 2] = 0.
    material = shoe.material
    instantaneous = replace(material, equilibrium_fraction=1.,
                            equilibrium_shear_modulus_override_pa=material.equilibrium_shear_modulus_pa)
    fixture = ColumnBed(flat, g.rest_length_m, g.area_m2, g.neighbors, g.spacing_m,
                        option["mode"], instantaneous, FoundationConfig(ground_height_m=0., mu=0.),
                        np.array([0], dtype=np.int32), wp.zeros(1, dtype=wp.vec3, device=device),
                        top_gap_m=option["stop"], sweeps=64, device=device)
    fixture.set_timesteps(.0005)
    identity = np.array([[0., 0., 0., 0., 0., 0., 1.]], dtype=np.float32)
    state = SimpleNamespace(body_q=wp.array(identity, dtype=wp.transform, device=device),
                            body_qd=wp.zeros(1, dtype=wp.spatial_vector, device=device),
                            body_f=wp.zeros(1, dtype=wp.spatial_vector, device=device))
    for _ in range(24):
        fixture.apply(state)
    normal = float(fixture.bed.normal_force.numpy()[0])
    carried = float(state.body_f.numpy()[0, 2])
    if not np.isclose(normal, carried, atol=.03, rtol=0.):
        raise RuntimeError(f"Fixture did not balance: supported {normal:g} N, foot {carried:g} N")
    if np.any(fixture.column_state("carried")[0, option["mask"]] <= 0.):
        return np.inf
    return max(normal, carried)


def plot_bonds(path, shoes, pair, loads):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.1), layout="constrained")
    upper = max((-float(choice["stop"][choice["mask"]].min()) for choice in pair if choice["mask"].any()), default=.001)
    for side, ax, choice, load in zip(("r", "l"), axes, pair, loads, strict=True):
        x, y = shoes[side].column_bed.anchor_bottom_m[:, :2].T * 1000
        x -= x.min()
        mask = choice["mask"]
        ax.scatter(x, y, s=15, marker="s", edgecolors="none", color="#e0e6eb")
        points = ax.scatter(x[mask], y[mask], s=17, marker="s", edgecolors="none",
                            c=-choice["stop"][mask] * 1000, cmap="viridis", vmin=0., vmax=upper * 1000)
        word = "Right" if side == "r" else "Left"
        ax.set_title(f"{word} · {choice['area']:.2f} cm² · {load:.2f} N", loc="left", fontweight="bold")
        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_xticklabels([])
    axes[1].set_xlabel("Distance from back of shoe (mm)")
    fig.colorbar(points, ax=axes, shrink=.75, label="Compression at bonded column top (mm)")
    fig.suptitle("FR3 bond locations under the assembly preload limit", fontweight="bold", fontsize=14)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_summary", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cap-n", type=float, default=20.)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not np.isfinite(args.cap_n) or args.cap_n <= 0:
        parser.error("--cap-n must be finite and positive")
    mesh = json.loads(args.mesh_summary.read_text(encoding="utf-8"))
    source = json.loads(Path(mesh["source_mount"]).read_text(encoding="utf-8"))
    config = source["shoe_mount"]
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=source["subject_scale"])
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(mesh["template"], allow_pickle=False) as archive:
        raster = dict(archive)
    shoes, options = {}, {}
    for side, word in (("r", "right"), ("l", "left")):
        shoes[side] = load_foot_shoe(config[f"{word}_artifact"], side)
        surface, _ = register_plantar(model, d, side, Path(mesh["static_trial"]), raster,
                                     mesh["assumed_inset_from_each_metatarsal_marker_mm"] * .001)
        previous = mesh["sides"][word]["geometry"]["seated"]["mount"]
        options[side] = candidate_mounts(model, d, shoes[side], side, previous, surface, args.cap_n)
        print(word, len(options[side]), "evaluated poses and depths", flush=True)

    # Retain the best left area at every available load so the search also
    # chooses the bilateral force split. Reserve 0.03 N for solver tolerance.
    left = sorted(options["l"], key=lambda option: option["load"])
    left_loads = np.array([option["load"] for option in left])
    left_best = np.zeros(len(left), dtype=int)
    for i in range(1, len(left)):
        prior = left_best[i - 1]
        left_best[i] = i if left[i]["area"] > left[prior]["area"] else prior
    pairs = []
    reserve = min(.03, .002 * args.cap_n)
    for right in options["r"]:
        j = np.searchsorted(left_loads, args.cap_n - reserve - right["load"], side="right") - 1
        if j >= 0:
            pairs.append((right, left[left_best[j]]))
    pairs.sort(key=lambda pair: (sum(o["area"] for o in pair), -sum(o["load"] for o in pair)), reverse=True)
    for pair in pairs:
        loads = [verify_fixture(shoes[side], choice, args.device) for side, choice in zip(("r", "l"), pair, strict=True)]
        if sum(loads) <= args.cap_n:
            break
    else:
        raise RuntimeError("No candidate passed the independent Warp preload cap")

    with np.load(mesh["held_out_clip"], allow_pickle=False) as archive:
        motion = dict(archive)
    kin = _clip_kinematics(model, ModelInfo(model), motion, .0005)
    report = {"preload_cap_n_combined": args.cap_n, "validated_preload_n_combined": sum(loads),
              "source_registration": str(args.mesh_summary.resolve()), "held_out_clip": mesh["held_out_clip"],
              "fixture": "Neutral inserted foot, all column bases supported; unrelaxed material loading branch",
              "area_definition": "Sum of column-top areas with positive direct contact load; center-stop modeled by median of 225 samples",
              "search_bounds": SEARCH_BOUNDS, "evaluated_candidates": {s: len(choices) for s, choices in options.items()},
              "sides": {}}
    for side, word, choice, load in zip(("r", "l"), ("right", "left"), pair, loads, strict=True):
        mount = choice["mount"].tolist()
        replay = evaluate_mount_candidates(model, shoes[side], side, [kin], [mount],
                                           bf=config["bristle_shear_fraction"], nd=config["normal_damping"],
                                           mu=config["friction"], device=args.device, report_substep_peak=True,
                                           top_contact=(choice["mode"], choice["stop"]))[0]
        np.savez_compressed(args.output_dir / f"{word}-contacts.npz", connection=choice["mode"], top_gap_m=choice["stop"],
                            bond_mask=choice["mask"], mount=choice["mount"])
        row = {"mount": mount, "preload_n": load, "bonded_area_cm2": choice["area"],
               "bonded_columns": int(choice["mask"].sum()), "bonded_area_by_region_cm2": choice["by_region"],
               "max_deflection_mm": float(choice["deflection"].max() * 1000), "unshifted_stance": replay}
        report["sides"][word] = row
        print(word, row, flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_bonds(args.output_dir / "bond-patches.png", shoes, pair, loads)


if __name__ == "__main__":
    main()

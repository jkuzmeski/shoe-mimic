"""Fit a convex foot scan to a calibrated Digital Shoe and export heel-local ray surfaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mount_rotation, mounted_anchors


PLANTAR_NORMAL_Z = -0.10


def plantar_height(vertices: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """First upward intersection with the downward-facing part of the convex hull."""
    planes = ConvexHull(vertices).equations
    nz = planes[:, 2]
    lower = nz < -1e-8
    upper = nz > 1e-8
    sides = ~(lower | upper)
    rhs = -(xy @ planes[:, :2].T + planes[:, 3])
    limits = rhs[:, lower] / nz[lower]
    active = limits.argmax(axis=1)
    z = limits[np.arange(len(xy)), active]
    outside = (
        (z > (rhs[:, upper] / nz[upper]).min(axis=1) + 1e-7)
        | np.any(rhs[:, sides] < -1e-7, axis=1)
        | (nz[lower][active] >= PLANTAR_NORMAL_Z)
    )
    z[outside] = np.nan
    return z


def fit_plantar_surface(vertices, triangles, anchors, rest, bonded, spacing, heel_center_z, foot_x_bounds, lower_mm=6.0):
    """Register footprint, then seat the sole using its heel and forefoot heights."""
    vertices = vertices - vertices.mean(axis=0)
    directions = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    directions = np.column_stack((np.cos(directions), np.sin(directions)))
    target = anchors[bonded, :2]
    target_support = (target @ directions.T).max(axis=0) + spacing * 0.5

    def planar_error(fit):
        x, y, yaw, scale = fit
        xy = vertices[:, :2] @ mount_rotation(yaw_deg=yaw)[:2, :2].T
        return scale * (xy @ directions.T).max(axis=0) + directions @ (x, y) - target_support

    x0, y0 = (target.min(axis=0) + target.max(axis=0)) * 0.5
    fit = least_squares(
        planar_error, [x0, y0, 0, 1], bounds=([-np.inf, -np.inf, -40, 0.65], [np.inf, np.inf, 40, 1.35]),
        x_scale=[0.06, 0.06, 10, 0.20],
    )
    x, y, yaw, scale = fit.x
    oriented = scale * vertices @ mount_rotation(yaw_deg=yaw).T
    oriented[:, :2] += (x, y)
    # The old bond mask spans the loaded area, not the full foot length.
    # Preserve the fitted width and heel curvature while matching MS-Human length.
    length_factor = np.ptp(foot_x_bounds) / np.ptp(oriented[:, 0])
    oriented[:, 0] = foot_x_bounds[0] + (oriented[:, 0] - oriented[:, 0].min()) * length_factor

    top_z = anchors[:, 2] + rest
    gap = plantar_height(oriented, anchors[:, :2]) - top_z
    x_anchors = anchors[:, 0]
    heel, forefoot = np.quantile(x_anchors[bonded], [0.30, 0.67])
    heel_cells = (x_anchors < heel) & bonded & np.isfinite(gap)
    fore_cells = (x_anchors > forefoot) & bonded & np.isfinite(gap)
    if min(heel_cells.sum(), fore_cells.sum()) < 10:
        raise ValueError("The scan does not cover enough of the heel and forefoot to register it")
    slope = (np.quantile(gap[fore_cells], 0.10) - np.quantile(gap[heel_cells], 0.10)) / (
        np.median(x_anchors[fore_cells]) - np.median(x_anchors[heel_cells])
    )
    pitch = float(np.degrees(-np.arctan(slope)))
    center = oriented.mean(axis=0)
    oriented = (oriented - center) @ mount_rotation(pitch_deg=pitch).T + center

    gap = plantar_height(oriented, anchors[:, :2]) - top_z
    y_anchors = anchors[:, 1]
    lo_y, hi_y = np.quantile(y_anchors[bonded], [0.25, 0.75])
    neg_cells = (y_anchors < lo_y) & bonded & np.isfinite(gap)
    pos_cells = (y_anchors > hi_y) & bonded & np.isfinite(gap)
    roll = 0.0
    if min(neg_cells.sum(), pos_cells.sum()) >= 10:
        roll_slope = (np.quantile(gap[pos_cells], 0.10) - np.quantile(gap[neg_cells], 0.10)) / (
            np.median(y_anchors[pos_cells]) - np.median(y_anchors[neg_cells])
        )
        roll = float(np.degrees(-np.arctan(roll_slope)))
        center = oriented.mean(axis=0)
        oriented = (oriented - center) @ mount_rotation(roll_deg=roll).T + center

    outsole_lo, outsole_hi = anchors[:, :2].min(axis=0), anchors[:, :2].max(axis=0)
    foot_lo, foot_hi = oriented[:, :2].min(axis=0), oriented[:, :2].max(axis=0)
    center_shift = (outsole_lo + outsole_hi - foot_lo - foot_hi) * 0.5
    oriented[:, :2] += center_shift
    gap = plantar_height(oriented, anchors[:, :2]) - top_z
    shift = -np.nanmin(gap) - float(lower_mm) / 1000.0
    oriented[:, 2] += shift
    gap += shift

    faces = oriented[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    plantar = normals[:, 2] < PLANTAR_NORMAL_Z * np.linalg.norm(normals, axis=1)
    # The convex hull includes the lower leg. Cut the downward-facing patch at
    # the model heel capsule center so rays cannot press on the ankle.
    patch_vertices, patch_faces, _ = trimesh.intersections.slice_faces_plane(
        oriented, triangles[plantar], [0, 0, -1], [0, 0, heel_center_z],
    )
    gap[(top_z + gap > heel_center_z) | (gap > PLANTAR_RAY_MAX_GAP_M)] = np.nan
    return oriented, patch_vertices, patch_faces, gap, {
        "base_scale": float(scale), "longitudinal_stretch": float(length_factor),
        "yaw_deg": float(yaw), "seating_pitch_deg": pitch, "seating_roll_deg": roll,
        "lower_from_first_touch_mm": float(lower_mm),
        "reference_foot_length_mm": float(np.ptp(foot_x_bounds) * 1000),
        "fitted_length_mm": float(np.ptp(oriented[:, 0]) * 1000),
        "fitted_width_mm": float(np.ptp(oriented[:, 1]) * 1000),
        "outsole_center_shift_xy_mm": (center_shift * 1000).tolist(),
        "symmetric_outsole_margin_xy_mm": ((outsole_hi - outsole_lo - (foot_hi - foot_lo)) * 500).tolist(),
        "initial_footprint_support_rmse_mm": float(np.sqrt(np.mean(fit.fun**2)) * 1000),
        "plantar_ray_max_gap_mm": float(PLANTAR_RAY_MAX_GAP_M * 1000),
        "plantar_cutoff_at_heel_center_mm": float(heel_center_z * 1000),
        "ray_hits": int(np.isfinite(gap).sum()),
        "neutral_gap_mm_quantiles": (np.nanpercentile(gap, [0, 10, 25, 50, 75, 90, 100]) * 1000).tolist(),
    }


def transform_mesh(
    base_centered: np.ndarray,
    pos_m: np.ndarray,
    euler_deg: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Apply anisotropic scale in local mesh frame, XYZ Euler rotation (deg), and translation."""
    rot = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    return (base_centered * scales[None, :]) @ rot.T + pos_m[None, :]


def extract_plantar_patch(
    oriented: np.ndarray,
    triangles: np.ndarray,
    anchors: np.ndarray,
    top_z: np.ndarray,
    heel_center_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice downward-facing plantar triangles below heel_center_z and compute neutral column gaps."""
    gap = plantar_height(oriented, anchors[:, :2]) - top_z
    faces = oriented[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    plantar = normals[:, 2] < PLANTAR_NORMAL_Z * np.linalg.norm(normals, axis=1)
    patch_v, patch_f, _ = trimesh.intersections.slice_faces_plane(
        oriented, triangles[plantar], [0, 0, -1], [0, 0, heel_center_z],
    )
    gap[(top_z + gap > heel_center_z) | (gap > PLANTAR_RAY_MAX_GAP_M)] = np.nan
    return patch_v, patch_f, gap


def fit_plantar_auto(
    base_centered: np.ndarray,
    triangles: np.ndarray,
    anchors: np.ndarray,
    rest: np.ndarray,
    bonded: np.ndarray,
    spacing: float,
    heel_center_z: float,
    foot_x_bounds: tuple[float, float],
    lower_mm: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Programmatic initial registration fitted to the plantar sole points rather than upper ankle hull."""
    top_z = anchors[:, 2] + rest
    # Align the lowest sole points in XY first so the tilted upper ankle doesn't drag the sole laterally.
    sole_pts = base_centered[base_centered[:, 2] < base_centered[:, 2].min() + 0.030]
    cov = np.cov(sole_pts[:, :2].T)
    _, eigvecs = np.linalg.eigh(cov)
    pa = eigvecs[:, 1]
    if pa[0] < 0.0:
        pa = -pa
    yaw0 = float(-np.degrees(np.arctan2(pa[1], pa[0])))

    rot0 = Rotation.from_euler("xyz", [0.0, 0.0, yaw0], degrees=True).as_matrix()
    rot_sole = sole_pts @ rot0.T
    out_ctr = 0.5 * (anchors[bonded, :2].min(axis=0) + anchors[bonded, :2].max(axis=0))
    sole_ctr = 0.5 * (rot_sole[:, :2].min(axis=0) + rot_sole[:, :2].max(axis=0))
    scale_x = float(np.ptp(foot_x_bounds) / max(np.ptp(rot_sole[:, 0]), 1e-6))
    anc_w = float(np.ptp(anchors[:, 1]))
    # Forefoot ball width (60-85% along sole) matches outsole width much better than whole rotated ankle
    fx_q = np.quantile(rot_sole[:, 0], [0.55, 0.85])
    fore_sole = rot_sole[(rot_sole[:, 0] >= fx_q[0]) & (rot_sole[:, 0] <= fx_q[1])]
    sole_w = max(float(np.ptp(fore_sole[:, 1])), 1e-6) if len(fore_sole) > 5 else max(float(np.ptp(rot_sole[:, 1])), 1e-6)
    scale_y = float(np.clip(anc_w / sole_w, 0.75, 1.35))
    scale_z = float(0.5 * (scale_x + scale_y))

    scales = np.array([scale_x, scale_y, scale_z], dtype=np.float64)
    euler = np.array([0.0, 0.0, yaw0], dtype=np.float64)
    pos = np.array([out_ctr[0] - sole_ctr[0] * scale_x, out_ctr[1] - sole_ctr[1] * scale_y, 0.0], dtype=np.float64)

    # Fine-tune yaw, XY, pitch, roll using plantar sole support & level gaps across heel/fore & med/lat.
    oriented = transform_mesh(base_centered, pos, euler, scales)
    pos[2] -= float(np.nanmin(plantar_height(oriented, anchors[:, :2]) - top_z) + lower_mm / 1000.0)
    pos, euler, scales = fine_adjust_pose(
        base_centered, triangles, anchors, top_z, bonded, heel_center_z,
        pos, euler, scales, lower_mm=lower_mm,
        xy_bound_m=0.025, angle_bound_deg=12.0, width_bound=0.12,
    )
    return pos, euler, scales


def fine_adjust_pose(
    base_centered: np.ndarray,
    triangles: np.ndarray,
    anchors: np.ndarray,
    top_z: np.ndarray,
    bonded: np.ndarray,
    heel_center_z: float,
    pos_m: np.ndarray,
    euler_deg: np.ndarray,
    scales: np.ndarray,
    *,
    lower_mm: float = 6.0,
    xy_bound_m: float = 0.008,
    angle_bound_deg: float = 5.0,
    width_bound: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounded local optimization around a user/initial 6-DOF pose to balance sole contact & coverage."""
    pos0 = np.asarray(pos_m, dtype=np.float64).copy()
    eul0 = np.asarray(euler_deg, dtype=np.float64).copy()
    scl0 = np.asarray(scales, dtype=np.float64).copy()

    x_a, y_a = anchors[:, 0], anchors[:, 1]
    x_heel, x_fore = np.quantile(x_a, [0.30, 0.65])
    y_neg, y_pos = np.quantile(y_a, [0.35, 0.65])
    heel_m = x_a < x_heel
    fore_m = x_a > x_fore
    med_m = y_a < y_neg
    lat_m = y_a > y_pos
    target_band = bonded

    def _cost(d: np.ndarray) -> float:
        p = pos0.copy()
        e = eul0.copy()
        s = scl0.copy()
        p[0] += float(np.clip(d[0], -xy_bound_m, xy_bound_m))
        p[1] += float(np.clip(d[1], -xy_bound_m, xy_bound_m))
        e[0] += float(np.clip(d[2], -angle_bound_deg, angle_bound_deg))
        e[1] += float(np.clip(d[3], -angle_bound_deg, angle_bound_deg))
        e[2] += float(np.clip(d[4], -angle_bound_deg, angle_bound_deg))
        if width_bound > 0.0 and len(d) > 5:
            s[1] = float(np.clip(scl0[1] + d[5], 0.65, 1.50))
        v = transform_mesh(base_centered, p, e, s)
        raw_gap = plantar_height(v, anchors[:, :2]) - top_z
        if np.isfinite(raw_gap).sum() < 50:
            return 1e6
        raw_gap = raw_gap - np.nanmin(raw_gap) - float(lower_mm) / 1000.0
        valid = np.isfinite(raw_gap) & (top_z + raw_gap <= heel_center_z) & (raw_gap <= PLANTAR_RAY_MAX_GAP_M)
        miss_pen = float((~valid).sum()) * 2.5 + float((~valid & target_band).sum()) * 3.0
        within5 = valid & (raw_gap <= 0.005)
        cov_rew = float(within5.sum()) + 1.5 * float(min((within5 & heel_m).sum(), (within5 & fore_m).sum()))
        bal_rew = 1.5 * float(min((within5 & med_m).sum(), (within5 & lat_m).sum()))
        # Penalize large gaps across active columns and strong left/right or heel/fore asymmetry
        g_mm = np.where(valid, np.maximum(raw_gap, 0.0) * 1000.0, 22.0)
        mean_gap_pen = float(g_mm[valid].mean()) * 12.0 if valid.any() else 500.0
        bound_pen = 50.0 * float(np.sum(np.maximum(np.abs(d[:2]) - xy_bound_m, 0.0) ** 2))
        bound_pen += 5.0 * float(np.sum(np.maximum(np.abs(d[2:5]) - angle_bound_deg, 0.0) ** 2))
        return miss_pen + mean_gap_pen + bound_pen - cov_rew - bal_rew

    x_init = np.zeros(6 if width_bound > 0.0 else 5, dtype=np.float64)
    res = minimize(_cost, x_init, method="Powell", options={"maxiter": 140, "ftol": 1e-2, "xtol": 1e-3})
    d = res.x
    pos_out = pos0.copy()
    eul_out = eul0.copy()
    scl_out = scl0.copy()
    pos_out[0] += float(np.clip(d[0], -xy_bound_m, xy_bound_m))
    pos_out[1] += float(np.clip(d[1], -xy_bound_m, xy_bound_m))
    eul_out[0] += float(np.clip(d[2], -angle_bound_deg, angle_bound_deg))
    eul_out[1] += float(np.clip(d[3], -angle_bound_deg, angle_bound_deg))
    eul_out[2] += float(np.clip(d[4], -angle_bound_deg, angle_bound_deg))
    if width_bound > 0.0 and len(d) > 5:
        scl_out[1] = float(np.clip(scl0[1] + np.clip(d[5], -width_bound, width_bound), 0.65, 1.50))

    v_fin = transform_mesh(base_centered, pos_out, eul_out, scl_out)
    g_fin = plantar_height(v_fin, anchors[:, :2]) - top_z
    if np.isfinite(g_fin).any():
        pos_out[2] -= float(np.nanmin(g_fin) + float(lower_mm) / 1000.0)
    return pos_out, eul_out, scl_out


def _pose_from_existing_hull(base_centered: np.ndarray, existing_hv_working: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover approximate (pos, euler_deg, scales) from an already-registered hull_vertices_m."""
    pos = existing_hv_working.mean(axis=0) - base_centered.mean(axis=0)
    src = base_centered - base_centered.mean(axis=0)
    dst = existing_hv_working - existing_hv_working.mean(axis=0)
    a_mat, *_ = np.linalg.lstsq(src, dst, rcond=None)  # src @ A ≈ dst, so A.T maps src -> dst
    a_mat = a_mat.T
    u, _, vt = np.linalg.svd(a_mat)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    scale_mat = rot.T @ a_mat
    scales = np.clip(np.diag(scale_mat), 0.5, 1.8)
    euler = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return pos.astype(np.float64), euler.astype(np.float64), scales.astype(np.float64)


def _gap_rgb(gap_m: np.ndarray) -> np.ndarray:
    """Color columns: TOP_FREE=magenta, interference(-6..0mm)=blue->white, positive(0..15mm)=white->red."""
    rgb = np.empty((len(gap_m), 3), dtype=np.uint8)
    free = ~np.isfinite(gap_m)
    g_mm = np.where(free, 0.0, gap_m * 1000.0)
    neg = (~free) & (g_mm < 0.0)
    pos = (~free) & (g_mm >= 0.0)
    t_neg = np.clip(-g_mm[neg] / 6.0, 0.0, 1.0)
    rgb[neg] = np.column_stack([230 * (1.0 - t_neg) + 30 * t_neg, 235 * (1.0 - t_neg) + 85 * t_neg, np.full_like(t_neg, 245.0)]).astype(np.uint8)
    t_pos = np.clip(g_mm[pos] / 15.0, 0.0, 1.0)
    rgb[pos] = np.column_stack([np.full_like(t_pos, 245.0), 235 * (1.0 - t_pos) + 75 * t_pos, 220 * (1.0 - t_pos) + 40 * t_pos]).astype(np.uint8)
    rgb[free] = np.array([220, 20, 140], dtype=np.uint8)
    return rgb


def _registration_stats(gap_m: np.ndarray, anchors: np.ndarray, area_m2: np.ndarray, side: str) -> dict[str, float]:
    """Summarize ray hits, medial vs lateral splits, and regional areas within 5 mm."""
    x = anchors[:, 0]
    y = anchors[:, 1]  # +Y is world Left => Medial on Right foot, Lateral on Left foot
    q30, q60 = np.quantile(x, [0.3, 0.6])
    valid = np.isfinite(gap_m)
    within5 = valid & (gap_m <= 0.005)
    med_mask = (y > 0.0) if side == "r" else (y < 0.0)
    return {
        "hits": int(valid.sum()),
        "total": int(len(gap_m)),
        "free": int((~valid).sum()),
        "med_free": int((~valid & med_mask).sum()),
        "lat_free": int((~valid & ~med_mask).sum()),
        "area5": float(area_m2[within5].sum() * 1e4),
        "heel5": float(area_m2[within5 & (x < q30)].sum() * 1e4),
        "mid5": float(area_m2[within5 & (x >= q30) & (x <= q60)].sum() * 1e4),
        "fore5": float(area_m2[within5 & (x > q60)].sum() * 1e4),
        "min_mm": float(np.nanmin(gap_m) * 1000.0) if valid.any() else float("nan"),
        "med_mm": float(np.nanmedian(gap_m) * 1000.0) if valid.any() else float("nan"),
    }


def _prepare_sides(cfg: dict, source: trimesh.Trimesh, source_side: str, model, neutral) -> dict[str, dict]:
    """Build working-frame anchors, bounds, MTP hinge line, and base centered scan for right/left feet."""
    mount = cfg["shoe_mount"]
    sides = {}
    for side, name in (("r", "right"), ("l", "left")):
        shoe = load_foot_shoe(mount[f"{name}_artifact"], side)
        heel = model.body(f"calcn_{side}").id
        heel_geom = model.geom(f"calcn_skin_1_{side}").id
        heel_center_z = float(neutral.geom_xpos[heel_geom, 2] - neutral.xpos[heel, 2])
        feet = [model.geom(f"{group}_skin_{i}_{side}").id
                for group, count in (("calcn", 3), ("toes", 2)) for i in range(1, count + 1)]
        centers = neutral.geom_xpos[feet, 0] - neutral.xpos[heel, 0]
        half_x = model.geom_size[feet, 0] + model.geom_size[feet, 1] * np.abs(neutral.geom_xmat[feet, 2])
        foot_x_bounds = (float((centers - half_x).min()), float((centers + half_x).max()))
        basis = neutral.xmat[heel].reshape(3, 3).copy()
        angles = [mount.get(f"{name}_{axis}_deg", 0.0) for axis in ("pitch", "roll", "yaw")]
        anchors = mounted_anchors(shoe, side, mount[f"{name}_offset_m"], *angles, model=model) @ basis.T
        bed = shoe.column_bed
        rest = np.broadcast_to(np.asarray(bed.rest_length_m, np.float64), (len(anchors),)).copy()
        area = np.broadcast_to(np.asarray(bed.area_m2, np.float64), (len(anchors),)).copy()
        top_z = anchors[:, 2] + rest

        verts = np.asarray(source.vertices, dtype=np.float64).copy()
        faces = np.asarray(source.faces, dtype=np.int32).copy()
        if side != source_side:
            verts[:, 1] *= -1.0
            faces = faces[:, ::-1]
        base_centered = verts - verts.mean(axis=0)

        # Passive MTP hinge line in working frame (if present on model)
        mtp_line = None
        toe_j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"mtp_angle_{side}")
        if toe_j >= 0:
            piv = (neutral.xanchor[toe_j] - neutral.xpos[heel]) @ basis.T
            ax = neutral.xaxis[toe_j] @ basis.T
            mtp_line = np.stack([piv - 0.08 * ax, piv + 0.08 * ax]).astype(np.float32)

        sides[name] = {
            "side": side, "name": name, "basis": basis, "anchors": anchors, "rest": rest, "area": area,
            "top_z": top_z, "bonded": np.asarray(bed.top_bonded, bool), "spacing": float(bed.spacing_m),
            "heel_center_z": heel_center_z, "foot_x_bounds": foot_x_bounds, "base_centered": base_centered,
            "faces": faces, "mtp_line": mtp_line,
        }
    return sides


def _export_registration(
    out_dir: Path,
    cfg: dict,
    args_mesh: Path,
    source_side: str,
    source_cal: Path,
    sides: dict[str, dict],
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]],
    method: str,
) -> Path:
    """Write {right,left}_plantar.npz and summary.json for ShoeContact."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = json.loads(json.dumps(cfg))
    mount = out_cfg["shoe_mount"]
    fit_info = {}
    for name in ("right", "left"):
        s = sides[name]
        fitted, patch_v, patch_f, gap, info = results[name]
        path = (out_dir / f"{name}_plantar.npz").resolve()
        np.savez_compressed(
            path, side=s["side"],
            vertices_m=np.asarray(patch_v @ s["basis"], np.float32),
            triangles=patch_f.astype(np.int32),
            hull_triangles=s["faces"].astype(np.int32),
            hull_vertices_m=np.asarray(fitted @ s["basis"], np.float32),
            axis_local=np.asarray(s["basis"][2, :], np.float32),
            neutral_gap_m=gap, column_anchor_neutral_m=s["anchors"],
        )
        mount[f"{name}_plantar_mesh"] = str(path)
        fit_info[name] = info
    out_cfg["plantar_registration"] = {
        "source_mesh": str(args_mesh.resolve()),
        "source_sha256": hashlib.sha256(args_mesh.read_bytes()).hexdigest(),
        "source_side": source_side,
        "source_calibration": str(source_cal.resolve()),
        "method": method,
        **fit_info,
    }
    output = out_dir / "summary.json"
    output.write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    return output


def _run_studio(
    args: argparse.Namespace,
    cfg: dict,
    sides: dict[str, dict],
    init_poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Interactive 6-DOF browser studio (Viser): drag/roll foot mesh in 6-DOF on fixed shoe + bounded fine-adjust."""
    import viser

    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(control_width="large", show_logo=False)

    poses = {k: [v[0].copy(), v[1].copy(), v[2].copy()] for k, v in init_poses.items()}
    state = {"active": "right", "sync": False, "last_ray": 0.0, "dirty_geom": True}
    lock = threading.Lock()

    with server.gui.add_folder("Foot & Camera", expand_by_default=True):
        foot_btn = server.gui.add_button_group("Active Foot", ("right", "left"))
        cam_row1 = server.gui.add_button_group("View A", ("Top", "Medial", "Lateral"))
        cam_row2 = server.gui.add_button_group("View B", ("Heel->Toe", "Toe->Heel", "Isometric"))
        show_hull = server.gui.add_checkbox("Show Full 3D Hull", True)
        show_patch = server.gui.add_checkbox("Show Plantar Patch", True)
        show_mtp = server.gui.add_checkbox("Show MTP Hinge", True)

    with server.gui.add_folder("6-DOF Foot Pose (Fixed Shoe)", expand_by_default=True):
        p0, e0, s0 = poses["right"]
        sx_sl = server.gui.add_slider("X Heel->Toe [mm]", -80.0, 220.0, 0.5, float(p0[0] * 1000.0))
        sy_sl = server.gui.add_slider("Y Left/Right [mm]", -80.0, 80.0, 0.5, float(p0[1] * 1000.0))
        sz_sl = server.gui.add_slider("Z Up/Down [mm]", -80.0, 80.0, 0.5, float(p0[2] * 1000.0))
        roll_sl = server.gui.add_slider("Roll [deg]", -45.0, 45.0, 0.25, float(e0[0]))
        pitch_sl = server.gui.add_slider("Pitch [deg]", -45.0, 45.0, 0.25, float(e0[1]))
        yaw_sl = server.gui.add_slider("Yaw [deg]", -180.0, 180.0, 0.25, float(e0[2]))

    with server.gui.add_folder("Foot Scaling & Clearance", expand_by_default=False):
        sc_x = server.gui.add_slider("Length Scale (X)", 0.70, 1.45, 0.005, float(s0[0]))
        sc_y = server.gui.add_slider("Width Scale (Y)", 0.70, 1.45, 0.005, float(s0[1]))
        sc_z = server.gui.add_slider("Height Scale (Z)", 0.70, 1.45, 0.005, float(s0[2]))
        lower_sl = server.gui.add_slider("Target Interference [mm]", 0.0, 12.0, 0.5, float(args.lower_mm))

    with server.gui.add_folder("Hybrid Actions", expand_by_default=True):
        seat_btn = server.gui.add_button("Seat -Interference [mm]")
        fine_btn = server.gui.add_button("Fine-Adjust Around Pose (±8mm, ±5°)")
        auto_btn = server.gui.add_button("Auto-Fit Plantar Sole")
        mirror_btn = server.gui.add_button("Mirror Active -> Other Foot")
        export_btn = server.gui.add_button("Export (.npz + summary.json)")
        status_md = server.gui.add_markdown("Ready.")

    stats_md = server.gui.add_markdown("")
    pose_sliders = (sx_sl, sy_sl, sz_sl, roll_sl, pitch_sl, yaw_sl, sc_x, sc_y, sc_z)

    # Gizmo + scene objects
    q0 = Rotation.from_euler("xyz", e0, degrees=True).as_quat()
    gizmo = server.scene.add_transform_controls(
        "/foot_gizmo", scale=0.11, position=tuple(p0.tolist()), wxyz=(float(q0[3]), float(q0[0]), float(q0[1]), float(q0[2])),
    )
    handles: dict[str, object] = {}

    def _set_camera(preset: str) -> None:
        sd = sides[state["active"]]
        ctr = sd["anchors"].mean(axis=0)
        med_y = 1.0 if sd["side"] == "r" else -1.0
        spec_map = {
            "Top": (ctr + [0.0, 0.0, 0.85], (1.0, 0.0, 0.0), 16.0),
            "Medial": (ctr + [0.0, 0.85 * med_y, 0.02], (0.0, 0.0, 1.0), 16.0),
            "Lateral": (ctr + [0.0, -0.85 * med_y, 0.02], (0.0, 0.0, 1.0), 16.0),
            "Heel->Toe": (ctr + [-0.85, 0.0, 0.03], (0.0, 0.0, 1.0), 16.0),
            "Toe->Heel": (ctr + [0.85, 0.0, 0.03], (0.0, 0.0, 1.0), 16.0),
            "Isometric": (ctr + [0.32, 0.32 * med_y, 0.24], (0.0, 0.0, 1.0), 42.0),
        }
        cam_pos, up_dir, fov_deg = spec_map[preset]
        for client in server.get_clients().values():
            client.camera.up_direction = up_dir
            client.camera.fov = float(np.radians(fov_deg))
            client.camera.position = tuple(cam_pos.tolist())
            client.camera.look_at = tuple(ctr.tolist())

    def _sync_sliders_and_gizmo(name: str) -> None:
        pos, eul, scl = poses[name]
        state["sync"] = True
        try:
            sx_sl.value, sy_sl.value, sz_sl.value = float(pos[0] * 1000), float(pos[1] * 1000), float(pos[2] * 1000)
            roll_sl.value, pitch_sl.value, yaw_sl.value = float(eul[0]), float(eul[1]), float(eul[2])
            sc_x.value, sc_y.value, sc_z.value = float(scl[0]), float(scl[1]), float(scl[2])
            q = Rotation.from_euler("xyz", eul, degrees=True).as_quat()
            gizmo.position = tuple(pos.tolist())
            gizmo.wxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        finally:
            state["sync"] = False

    def _refresh_scene(rebuild_hull: bool = False) -> None:
        with lock:
            name = state["active"]
            sd = sides[name]
            pos, eul, scl = poses[name]
            oriented = transform_mesh(sd["base_centered"], pos, eul, scl)
            pv, pf, gap = extract_plantar_patch(oriented, sd["faces"], sd["anchors"], sd["top_z"], sd["heel_center_z"])
            rgb = _gap_rgb(gap)
            st = _registration_stats(gap, sd["anchors"], sd["area"], sd["side"])

            # Fixed Digital Shoe visual primitives
            col_top = np.column_stack((sd["anchors"][:, :2], sd["top_z"])).astype(np.float32)
            col_bot = sd["anchors"].astype(np.float32)
            handles["tops"] = server.scene.add_point_cloud(
                "/shoe/tops", points=col_top, colors=rgb, point_size=0.0043, point_shape="square",
            )
            handles["bots"] = server.scene.add_point_cloud(
                "/shoe/bots", points=col_bot, colors=(80, 95, 115), point_size=0.0020, point_shape="circle",
            )
            segs = np.stack((col_bot, col_top), axis=1).astype(np.float32)
            seg_cols = np.repeat(rgb[:, None, :], 2, axis=1)
            handles["stems"] = server.scene.add_line_segments("/shoe/stems", points=segs, colors=seg_cols, thickness=0.0012)
            if sd["mtp_line"] is not None:
                handles["mtp"] = server.scene.add_line_segments(
                    "/shoe/mtp", points=sd["mtp_line"][None, :, :], colors=np.array([[[255, 150, 0], [255, 150, 0]]], np.uint8),
                    thickness=0.0025, visible=bool(show_mtp.value),
                )

            # Movable hull (parented to gizmo so 6-DOF drags move at 60 FPS) + world plantar patch
            if rebuild_hull or "hull" not in handles:
                handles["hull"] = server.scene.add_mesh_simple(
                    "/foot_gizmo/hull",
                    vertices=(sd["base_centered"] * scl[None, :]).astype(np.float32),
                    faces=sd["faces"],
                    color=(190, 200, 215), opacity=0.28, side="double", visible=bool(show_hull.value),
                )
            if len(pf):
                handles["patch"] = server.scene.add_mesh_simple(
                    "/shoe/plantar_patch", vertices=pv.astype(np.float32), faces=pf.astype(np.int32),
                    color=(0, 200, 215), opacity=0.88, side="double", visible=bool(show_patch.value),
                )
            med_side_txt = "+Y" if sd["side"] == "r" else "-Y"
            stats_md.content = (
                f"### {name.upper()} Coverage (`Medial={med_side_txt}`)\n"
                f"- **Ray Hits:** `{st['hits']} / {st['total']}` (**`TOP_FREE={st['free']}`**: Medial `{st['med_free']}`, Lateral `{st['lat_free']}`)\n"
                f"- **Area <= 5 mm:** `{st['area5']:.1f} cm²` (Heel `{st['heel5']:.1f}` | Mid `{st['mid5']:.1f}` | Fore `{st['fore5']:.1f}`)\n"
                f"- **Gap [mm]:** min `{st['min_mm']:+.1f}`, median `{st['med_mm']:+.1f}`\n"
                f"- **Size (L × W):** `{np.ptp(oriented[:,0])*1000:.1f} × {np.ptp(oriented[:,1])*1000:.1f} mm` (outsole `{np.ptp(sd['anchors'][:,0])*1000:.1f} × {np.ptp(sd['anchors'][:,1])*1000:.1f} mm`)"
            )

    @gizmo.on_update
    def _on_gizmo(_) -> None:
        if state["sync"]:
            return
        now = time.perf_counter()
        if now - state["last_ray"] < 0.03:
            return
        state["last_ray"] = now
        name = state["active"]
        q_wxyz = np.asarray(gizmo.wxyz, dtype=np.float64)
        eul = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_euler("xyz", degrees=True)
        poses[name][0] = np.asarray(gizmo.position, dtype=np.float64)
        poses[name][1] = eul
        state["sync"] = True
        try:
            sx_sl.value, sy_sl.value, sz_sl.value = float(poses[name][0][0] * 1000), float(poses[name][0][1] * 1000), float(poses[name][0][2] * 1000)
            roll_sl.value, pitch_sl.value, yaw_sl.value = float(eul[0]), float(eul[1]), float(eul[2])
        finally:
            state["sync"] = False
        _refresh_scene(rebuild_hull=False)

    def _on_slider(_) -> None:
        if state["sync"]:
            return
        name = state["active"]
        prev_scl = poses[name][2].copy()
        poses[name][0] = np.array([sx_sl.value, sy_sl.value, sz_sl.value], dtype=np.float64) / 1000.0
        poses[name][1] = np.array([roll_sl.value, pitch_sl.value, yaw_sl.value], dtype=np.float64)
        poses[name][2] = np.array([sc_x.value, sc_y.value, sc_z.value], dtype=np.float64)
        state["sync"] = True
        try:
            q = Rotation.from_euler("xyz", poses[name][1], degrees=True).as_quat()
            gizmo.position = tuple(poses[name][0].tolist())
            gizmo.wxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        finally:
            state["sync"] = False
        _refresh_scene(rebuild_hull=not np.allclose(prev_scl, poses[name][2]))

    for sl in pose_sliders:
        sl.on_update(_on_slider)

    @show_hull.on_update
    def _(_):
        if "hull" in handles:
            handles["hull"].visible = bool(show_hull.value)

    @show_patch.on_update
    def _(_):
        if "patch" in handles:
            handles["patch"].visible = bool(show_patch.value)

    @show_mtp.on_update
    def _(_):
        if "mtp" in handles:
            handles["mtp"].visible = bool(show_mtp.value)

    @foot_btn.on_click
    def _(_):
        state["active"] = str(foot_btn.value)
        _sync_sliders_and_gizmo(state["active"])
        _refresh_scene(rebuild_hull=True)
        _set_camera("Top")

    @cam_row1.on_click
    def _(_):
        _set_camera(str(cam_row1.value))

    @cam_row2.on_click
    def _(_):
        _set_camera(str(cam_row2.value))

    @seat_btn.on_click
    def _(_):
        name = state["active"]
        sd = sides[name]
        pos, eul, scl = poses[name]
        v = transform_mesh(sd["base_centered"], pos, eul, scl)
        g = plantar_height(v, sd["anchors"][:, :2]) - sd["top_z"]
        if np.isfinite(g).any():
            pos[2] -= float(np.nanmin(g) + lower_sl.value / 1000.0)
            _sync_sliders_and_gizmo(name)
            _refresh_scene(rebuild_hull=False)
            status_md.content = f"Seated `{name}` to `{ -lower_sl.value:+.1f} mm` interference."

    @fine_btn.on_click
    def _(_):
        name = state["active"]
        sd = sides[name]
        status_md.content = f"Optimizing around `{name}` manual pose..."
        p_new, e_new, s_new = fine_adjust_pose(
            sd["base_centered"], sd["faces"], sd["anchors"], sd["top_z"], sd["bonded"], sd["heel_center_z"],
            poses[name][0], poses[name][1], poses[name][2], lower_mm=float(lower_sl.value),
            xy_bound_m=0.008, angle_bound_deg=5.0, width_bound=0.04,
        )
        poses[name] = [p_new, e_new, s_new]
        _sync_sliders_and_gizmo(name)
        _refresh_scene(rebuild_hull=True)
        status_md.content = f"Fine-adjusted `{name}` cleanly around manual pose!"

    @auto_btn.on_click
    def _(_):
        name = state["active"]
        sd = sides[name]
        status_md.content = f"Running plantar-only auto-fit for `{name}`..."
        p_new, e_new, s_new = fit_plantar_auto(
            sd["base_centered"], sd["faces"], sd["anchors"], sd["rest"], sd["bonded"],
            sd["spacing"], sd["heel_center_z"], sd["foot_x_bounds"], lower_mm=float(lower_sl.value),
        )
        poses[name] = [p_new, e_new, s_new]
        _sync_sliders_and_gizmo(name)
        _refresh_scene(rebuild_hull=True)
        status_md.content = f"Auto-fitted `{name}` using plantar sole."

    @mirror_btn.on_click
    def _(_):
        src_name = state["active"]
        dst_name = "left" if src_name == "right" else "right"
        p_s, e_s, s_s = poses[src_name]
        # Mirror across world X-Z plane (Y flips) around outsole center
        ctr_src = sides[src_name]["anchors"].mean(axis=0)
        ctr_dst = sides[dst_name]["anchors"].mean(axis=0)
        rel = p_s - ctr_src
        p_d = ctr_dst + np.array([rel[0], -rel[1], rel[2]])
        e_d = np.array([-e_s[0], e_s[1], -e_s[2]])
        poses[dst_name] = [p_d, e_d, s_s.copy()]
        status_md.content = f"Mirrored `{src_name}` pose -> `{dst_name}`."

    @export_btn.on_click
    def _(_):
        results = {}
        for name in ("right", "left"):
            sd = sides[name]
            pos, eul, scl = poses[name]
            fitted = transform_mesh(sd["base_centered"], pos, eul, scl)
            pv, pf, gap = extract_plantar_patch(fitted, sd["faces"], sd["anchors"], sd["top_z"], sd["heel_center_z"])
            st = _registration_stats(gap, sd["anchors"], sd["area"], sd["side"])
            results[name] = (fitted, pv, pf, gap, {
                "pose_pos_m": pos.tolist(),
                "pose_euler_xyz_deg": eul.tolist(),
                "pose_scales": scl.tolist(),
                "lower_from_first_touch_mm": float(lower_sl.value),
                "fitted_length_mm": float(np.ptp(fitted[:, 0]) * 1000.0),
                "fitted_width_mm": float(np.ptp(fitted[:, 1]) * 1000.0),
                "ray_hits": st["hits"],
                "area_within_5mm_cm2": st["area5"],
                "area_by_region_cm2": {"heel": st["heel5"], "midfoot": st["mid5"], "forefoot": st["fore5"]},
                "medial_free_cols": st["med_free"],
                "lateral_free_cols": st["lat_free"],
                "neutral_gap_mm_quantiles": (np.nanpercentile(gap, [0, 10, 25, 50, 75, 90, 100]) * 1000).tolist() if np.isfinite(gap).any() else [],
            })
        out_json = _export_registration(
            args.out, cfg, args.mesh, args.source_side, args.shoe_calibration, sides, results,
            method="Interactive 6-DOF + bounded plantar fine-adjust.",
        )
        status_md.content = f"Saved `{out_json}`!"

    _sync_sliders_and_gizmo("right")
    _refresh_scene(rebuild_hull=True)
    print(f"\n[studio] Viser 6-DOF Registration Studio running at: http://127.0.0.1:{server.get_port()}", flush=True)
    print(f"[studio] Output directory on Export: {args.out.resolve()}", flush=True)
    while True:
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Watertight convex scan, +X forward and +Z up, in metres")
    parser.add_argument("--source-side", choices=("r", "l"), required=True)
    parser.add_argument("--shoe-calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lower-mm", type=float, default=6.0,
        help="Lower the seated plantar hull from first touch to close the arch/forefoot air gap (mm).",
    )
    parser.add_argument("--studio", action="store_true", help="Launch interactive 6-DOF Viser studio")
    parser.add_argument("--auto-plantar", action="store_true", help="Use improved plantar-sole auto-fit + fine-adjust")
    parser.add_argument("--port", type=int, default=8080, help="Port for --studio Viser server")
    args = parser.parse_args()
    source = trimesh.load(args.mesh, force="mesh", process=True)
    if not source.is_watertight or not source.is_convex or not source.is_winding_consistent:
        raise ValueError("Expected a watertight convex foot mesh with consistent winding")
    cfg = json.loads(args.shoe_calibration.read_text(encoding="utf-8"))
    model = get_spec(locomotion=True, digital_shoes=True, subject_scale=cfg.get("subject_scale")).compile()
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)
    sides = _prepare_sides(cfg, source, args.source_side, model, neutral)

    if args.studio:
        init_poses = {}
        mount = cfg["shoe_mount"]
        pr = cfg.get("plantar_registration", {})
        for name in ("right", "left"):
            sd = sides[name]
            pr_side = pr.get(name, {}) if isinstance(pr, dict) else {}
            if all(k in pr_side for k in ("pose_pos_m", "pose_euler_xyz_deg", "pose_scales")):
                init_poses[name] = (
                    np.asarray(pr_side["pose_pos_m"], dtype=np.float64),
                    np.asarray(pr_side["pose_euler_xyz_deg"], dtype=np.float64),
                    np.asarray(pr_side["pose_scales"], dtype=np.float64),
                )
                continue
            existing = mount.get(f"{name}_plantar_mesh")
            if existing and Path(existing).exists():
                with np.load(existing, allow_pickle=False) as mp:
                    if "hull_vertices_m" in mp.files:
                        hv_w = np.asarray(mp["hull_vertices_m"], dtype=np.float64) @ sd["basis"].T
                        init_poses[name] = _pose_from_existing_hull(sd["base_centered"], hv_w)
                        continue
            init_poses[name] = fit_plantar_auto(
                sd["base_centered"], sd["faces"], sd["anchors"], sd["rest"], sd["bonded"],
                sd["spacing"], sd["heel_center_z"], sd["foot_x_bounds"], lower_mm=args.lower_mm,
            )
        _run_studio(args, cfg, sides, init_poses)
        return

    results = {}
    for name in ("right", "left"):
        sd = sides[name]
        if args.auto_plantar:
            pos, eul, scl = fit_plantar_auto(
                sd["base_centered"], sd["faces"], sd["anchors"], sd["rest"], sd["bonded"],
                sd["spacing"], sd["heel_center_z"], sd["foot_x_bounds"], lower_mm=args.lower_mm,
            )
            fitted = transform_mesh(sd["base_centered"], pos, eul, scl)
            pv, pf, gap = extract_plantar_patch(fitted, sd["faces"], sd["anchors"], sd["top_z"], sd["heel_center_z"])
            st = _registration_stats(gap, sd["anchors"], sd["area"], sd["side"])
            info = {
                "pose_pos_m": pos.tolist(), "pose_euler_xyz_deg": eul.tolist(), "pose_scales": scl.tolist(),
                "lower_from_first_touch_mm": float(args.lower_mm),
                "fitted_length_mm": float(np.ptp(fitted[:, 0]) * 1000.0),
                "fitted_width_mm": float(np.ptp(fitted[:, 1]) * 1000.0),
                "ray_hits": st["hits"], "area_within_5mm_cm2": st["area5"],
                "area_by_region_cm2": {"heel": st["heel5"], "midfoot": st["mid5"], "forefoot": st["fore5"]},
                "medial_free_cols": st["med_free"], "lateral_free_cols": st["lat_free"],
            }
        else:
            verts = sd["base_centered"] + np.asarray(source.vertices).mean(axis=0) * np.array([1.0, 1.0 if sd["side"] == args.source_side else -1.0, 1.0])
            fitted, pv, pf, gap, info = fit_plantar_surface(
                verts, sd["faces"], sd["anchors"], sd["rest"], sd["bonded"], sd["spacing"],
                sd["heel_center_z"], sd["foot_x_bounds"], lower_mm=args.lower_mm,
            )
        results[name] = (fitted, pv, pf, gap, info)

    method = (
        "Plantar-only auto-fit + bounded local polish around sole footprint."
        if args.auto_plantar else
        "Convex footprint fit, MS-Human length, recentered outsole bounds, unloaded heel/forefoot seating, "
        "and a plantar cut at the heel capsule center."
    )
    output = _export_registration(args.out, cfg, args.mesh, args.source_side, args.shoe_calibration, sides, results, method)
    print(json.dumps(json.loads(output.read_text(encoding="utf-8"))["plantar_registration"], indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

"""Build ONE canonical anatomical plantar surface + zero-warp canonical shoe artifacts (FR3 & Dev3).

First-principles foot-to-shoe attachment:
1. ONE canonical lasted plantar surface (from the US9 Instron shoe last STL, attachment post cut off,
   plantar tripod leveled to Z=0, baked-in toe rocker neutralized ahead of the 12° MTP hinge so q_mtp=0
   is flat standing neutral) registered to MS-Human-700's neutral right foot skeleton, plus an EXACT
   Y-mirror left foot. Identical across ALL shoes and subjects.
2. ONE canonical rigid alignment per shoe model (FR3, Dev3) fitted purely geometrically to that ONE
   canonical plantar surface using the exact Warp raycast & MTP kinematics used by ShoeContact.
3. The rigid CAD-frame rotation is baked cleanly into data/canonical_shoes/{FR3,Dev3}_{right,left}.json
   so runtime mount is zero-warp (offset=[0,0,0], pitch=roll=yaw=0), exact 0.0000 mm L/R mirror, and
   invariant across human foot_scale in [0.92, 1.15].
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_FREE, TOP_PRESSED, _raycast_plantar
from digital_shoe.runtime import SHEAR_LAYER_FRACTION
from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import MTP_AXIS_OBLIQUITY_DEG, SubjectScale
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    _moving_plantar_rays,
    _ToeSurface,
    load_foot_shoe,
    mount_rotation,
    mounted_anchors,
    scale_shoe_footprint,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOOT_SCAN = Path(r"D:\Biomotions\newton\DigitalInstron\Instron Shoe Last Size 9 6drop merged attachment 1.STL")
DEFAULT_REAL_FOOT_SCAN = Path(r"D:\Biomotions\newton\FeetFinder\0002-B.obj")
DEFAULT_HEEL_ARCH_BLEND = 0.30
DEFAULT_OUT_DIR = ROOT / "data" / "canonical_shoes"

HUMAN_MTP_STIFFNESS_NM_RAD = 15.0
OUTSOLE_RUBBER_SHEAR_MODULUS_PA = 365_000.0
OUTSOLE_SHEAR_STIFFNESS_PA_PER_M = 2.0e7
DIGITAL_SHOE_OUTPUTS = Path(r"D:\Biomotions\digital-shoe\outputs\catalog\tested")

SHOE_SPECS = {
    "FR3": {
        "right_src": DIGITAL_SHOE_OUTPUTS / "puma-fast-r-nitro-elite-3/digital_shoe/digital_shoe_right.json",
        "left_src": DIGITAL_SHOE_OUTPUTS / "puma-fast-r-nitro-elite-3/digital_shoe/digital_shoe.json",
        "mass_kg": 0.173,
        "human_mtp_stiffness_nm_rad": HUMAN_MTP_STIFFNESS_NM_RAD,
        "shoe_bending_stiffness_nm_rad": 0.0,
        "mtp_stiffness_nm_rad": HUMAN_MTP_STIFFNESS_NM_RAD,
        "measured_bending_stiffness_nm_rad": 0.0,
    },
    "Dev3": {
        "right_src": DIGITAL_SHOE_OUTPUTS / "puma-deviate-nitro-elite-3/digital_shoe/digital_shoe_right.json",
        "left_src": DIGITAL_SHOE_OUTPUTS / "puma-deviate-nitro-elite-3/digital_shoe/digital_shoe.json",
        "mass_kg": 0.204,
        "human_mtp_stiffness_nm_rad": HUMAN_MTP_STIFFNESS_NM_RAD,
        "shoe_bending_stiffness_nm_rad": 0.0,
        "mtp_stiffness_nm_rad": HUMAN_MTP_STIFFNESS_NM_RAD,
        "measured_bending_stiffness_nm_rad": 0.0,
    },
}

CONTACT_DEFAULTS = {
    "friction": 0.8,
    "normal_damping": 0.0,
    "outsole_shear_stiffness_pa_per_m": OUTSOLE_SHEAR_STIFFNESS_PA_PER_M,
    "bristle_damping_time_s": 0.001,
}


@wp.kernel
def _sample_plantar_z(
    mesh: wp.uint64,
    pts: wp.array[wp.vec3],
    z_start: float,
    max_t: float,
    out_z: wp.array[float],
    out_hit: wp.array[int],
):
    i = wp.tid()
    p = pts[i]
    hit = wp.mesh_query_ray(mesh, wp.vec3(p[0], p[1], z_start), wp.vec3(0.0, 0.0, 1.0), max_t)
    if hit.result and hit.normal[2] < 0.0:
        out_z[i] = z_start + hit.t
        out_hit[i] = 1
    else:
        out_z[i] = 0.0
        out_hit[i] = 0


def blend_real_heel_arch(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    last_foot: dict,
    real_scan: Path,
    *,
    alpha: float = DEFAULT_HEEL_ARCH_BLEND,
    x_blend0: float = 0.020,
    x_blend1: float = 0.055,
) -> dict:
    """Blend anatomical heel pad & medial arch from a real foot scan onto the clean lasted forefoot/toes."""
    if alpha <= 0.0:
        return last_foot
    real_foot = build_canonical_foot(model, d, real_scan)
    lr, ll = last_foot["right"], last_foot["left"]
    rr = real_foot["right"]

    hull_last = lr["hull_w"].copy()
    fhull_last = lr["hull_f"]
    pv_last = lr["patch_w"]

    # Match real foot's forefoot Y bounds to the lasted foot's Y bounds so medial arch & heel align cleanly.
    v_real = rr["hull_w"].copy()
    f_real = rr["hull_f"]
    l_ball = pv_last[(pv_last[:, 0] > 0.03) & (pv_last[:, 0] < 0.07)]
    r_ball = v_real[(v_real[:, 0] > 0.03) & (v_real[:, 0] < 0.07)]
    l_y0, l_y1 = float(l_ball[:, 1].min()), float(l_ball[:, 1].max())
    r_y0, r_y1 = float(r_ball[:, 1].min()), float(r_ball[:, 1].max())
    sy_match = (l_y1 - l_y0) / max(r_y1 - r_y0, 1e-6)
    v_real[:, 1] = 0.5 * (l_y0 + l_y1) + (v_real[:, 1] - 0.5 * (r_y0 + r_y1)) * sy_match

    heel_g = model.geom("calcn_skin_1_r").id
    heel_center_z = float(d.geom_xpos[heel_g, 2])
    sole_z = float(lr["sole_z"])

    tri_r = v_real[f_real]
    nr = np.cross(tri_r[:, 1] - tri_r[:, 0], tri_r[:, 2] - tri_r[:, 0])
    nrl = np.linalg.norm(nr, axis=1)
    good_r = (nrl > 1e-12) & (nr[:, 2] < -0.10 * nrl)
    rp_v, rp_f, _ = trimesh.intersections.slice_faces_plane(
        v_real, f_real[good_r], [0.0, 0.0, -1.0], [0.0, 0.0, heel_center_z + 0.015],
    )
    used_r, inv_r = np.unique(rp_f, return_inverse=True)
    rp_v = np.ascontiguousarray(rp_v[used_r], dtype=np.float32)
    rp_f = inv_r.reshape(-1, 3).astype(np.int32)

    dev = "cpu"
    real_wp = wp.Mesh(
        points=wp.array(rp_v, dtype=wp.vec3, device=dev),
        indices=wp.array(rp_f.ravel(), device=dev),
    )

    n_v = len(hull_last)
    t = np.clip((hull_last[:, 0] - x_blend0) / max(x_blend1 - x_blend0, 1e-6), 0.0, 1.0)
    w_x = 1.0 - t * t * (3.0 - 2.0 * t)
    plantar_mask = (w_x > 1e-4) & (hull_last[:, 2] <= heel_center_z + 0.005)

    pts_wp = wp.array(hull_last.astype(np.float32), dtype=wp.vec3, device=dev)
    z_wp = wp.empty(n_v, dtype=wp.float32, device=dev)
    h_wp = wp.empty(n_v, dtype=wp.int32, device=dev)
    wp.launch(
        _sample_plantar_z, n_v,
        inputs=[real_wp.id, pts_wp, float(sole_z - 0.05), 0.12],
        outputs=[z_wp, h_wp], device=dev,
    )
    z_hit = z_wp.numpy().astype(np.float64)
    is_hit = h_wp.numpy().astype(bool)

    miss_mask = plantar_mask & (~is_hit)
    if miss_mask.any():
        tree = cKDTree(rp_v[:, :2])
        dists, idxs = tree.query(hull_last[miss_mask, :2])
        z_extrap = np.minimum(rp_v[idxs, 2].astype(np.float64) + 1.2 * dists, heel_center_z + 0.005)
        z_hit[miss_mask] = np.maximum(hull_last[miss_mask, 2], z_extrap)

    z_taper = np.clip((heel_center_z + 0.005 - hull_last[:, 2]) / 0.015, 0.0, 1.0)
    w_eff = float(alpha) * w_x * z_taper
    hull_hyb_r = hull_last.copy()
    hull_hyb_r[plantar_mask, 2] = (
        w_eff[plantar_mask] * z_hit[plantar_mask]
        + (1.0 - w_eff[plantar_mask]) * hull_last[plantar_mask, 2]
    )

    tri_h = hull_hyb_r[fhull_last]
    nh = np.cross(tri_h[:, 1] - tri_h[:, 0], tri_h[:, 2] - tri_h[:, 0])
    nhl = np.linalg.norm(nh, axis=1)
    good_h = (nhl > 1e-12) & (nh[:, 2] < -0.20 * nhl)
    pv_hyb_r, pf_hyb_r, _ = trimesh.intersections.slice_faces_plane(
        hull_hyb_r, fhull_last[good_h], [0.0, 0.0, -1.0], [0.0, 0.0, heel_center_z],
    )
    used_h, inv_h = np.unique(pf_hyb_r, return_inverse=True)
    pv_hyb_r = pv_hyb_r[used_h]
    pf_hyb_r = inv_h.reshape(-1, 3).astype(np.int32)

    hull_hyb_l = hull_hyb_r.copy()
    hull_hyb_l[:, 1] *= -1.0
    pv_hyb_l = pv_hyb_r.copy()
    pv_hyb_l[:, 1] *= -1.0
    fhull_hyb_l = fhull_last[:, [0, 2, 1]].copy()
    pf_hyb_l = pf_hyb_r[:, [0, 2, 1]].copy()

    hx = pv_hyb_r[:, 0]
    ym = float(np.median(pv_hyb_r[:, 1]))
    hz_h = float(np.percentile(pv_hyb_r[(hx > -0.10) & (hx < -0.05), 2], 5))
    hz_b = float(np.percentile(pv_hyb_r[(hx > 0.03) & (hx < 0.075), 2], 10))
    hz_a = float(np.percentile(pv_hyb_r[(hx > -0.02) & (hx < 0.02) & (pv_hyb_r[:, 1] > ym), 2], 25))
    print(
        f"[Hybrid Foot R alpha={alpha:.2f}] verts={len(pv_hyb_r)}, faces={len(pf_hyb_r)} | "
        f"heel={hz_h*1e3:+.2f}mm, ball={hz_b*1e3:+.2f}mm, med_arch={hz_a*1e3:+.2f}mm (+{(hz_a-hz_h)*1e3:.1f}mm arch lift)"
    )
    return {
        "right": {
            **lr,
            "hull_w": hull_hyb_r, "hull_f": fhull_last,
            "patch_w": pv_hyb_r, "patch_f": pf_hyb_r,
            "patch_local": ((pv_hyb_r - lr["cal_p"]) @ lr["cal_R"]).astype(np.float32),
        },
        "left": {
            **ll,
            "hull_w": hull_hyb_l, "hull_f": fhull_hyb_l,
            "patch_w": pv_hyb_l, "patch_f": pf_hyb_l,
            "patch_local": ((pv_hyb_l - ll["cal_p"]) @ ll["cal_R"]).astype(np.float32),
        },
    }


def _flatten_toe_rocker(
    verts: np.ndarray,
    faces: np.ndarray,
    mtp_w: np.ndarray,
    mtp_ax: np.ndarray,
    sole_z: float,
    alpha_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rigidly un-rock the toe half ahead of the MTP plane around the plantar MTP line so q_mtp=0 is flat."""
    if abs(alpha_rad) < 1e-5:
        return verts, faces
    mtp_n = np.cross(mtp_ax, [0.0, 0.0, 1.0])
    mtp_n /= np.linalg.norm(mtp_n)
    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, -mtp_n, mtp_w)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, mtp_n, mtp_w)
    piv_sole = np.array([mtp_w[0], mtp_w[1], sole_z], dtype=np.float64)
    R_flat = Rotation.from_rotvec(mtp_ax * alpha_rad).as_matrix()
    toe_v = piv_sole + (toe_v - piv_sole) @ R_flat.T
    merged_v = np.vstack([heel_v, toe_v])
    merged_f = np.vstack([heel_f, toe_f + len(heel_v)]).astype(np.int32)
    return merged_v, merged_f


def build_canonical_foot(model: mujoco.MjModel, d: mujoco.MjData, foot_scan: Path) -> dict:
    """Build ONE upright weight-bearing lasted right foot (+ exact Y-mirror left foot) on MS-Human-700."""
    src = trimesh.load(foot_scan, force="mesh", process=True)
    v_raw = np.asarray(src.vertices, dtype=np.float64)
    f_raw = np.asarray(src.faces, dtype=np.int32)
    if float(np.ptp(v_raw, axis=0).max()) > 10.0:
        v_raw *= 1e-3  # mm -> m

    # Map to MS-Human-700 RIGHT foot world convention (+X forward, +Y medial/left, +Z up).
    # Instron Shoe Last STL is +Z heel->toe, +X medial, +Y up (det=+1 proper rotation).
    # Legacy Blender Y-up OBJ (e.g. 0002-B.obj) is +X heel->toe, +Z medial, +Y up.
    ext_raw = np.ptp(v_raw, axis=0)
    is_instron_last = bool(ext_raw[2] > ext_raw[0])
    if is_instron_last:
        v0 = np.column_stack([v_raw[:, 2], v_raw[:, 0], v_raw[:, 1]])
        f0 = f_raw.copy()
        # Cut off the Instron upper mounting post + top flange above +36 mm from sole bottom.
        z_cut = float(v0[:, 2].min()) + 0.036
        v0, f0, _ = trimesh.intersections.slice_faces_plane(v0, f0, [0.0, 0.0, -1.0], [0.0, 0.0, z_cut])
        used, inv = np.unique(f0, return_inverse=True)
        v0 = v0[used]
        f0 = inv.reshape(-1, 3).astype(np.int32)
    else:
        v0 = np.column_stack([v_raw[:, 0], v_raw[:, 2], v_raw[:, 1]])
        f0 = f_raw[:, [0, 2, 1]].copy()

    tri0 = v0[f0]
    n0 = np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])
    c0 = tri0.mean(axis=1)
    if np.mean(n0[c0[:, 2] < np.percentile(c0[:, 2], 15), 2]) > 0:
        f0 = f0[:, [0, 2, 1]].copy()

    # 1. Align longitudinal axis (+X) using lowest 18 mm of sole
    sole0 = v0[v0[:, 2] < v0[:, 2].min() + 0.018]
    _, eig = np.linalg.eigh(np.cov(sole0[:, :2].T))
    pa = eig[:, 1]
    if pa[0] < 0:
        pa = -pa
    v1 = (v0 - v0.mean(axis=0)) @ Rotation.from_euler("z", -np.arctan2(pa[1], pa[0])).as_matrix().T
    # Verify medial (+Y) handedness: medial toe apex sits on +Y (big toe side)
    if v1[v1[:, 0] > np.percentile(v1[:, 0], 98), 1].mean() <= 0:
        raise RuntimeError("Expected big toe / medial apex on +Y (medial right foot)")

    # 2. Level the standing weight-bearing tripod (heel pad + medial ball + lateral ball) to exact Z=0
    x_min, x_max = v1[:, 0].min(), v1[:, 0].max()
    L0 = x_max - x_min
    heel_pts = v1[(v1[:, 0] >= x_min + 0.10 * L0) & (v1[:, 0] <= x_min + 0.26 * L0)]
    ball_pts = v1[(v1[:, 0] >= x_min + 0.60 * L0) & (v1[:, 0] <= x_min + 0.74 * L0)]
    y_bmid = float(np.median(ball_pts[:, 1]))
    p_heel = heel_pts[heel_pts[:, 2] <= np.percentile(heel_pts[:, 2], 5)].mean(axis=0)
    bmed = ball_pts[ball_pts[:, 1] >= y_bmid]
    blat = ball_pts[ball_pts[:, 1] < y_bmid]
    p_bmed = bmed[bmed[:, 2] <= np.percentile(bmed[:, 2], 5)].mean(axis=0)
    p_blat = blat[blat[:, 2] <= np.percentile(blat[:, 2], 5)].mean(axis=0)
    n_sole = np.cross(p_bmed - p_heel, p_blat - p_heel)
    if n_sole[2] < 0:
        n_sole = -n_sole
    n_sole /= np.linalg.norm(n_sole)
    rot_axis = np.cross(n_sole, [0.0, 0.0, 1.0])
    rot_angle = np.arcsin(np.clip(np.linalg.norm(rot_axis), 0.0, 1.0))
    v2 = (
        v1 @ Rotation.from_rotvec(rot_axis / np.linalg.norm(rot_axis) * rot_angle).as_matrix().T
        if rot_angle > 1e-8
        else v1.copy()
    )

    # Fine-tune yaw so plantar outline midline (heel 12-26% -> ball 60-76%) runs strictly along +X
    x_min2, x_max2 = v2[:, 0].min(), v2[:, 0].max()
    L2 = x_max2 - x_min2
    h2 = v2[(v2[:, 0] >= x_min2 + 0.12 * L2) & (v2[:, 0] <= x_min2 + 0.26 * L2)]
    b2 = v2[(v2[:, 0] >= x_min2 + 0.60 * L2) & (v2[:, 0] <= x_min2 + 0.76 * L2)]
    if is_instron_last:
        hc = np.array([float(np.median(h2[:, 0])), 0.5 * (float(h2[:, 1].min()) + float(h2[:, 1].max()))])
        bc = np.array([float(np.median(b2[:, 0])), 0.5 * (float(b2[:, 1].min()) + float(b2[:, 1].max()))])
    else:
        hc = h2[h2[:, 2] <= np.percentile(h2[:, 2], 15)].mean(axis=0)[:2]
        bc = b2[b2[:, 2] <= np.percentile(b2[:, 2], 15)].mean(axis=0)[:2]
    v3 = v2 @ Rotation.from_euler("z", -np.arctan2(bc[1] - hc[1], bc[0] - hc[0])).as_matrix().T

    # 3. Scale & place cleanly onto MS-Human-700 right foot skeleton
    heel_g = model.geom("calcn_skin_1_r").id
    mtp_j = model.joint("mtp_angle_r").id
    cal_id = model.body("calcn_r").id
    cal_p = d.xpos[cal_id].copy()
    cal_R = d.xmat[cal_id].reshape(3, 3).copy()
    mtp_w_r = d.xanchor[mtp_j].copy()
    mtp_ax_r = d.xaxis[mtp_j].copy()

    raw_len = float(v3[:, 0].max() - v3[:, 0].min())
    ball_band = v3[(v3[:, 0] > v3[:, 0].min() + 0.60 * raw_len) & (v3[:, 0] < v3[:, 0].min() + 0.80 * raw_len)]
    raw_wid = float(ball_band[:, 1].max() - ball_band[:, 1].min())

    target_len = 0.260   # 260 mm canonical foot: X in [-115.0, +145.0] mm, MTP at +63.8 mm (68.8%)
    target_wid = 0.090 if is_instron_last else 0.096  # 90 mm lasted forefoot fits cleanly inside insole sidewall cup
    sx = target_len / raw_len
    sy = target_wid / raw_wid
    sz = 0.5 * (sx + sy)
    v4 = v3 * np.array([sx, sy, sz])

    heel_depth = float(model.geom_size[heel_g, 0] + model.geom_size[heel_g, 1] * abs(d.geom_xmat[heel_g, 8]))
    heel_bottom_z = float(d.geom_xpos[heel_g, 2] - heel_depth)
    x4_min = float(v4[:, 0].min())
    hb4 = v4[
        (v4[:, 0] < x4_min + 0.28 * target_len)
        | ((v4[:, 0] > x4_min + 0.60 * target_len) & (v4[:, 0] < x4_min + 0.76 * target_len))
    ]
    sole_z_ref = float(np.percentile(hb4[:, 2], 3))
    foot_target_y = float(d.geom_xpos[heel_g, 1])  # -77.4 mm (exact same Y anchor as mounted_anchors)
    if is_instron_last:
        ball4 = v4[(v4[:, 0] > x4_min + 0.60 * target_len) & (v4[:, 0] < x4_min + 0.78 * target_len)]
        heel4 = v4[v4[:, 0] < x4_min + 0.28 * target_len]
        foot_y_ctr = 0.5 * (
            0.5 * (float(heel4[:, 1].min()) + float(heel4[:, 1].max()))
            + 0.5 * (float(ball4[:, 1].min()) + float(ball4[:, 1].max()))
        )
    else:
        foot_y_ctr = float(np.median(v4[v4[:, 0] < x4_min + 0.28 * target_len, 1]))

    v_world_r = v4 + np.array([
        float(d.xpos[cal_id, 0]) - x4_min,
        foot_target_y - foot_y_ctr,
        heel_bottom_z - sole_z_ref,
    ])
    f_hull_r = f0.copy()

    if is_instron_last:
        # Neutralize the last's baked-in ~7° toe rocker ahead of the MTP hinge so q_mtp=0 is flat neutral
        # and ShoeContact's per-shoe toe_rest_deg owns the full physical shoe toe spring.
        mtp_n = np.cross(mtp_ax_r, [0.0, 0.0, 1.0])
        mtp_n /= np.linalg.norm(mtp_n)
        s_dist = (v_world_r - mtp_w_r) @ mtp_n
        toe_mid = (s_dist >= 0.025) & (s_dist <= 0.068) & (v_world_r[:, 2] < heel_bottom_z + 0.020)
        if toe_mid.sum() >= 10:
            # Estimate rocker slope from the lowest plantar points in the distal toe pad
            s_bins = np.linspace(0.025, 0.065, 6)
            rock_angles = []
            for s0, s1 in zip(s_bins[:-1], s_bins[1:]):
                bm = toe_mid & (s_dist >= s0) & (s_dist < s1)
                if bm.sum() >= 3:
                    dz_b = float(np.percentile(v_world_r[bm, 2], 10)) - heel_bottom_z
                    rock_angles.append(float(np.arctan2(max(dz_b, 0.0), 0.5 * (s0 + s1))))
            alpha_rock = float(np.median(rock_angles)) if rock_angles else 0.0
        else:
            alpha_rock = 0.0
        v_world_r, f_hull_r = _flatten_toe_rocker(v_world_r, f_hull_r, mtp_w_r, mtp_ax_r, heel_bottom_z, alpha_rock)
        print(f"[Instron Last] Un-rocked baked-in toe spring by {np.rad2deg(alpha_rock):.2f}° around MTP hinge")
    else:
        # Standing-on-a-glass-plate weight-bearing plantar fat-pad flattening for barefoot scans
        pad_compress_m = 0.0040
        smooth_m = 0.0008
        dz_floor = (v_world_r[:, 2] - pad_compress_m) - heel_bottom_z
        v_world_r[:, 2] = heel_bottom_z + np.maximum(dz_floor, 0.0) + smooth_m * np.log1p(np.exp(-np.abs(dz_floor) / smooth_m))

    # Extract downward-facing plantar patch below heel center Z (+42.6 mm)
    heel_center_z = float(d.geom_xpos[heel_g, 2])
    tri_r = v_world_r[f_hull_r]
    norms = np.cross(tri_r[:, 1] - tri_r[:, 0], tri_r[:, 2] - tri_r[:, 0])
    nlen = np.linalg.norm(norms, axis=1)
    good = (nlen > 1e-12) & (norms[:, 2] < -0.20 * nlen)
    pv_w_r, pf_r, _ = trimesh.intersections.slice_faces_plane(
        v_world_r, f_hull_r[good], [0.0, 0.0, -1.0], [0.0, 0.0, heel_center_z],
    )
    used, inv = np.unique(pf_r, return_inverse=True)
    pv_w_r = pv_w_r[used]
    pf_r = inv.reshape(-1, 3).astype(np.int32)

    # Exact Y-mirror for left foot
    cal_l_id = model.body("calcn_l").id
    cal_p_l = d.xpos[cal_l_id].copy()
    cal_R_l = d.xmat[cal_l_id].reshape(3, 3).copy()
    v_world_l = v_world_r.copy()
    v_world_l[:, 1] *= -1.0
    pv_w_l = pv_w_r.copy()
    pv_w_l[:, 1] *= -1.0
    f_l = f_hull_r[:, [0, 2, 1]].copy()
    pf_l = pf_r[:, [0, 2, 1]].copy()

    def _to_local(pts_w, p_body, R_body):
        return ((pts_w - p_body) @ R_body).astype(np.float32)

    hx = pv_w_r[:, 0]
    hz_heel = float(np.percentile(pv_w_r[(hx > -0.10) & (hx < -0.05), 2], 10))
    hz_ball = float(np.percentile(pv_w_r[(hx > 0.03) & (hx < 0.075), 2], 10))
    hz_arch = float(np.percentile(pv_w_r[(hx > -0.02) & (hx < 0.02) & (pv_w_r[:, 1] > foot_target_y), 2], 25))
    print(
        f"[Canonical Foot R] verts={len(pv_w_r)}, faces={len(pf_r)} | "
        f"X=[{v_world_r[:,0].min()*1e3:+.1f},{v_world_r[:,0].max()*1e3:+.1f}]mm | "
        f"Y=[{pv_w_r[:,1].min()*1e3:+.1f},{pv_w_r[:,1].max()*1e3:+.1f}]mm"
    )
    print(
        f"  Anatomical sole Z (mm): heel={hz_heel*1e3:+.2f}, ball={hz_ball*1e3:+.2f}, "
        f"med_arch={hz_arch*1e3:+.2f} (+{(hz_arch-hz_heel)*1e3:.1f}mm arch lift)"
    )

    return {
        "right": {
            "hull_w": v_world_r, "hull_f": f_hull_r,
            "patch_w": pv_w_r, "patch_f": pf_r,
            "patch_local": _to_local(pv_w_r, cal_p, cal_R),
            "axis_local": (np.array([0.0, 0.0, 1.0]) @ cal_R).astype(np.float32),
            "cal_p": cal_p, "cal_R": cal_R,
            "mtp_w": mtp_w_r,
            "mtp_axis_w": mtp_ax_r,
            "sole_z": heel_bottom_z,
        },
        "left": {
            "hull_w": v_world_l, "hull_f": f_l,
            "patch_w": pv_w_l, "patch_f": pf_l,
            "patch_local": _to_local(pv_w_l, cal_p_l, cal_R_l),
            "axis_local": (np.array([0.0, 0.0, 1.0]) @ cal_R_l).astype(np.float32),
            "cal_p": cal_p_l, "cal_R": cal_R_l,
            "mtp_w": d.xanchor[model.joint("mtp_angle_l").id].copy(),
            "mtp_axis_w": d.xaxis[model.joint("mtp_angle_l").id].copy(),
            "sole_z": heel_bottom_z,
        },
    }


def warp_raycast_plantar(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    shoe,
    side: str,
    patch_local: np.ndarray,
    patch_faces: np.ndarray,
    axis_local: np.ndarray,
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch: float = 0.0,
    roll: float = 0.0,
    yaw: float = 0.0,
    toe_deg: float = 0.0,
    s_foot: float = 1.0,
) -> dict:
    """Run the exact Warp plantar raycast & moving-toe logic used by ShoeContact at runtime."""
    shoe_s = scale_shoe_footprint(shoe, s_foot)
    anchors = mounted_anchors(shoe_s, side, offset_m, pitch, roll, yaw, model=model)
    rl = shoe_s.column_bed.rest_length_m.astype(np.float32)
    n = len(anchors)

    toe_joint = model.joint(f"mtp_angle_{side}").id
    heel_body = model.body(f"calcn_{side}").id
    heel_basis = d.xmat[heel_body].reshape(3, 3)
    pivot = (d.xanchor[toe_joint] - d.xpos[heel_body]) @ heel_basis
    axis = d.xaxis[toe_joint] @ heel_basis
    up = np.asarray(axis_local, dtype=np.float64)
    normal = np.cross(axis, up)
    verts = patch_local * s_foot if abs(s_foot - 1.0) >= 1e-3 else patch_local
    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, patch_faces, -normal, pivot)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, patch_faces, normal, pivot)

    dev = "cpu"
    heel_v32 = np.ascontiguousarray(heel_v, dtype=np.float32)
    toe_v32 = np.ascontiguousarray(toe_v, dtype=np.float32)
    h_mesh = wp.Mesh(
        points=wp.array(heel_v32, dtype=wp.vec3, device=dev),
        indices=wp.array(heel_f.astype(np.int32).ravel(), device=dev),
    )
    t_mesh = wp.Mesh(
        points=wp.array(toe_v32, dtype=wp.vec3, device=dev),
        indices=wp.array(toe_f.astype(np.int32).ravel(), device=dev),
    )

    h_ctr = 0.5 * (heel_v32.max(0) + heel_v32.min(0))
    h_rad = float(np.linalg.norm(heel_v32 - h_ctr, axis=1).max() + 0.001)
    anc_wp = wp.array(anchors.astype(np.float32), dtype=wp.vec3, device=dev)
    rl_wp = wp.array(rl, dtype=wp.float32, device=dev)
    h_conn = wp.empty(n, dtype=wp.int32, device=dev)
    h_gap = wp.empty(n, dtype=wp.float32, device=dev)
    wp.launch(
        _raycast_plantar, n,
        inputs=[h_mesh.id, wp.vec3(*h_ctr), h_rad, wp.vec3(*up), anc_wp, rl_wp],
        outputs=[h_conn, h_gap], device=dev,
    )

    t_ctr = 0.5 * (toe_v32.max(0) + toe_v32.min(0))
    t_rad = float(np.linalg.norm(toe_v32 - t_ctr, axis=1).max() + 0.001)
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

    q_arr = wp.array(np.array([[np.deg2rad(toe_deg)]], dtype=np.float32), dtype=wp.float32, device=dev)
    env_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=dev)
    c_out = wp.empty(n, dtype=wp.int32, device=dev)
    g_out = wp.empty(n, dtype=wp.float32, device=dev)
    ot_out = wp.empty(n, dtype=wp.bool, device=dev)
    wp.launch(
        _moving_plantar_rays, (1, n),
        inputs=[env_wp, mtp, q_arr, wp.vec3(*up), n, anc_wp, rl_wp, h_conn, h_gap],
        outputs=[c_out, g_out, ot_out], device=dev,
    )

    bot_w = d.xpos[heel_body] + anchors @ heel_basis.T
    top_w = bot_w + rl[:, None] * np.array([[0.0, 0.0, 1.0]])
    return {
        "anchors_local": anchors,
        "bot_w": bot_w,
        "top_w": top_w,
        "conn": c_out.numpy(),
        "gap": g_out.numpy(),
        "on_toe": ot_out.numpy(),
        "bonded": shoe_s.column_bed.top_bonded,
    }


def _measure_raw_outsole_pitch_deg(anc: np.ndarray) -> float:
    """Heel-to-ball outsole slope (+deg = nose up) in the raw CAD frame using lowest 15% tread."""
    xh = (anc[:, 0] >= -0.100) & (anc[:, 0] <= -0.050)
    xb = (anc[:, 0] >= 0.015) & (anc[:, 0] <= 0.055)
    ph = anc[xh][anc[xh, 2] <= np.percentile(anc[xh, 2], 15)].mean(axis=0)
    pb = anc[xb][anc[xb, 2] <= np.percentile(anc[xb, 2], 15)].mean(axis=0)
    return float(np.rad2deg(np.arctan2(pb[2] - ph[2], pb[0] - ph[0])))


def _measure_outline_yaw_deg(anc: np.ndarray) -> float:
    """Longitudinal outline midline yaw (+deg = ball toward +Y) matching build_canonical_foot."""
    x0, x1 = float(anc[:, 0].min()), float(anc[:, 0].max())
    L = x1 - x0
    h = anc[(anc[:, 0] >= x0 + 0.12 * L) & (anc[:, 0] <= x0 + 0.26 * L)]
    b = anc[(anc[:, 0] >= x0 + 0.60 * L) & (anc[:, 0] <= x0 + 0.76 * L)]
    hc = np.array([float(np.median(h[:, 0])), 0.5 * (float(h[:, 1].min()) + float(h[:, 1].max()))])
    bc = np.array([float(np.median(b[:, 0])), 0.5 * (float(b[:, 1].min()) + float(b[:, 1].max()))])
    return float(np.rad2deg(np.arctan2(bc[1] - hc[1], bc[0] - hc[0])))


def _measure_tread_lobe_roll_deg(anc: np.ndarray, bonded: np.ndarray) -> float:
    """Mean CoreHeel+FlatBall coronal roll (+deg = medial UP / lateral DOWN) via lowest 15% medial/lateral tread lobes."""
    s_mm = (anc[:, 0] - float(anc[:, 0].min())) * 1e3
    rolls = []
    for s0, s1 in ((45.0, 85.0), (155.0, 200.0)):
        m = (s_mm >= s0) & (s_mm <= s1)
        yc = float(np.median(anc[m & bonded, 1]))
        lat = m & (anc[:, 1] < yc - 0.010)
        med = m & (anc[:, 1] > yc + 0.010)
        pl = anc[lat][anc[lat, 2] <= np.percentile(anc[lat, 2], 15)]
        pm = anc[med][anc[med, 2] <= np.percentile(anc[med, 2], 15)]
        rolls.append(float(np.rad2deg(np.arctan2(pm[:, 2].mean() - pl[:, 2].mean(), pm[:, 1].mean() - pl[:, 1].mean()))))
    return 0.5 * (rolls[0] + rolls[1])


def _apply_physical_pasternak(raw: dict, slf: float = float(SHEAR_LAYER_FRACTION)) -> None:
    """Restore physical McCullough/ASICS Pasternak shear_layer_fraction and recompute derived coupling."""
    cm = raw["constitutive_model"]
    params = cm["parameters"]
    derived = cm["derived_quantities"]
    eq_frac = float(params["equilibrium_fraction"])
    shear = (
        float(params["equilibrium_shear_modulus_override_pa"])
        if float(params.get("equilibrium_shear_modulus_override_pa", 0.0)) > 0.0
        else float(params["instantaneous_shear_modulus_pa"]) * eq_frac
        + float(params.get("instantaneous_shear_modulus_2_pa", 0.0)) * eq_frac
    )
    rest = np.asarray(raw["column_bed"]["rest_length_m"], dtype=np.float64)
    nbrs = np.asarray(raw["column_bed"]["neighbors"], dtype=np.int32)
    layer_shear = float(slf) * shear
    faces = np.argwhere(nbrs > np.arange(len(rest))[:, None])
    t_i = rest[faces[:, 0]]
    t_j = rest[nbrs[faces[:, 0], faces[:, 1]]]
    face_coupling = layer_shear * 2.0 * t_i * t_j / (t_i + t_j)

    params["shear_layer_fraction"] = float(slf)
    params["pasternak_n_per_m"] = float(layer_shear * rest.mean())
    derived["shear_layer_fraction"] = float(slf)
    derived["pasternak_n_per_m_is_fitted"] = False
    derived["pasternak_n_per_m_min"] = float(face_coupling.min())
    derived["pasternak_n_per_m_max"] = float(face_coupling.max())
    derived["pasternak_rule"] = (
        f"k_ij = {slf:g} * equilibrium_shear_modulus_pa"
        " * 2 * rest_length_m[i] * rest_length_m[j] / (rest_length_m[i] + rest_length_m[j])"
    )


def export_canonical_shoe_artifacts(
    out_dir: Path,
    shoe_name: str,
    art_r: Path,
    art_l: Path,
    pitch_r: float,
    roll_r: float,
    yaw_r: float,
    raw_outsole_pitch_deg: float = 0.0,
    raw_tread_roll_deg: float = 0.0,
) -> tuple[Path, Path]:
    """Bake the rigid canonical CAD alignment and physical Pasternak shear into canonical shoe JSONs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
    baked_anchors = []
    for side, src_path, pitch, roll, yaw in (
        ("r", art_r, pitch_r, roll_r, yaw_r),
        ("l", art_l, pitch_r, -roll_r, -yaw_r),
    ):
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        R_m = mount_rotation(pitch, roll, yaw)
        anc_orig = np.asarray(raw["column_bed"]["anchor_bottom_m"], dtype=np.float64)
        ctr = anc_orig.mean(axis=0)
        anc_rot = (anc_orig - ctr) @ R_m.T + ctr
        anc_rot[:, 2] -= anc_rot[:, 2].min()
        anc_rounded = np.round(anc_rot, 7)
        baked_anchors.append(anc_rounded)
        raw["column_bed"]["anchor_bottom_m"] = anc_rounded.tolist()
        src_slf = float(raw["constitutive_model"]["parameters"].get("shear_layer_fraction", -1.0))
        if abs(src_slf - float(SHEAR_LAYER_FRACTION)) > 1e-6:
            raise ValueError(
                f"{shoe_name} ({side}): upstream artifact shear_layer_fraction={src_slf} != "
                f"SHEAR_LAYER_FRACTION={float(SHEAR_LAYER_FRACTION)}; refit at locked slf instead of overriding"
            )
        _apply_physical_pasternak(raw, float(SHEAR_LAYER_FRACTION))
        src_label = str(src_path.relative_to(ROOT)) if src_path.is_relative_to(ROOT) else str(src_path)
        raw["canonical_alignment"] = {
            "source_artifact": src_label,
            "raw_outsole_pitch_deg": round(raw_outsole_pitch_deg, 4),
            "baked_pitch_deg": round(pitch, 4),
            "outsole_pitch_from_flat_deg": round(raw_outsole_pitch_deg + pitch, 4),
            "raw_tread_roll_deg": round(raw_tread_roll_deg if side == "r" else -raw_tread_roll_deg, 4),
            "baked_roll_deg": round(roll, 4),
            "baked_yaw_deg": round(yaw, 4),
            "shear_layer_fraction": float(SHEAR_LAYER_FRACTION),
        }
        out_p = out_dir / f"{shoe_name}_{'right' if side == 'r' else 'left'}.json"
        out_p.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        out_paths.append(out_p)
    # Verify exact 0.0000 mm L/R Y-mirror symmetry of exported column anchors.
    ar, al = baked_anchors[0], baked_anchors[1].copy()
    al[:, 1] *= -1.0
    ir = np.lexsort((np.round(ar[:, 1], 5), np.round(ar[:, 0], 5)))
    il = np.lexsort((np.round(al[:, 1], 5), np.round(al[:, 0], 5)))
    mirror_err_mm = float(np.max(np.abs(ar[ir] - al[il])) * 1e3)
    if mirror_err_mm > 1e-4:
        raise RuntimeError(f"{shoe_name}: L/R canonical mirror error {mirror_err_mm:.6f} mm exceeds 1e-4 mm")
    return out_paths[0], out_paths[1]


def fit_canonical_shoe(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    out_dir: Path,
    shoe_name: str,
    art_r: Path,
    art_l: Path,
    mass_kg: float,
    foot: dict,
) -> dict:
    """Purely geometric rigid attachment of a shoe onto the ONE canonical foot plantar surface."""
    shoe_r = load_foot_shoe(art_r, "r")
    fr, fl = foot["right"], foot["left"]
    cb = shoe_r.column_bed
    rl = cb.rest_length_m
    bonded = cb.top_bonded
    cal_p, cal_R = fr["cal_p"], fr["cal_R"]
    mtp_w, mtp_ax = fr["mtp_w"], fr["mtp_axis_w"]
    mtp_n = np.cross(mtp_ax, [0.0, 0.0, 1.0])

    dev = "cpu"
    pv, pf = fr["patch_w"], fr["patch_f"]
    y_foot_mid = 0.5 * (float(pv[:, 1].min()) + float(pv[:, 1].max()))
    heel_v_w, heel_f_w, _ = trimesh.intersections.slice_faces_plane(pv, pf, -mtp_n, mtp_w)
    heel_v32 = np.ascontiguousarray(heel_v_w, dtype=np.float32)
    h_mesh_w = wp.Mesh(
        points=wp.array(heel_v32, dtype=wp.vec3, device=dev),
        indices=wp.array(heel_f_w.astype(np.int32).ravel(), device=dev),
    )
    h_ctr = 0.5 * (heel_v32.max(0) + heel_v32.min(0))
    h_rad = float(np.linalg.norm(heel_v32 - h_ctr, axis=1).max() + 0.001)

    n_cols = len(rl)
    rl_wp = wp.array(rl.astype(np.float32), dtype=wp.float32, device=dev)
    c_buf = wp.empty(n_cols, dtype=wp.int32, device=dev)
    g_buf = wp.empty(n_cols, dtype=wp.float32, device=dev)

    anc_orig = np.asarray(shoe_r.column_bed.anchor_bottom_m, dtype=np.float64).copy()
    anc_ctr = anc_orig.mean(axis=0)
    raw_outsole_pitch = _measure_raw_outsole_pitch_deg(anc_orig)
    # Straighten each shoe's raw CAD outline midline along +X (matching build_canonical_foot)
    # so raised medial/lateral forefoot sidewalls align symmetrically around the canonical foot.
    yaw = -_measure_outline_yaw_deg(anc_orig)
    roll = 0.0

    def _eval_heel(pitch: float):
        # Match export_canonical_shoe_artifacts() + zero-warp runtime mounted_anchors() bit-for-bit.
        R_m = mount_rotation(pitch, roll, yaw)
        anc_rot = (anc_orig - anc_ctr) @ R_m.T + anc_ctr
        anc_rot[:, 2] -= anc_rot[:, 2].min()
        shoe_rot = replace(shoe_r, column_bed=replace(shoe_r.column_bed, anchor_bottom_m=anc_rot))
        anc_loc = mounted_anchors(shoe_rot, "r", (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, model=model)
        bot_w = (cal_p + anc_loc @ cal_R.T).astype(np.float32)
        bot_wp = wp.array(bot_w, dtype=wp.vec3, device=dev)
        wp.launch(
            _raycast_plantar, n_cols,
            inputs=[h_mesh_w.id, wp.vec3(*h_ctr), h_rad, wp.vec3(0.0, 0.0, 1.0), bot_wp, rl_wp],
            outputs=[c_buf, g_buf], device=dev,
        )
        return bot_w, c_buf.numpy(), g_buf.numpy()

    def _loss(pitch: float) -> float:
        bot_w, hc, hg = _eval_heel(float(pitch))
        hit = hc == int(TOP_PRESSED)
        if hit.sum() < 120:
            return 1e5
        gap_mm = hg * 1e3
        xv, yv = bot_w[:, 0], bot_w[:, 1]
        # Fit pitch on the central weight-bearing flat tread band (excluding raised sidewall cups
        # and excluding early forefoot rocker upturn ahead of +55 mm).
        is_heel = hit & bonded & (xv >= -0.095) & (xv <= -0.045) & (np.abs(yv - y_foot_mid) <= 0.026)
        is_ball = hit & bonded & (xv >= 0.015) & (xv <= 0.055) & (np.abs(yv - y_foot_mid) <= 0.028)
        if is_heel.sum() < 15 or is_ball.sum() < 15:
            return 1e5
        heel_med = float(np.median(gap_mm[is_heel]))
        ball_med = float(np.median(gap_mm[is_ball]))
        buried_pen = float(np.mean(np.maximum(0.0, -4.5 - gap_mm[hit & bonded]) ** 2)) * 20.0
        return 6.0 * heel_med**2 + 6.0 * ball_med**2 + buried_pen

    res = minimize_scalar(_loss, bounds=(-5.0, 8.0), method="bounded")
    pitch = float(res.x)
    # Level any arbitrary raw CAD scan coronal roll symmetrically via lowest-15% medial/lateral tread lobes.
    anc_py = (anc_orig - anc_ctr) @ mount_rotation(pitch, 0.0, yaw).T + anc_ctr
    raw_tread_roll = _measure_tread_lobe_roll_deg(anc_py, bonded)
    roll = -raw_tread_roll
    res = minimize_scalar(_loss, bounds=(-5.0, 8.0), method="bounded")
    pitch = float(res.x)

    canon_r_path, canon_l_path = export_canonical_shoe_artifacts(
        out_dir,
        shoe_name,
        art_r,
        art_l,
        pitch,
        roll,
        yaw,
        raw_outsole_pitch_deg=raw_outsole_pitch,
        raw_tread_roll_deg=raw_tread_roll,
    )
    shoe_cr = load_foot_shoe(canon_r_path, "r")
    shoe_cl = load_foot_shoe(canon_l_path, "l")

    # Fit passive MTP toe_rest_deg directly using exact Warp _moving_plantar_rays on the canonical shoe.
    # Flat-neutral lasted foot lets toe_rest_deg represent each shoe's true physical toe spring [-28°, 0°].
    best_toe, best_toe_loss = 0.0, 1e12
    for td in np.linspace(-28.0, 0.0, 113):
        dg = warp_raycast_plantar(model, d, shoe_cr, "r", fr["patch_local"], fr["patch_f"], fr["axis_local"], toe_deg=float(td))
        hit = dg["conn"] == int(TOP_PRESSED)
        ot = dg["on_toe"] & hit
        dist_ot = ot & (dg["bot_w"][:, 0] > 0.085)
        if dist_ot.sum() < 40:
            continue
        g_ot = dg["gap"][ot] * 1e3
        g_dist = dg["gap"][dist_ot] * 1e3
        toe_med = float(np.median(g_ot))
        dist_med = float(np.median(g_dist))
        bur = float(np.mean(np.maximum(0.0, -3.5 - g_ot) ** 2)) * 4.0 + float(np.mean(np.maximum(0.0, -5.0 - g_ot) ** 2)) * 25.0
        cov_pen = max(0.0, 120.0 - float(dist_ot.sum())) * 0.15
        lval = 3.0 * (dist_med - 0.5) ** 2 + 2.0 * toe_med ** 2 + bur + cov_pen
        if lval < best_toe_loss:
            best_toe_loss, best_toe = lval, float(td)

    diag_r = warp_raycast_plantar(model, d, shoe_cr, "r", fr["patch_local"], fr["patch_f"], fr["axis_local"], toe_deg=best_toe)
    diag_l = warp_raycast_plantar(model, d, shoe_cl, "l", fl["patch_local"], fl["patch_f"], fl["axis_local"], toe_deg=best_toe)

    hit_r = diag_r["conn"] == int(TOP_PRESSED)
    gap_r = diag_r["gap"] * 1e3
    bot_r = diag_r["bot_w"]
    eff_r = (bot_r[:, 2] + diag_r["gap"]) * 1e3
    ot_r = diag_r["on_toe"]
    mh = hit_r & (~ot_r) & (bot_r[:, 0] >= -0.100) & (bot_r[:, 0] <= -0.045)
    mm = hit_r & (~ot_r) & (bot_r[:, 0] > -0.045) & (bot_r[:, 0] < 0.020)
    mb = hit_r & (~ot_r) & (bot_r[:, 0] >= 0.015) & (bot_r[:, 0] <= 0.055)
    mt = hit_r & ot_r
    hz_out = float(np.percentile(bot_r[mh, 2], 15) * 1e3)
    bz_out = float(np.percentile(bot_r[mb, 2], 15) * 1e3)

    hit_l = diag_l["conn"] == int(TOP_PRESSED)
    lr_hit_diff = abs(int(hit_r.sum()) - int(hit_l.sum()))
    lr_gap_diff = abs(float(np.median(gap_r[hit_r])) - float(np.median(diag_l["gap"][hit_l] * 1e3)))

    mat = shoe_cr.material
    eq_shear_pa = (
        float(mat.equilibrium_shear_modulus_override_pa)
        if float(mat.equilibrium_shear_modulus_override_pa) > 0.0
        else (float(mat.instantaneous_shear_modulus_pa) + float(mat.instantaneous_shear_modulus_2_pa))
        * float(mat.equilibrium_fraction)
    )
    bristle_shear_fraction = round(float(np.clip(OUTSOLE_RUBBER_SHEAR_MODULUS_PA / eq_shear_pa, 0.1, 1.5)), 6)
    outsole_rubber_shear_pa = round(bristle_shear_fraction * eq_shear_pa, 1)

    print(f"\n=== CANONICAL {shoe_name} (ZERO-WARP RUNTIME MOUNT: offset=[0,0,0], rot=[0,0,0]) ===")
    print(
        f"  CAD rot: raw_outsole_pitch={raw_outsole_pitch:+.2f}°, baked_pitch={pitch:+.2f}° "
        f"(total_outsole={raw_outsole_pitch + pitch:+.2f}°), roll={roll:+.2f}°, yaw={yaw:+.2f}° | "
        f"toe_rest={best_toe:+.2f}° | mass={mass_kg:.3f} kg | "
        f"k_rub={OUTSOLE_SHEAR_STIFFNESS_PA_PER_M/1e6:.1f} MPa/m (tb={CONTACT_DEFAULTS['bristle_damping_time_s']*1e3:.2f}ms, fallback bsf={bristle_shear_fraction:.6f})"
    )
    print(f"  Warp hits = {hit_r.sum()}/{n_cols} (bonded={(hit_r & bonded).sum()}/{bonded.sum()}, on_toe={mt.sum()}) | L/R diff: hits={lr_hit_diff}, med_gap={lr_gap_diff:.4f}mm")
    print(f"  Gaps (mm): heel_q15={np.percentile(gap_r[mh],15):+.2f} (med={np.median(gap_r[mh]):+.2f}) | arch_med={np.median(gap_r[mm]):+.2f} | ball_q15={np.percentile(gap_r[mb],15):+.2f} (med={np.median(gap_r[mb]):+.2f}) | toe_q20={np.percentile(gap_r[mt],20):+.2f} (med={np.median(gap_r[mt]):+.2f})")
    print(f"  Min gap = {gap_r[hit_r].min():+.2f}mm | <-5mm={(gap_r[hit_r]<-5).sum()} | <-10mm={(gap_r[hit_r]<-10).sum()} | drop={(bz_out-hz_out):+.2f}mm")
    for rlbl, cond in (
        ("Heel(<-30)", hit_r & (bot_r[:, 0] < -0.030)),
        ("CoreHeel(-85..-45)", hit_r & (bot_r[:, 0] >= -0.085) & (bot_r[:, 0] <= -0.045)),
        ("Mid(-30..40)", hit_r & (bot_r[:, 0] >= -0.030) & (bot_r[:, 0] < 0.040)),
        ("FlatBall(15..55)", hit_r & (bot_r[:, 0] >= 0.015) & (bot_r[:, 0] <= 0.055)),
        ("Ball(40..95)", hit_r & (bot_r[:, 0] >= 0.040) & (bot_r[:, 0] <= 0.095)),
        ("Toe(>95)", hit_r & (bot_r[:, 0] > 0.095)),
    ):
        if cond.any():
            print(
                f"    {rlbl:18s} (n={cond.sum():3d}): bot_z={np.median(bot_r[cond,2])*1e3:+6.2f}mm, "
                f"rl={np.median(rl[cond])*1e3:5.2f}mm, gap={np.median(gap_r[cond]):+5.2f}mm, eff_z={np.median(eff_r[cond]):+6.2f}mm"
            )

    return {
        "shoe_name": shoe_name,
        "right_artifact": str(canon_r_path),
        "left_artifact": str(canon_l_path),
        "right_offset_m": [0.0, 0.0, 0.0],
        "left_offset_m": [0.0, 0.0, 0.0],
        "right_pitch_deg": 0.0,
        "left_pitch_deg": 0.0,
        "right_roll_deg": 0.0,
        "left_roll_deg": 0.0,
        "right_yaw_deg": 0.0,
        "left_yaw_deg": 0.0,
        "right_mass_kg": mass_kg,
        "left_mass_kg": mass_kg,
        "right_toe_rest_deg": round(best_toe, 2),
        "left_toe_rest_deg": round(best_toe, 2),
        **CONTACT_DEFAULTS,
        "bristle_shear_fraction": bristle_shear_fraction,
        "outsole_rubber_shear_modulus_pa": outsole_rubber_shear_pa,
        "physical_drop_mm": round(bz_out - hz_out, 2),
        "baked_cad_fit": {
            "raw_outsole_pitch_deg": round(raw_outsole_pitch, 3),
            "pitch_deg": round(pitch, 3),
            "outsole_pitch_from_flat_deg": round(raw_outsole_pitch + pitch, 3),
            "raw_tread_roll_deg": round(raw_tread_roll, 3),
            "roll_deg": round(roll, 3),
            "yaw_deg": round(yaw, 3),
        },
        "diag_r": diag_r,
        "diag_l": diag_l,
    }


def export_canonical_plantar(out_dir: Path, foot: dict) -> tuple[Path, Path]:
    """Save the ONE canonical plantar surface for right and exact-mirror left feet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for side_name, side_code in (("right", "r"), ("left", "l")):
        fd = foot[side_name]
        p = out_dir / f"canonical_{side_name}_plantar.npz"
        np.savez(
            p,
            side=np.asarray(side_code),
            vertices_m=fd["patch_local"].astype(np.float32),
            triangles=fd["patch_f"].astype(np.int32),
            axis_local=fd["axis_local"].astype(np.float32),
        )
        paths.append(p)
    return paths[0], paths[1]


def check_foot_scale_invariance(foot: dict, fits: list[dict]) -> None:
    print("\n=== FOOT-SCALE INVARIANCE CHECK (s_foot = 0.92, 1.00, 1.15) ===")
    fr = foot["right"]
    for sf in (0.92, 1.00, 1.15):
        m_s = mshuman700.compiled_model(locomotion=True, subject_scale=SubjectScale(foot_scale=(sf, sf)))
        d_s = mujoco.MjData(m_s)
        mujoco.mj_forward(m_s, d_s)
        for fit in fits:
            shoe = load_foot_shoe(fit["right_artifact"], "r")
            diag = warp_raycast_plantar(
                m_s, d_s, shoe, "r", fr["patch_local"], fr["patch_f"], fr["axis_local"],
                toe_deg=fit["right_toe_rest_deg"], s_foot=sf,
            )
            hit = diag["conn"] == int(TOP_PRESSED)
            g = diag["gap"][hit] * 1e3
            ot = diag["on_toe"][hit]
            bx = diag["bot_w"][hit, 0]
            h_q15 = float(np.percentile(g[(~ot) & (bx < -0.045 * sf)], 15))
            b_q15 = float(np.percentile(g[(~ot) & (bx > 0.020 * sf)], 15))
            t_q20 = float(np.percentile(g[ot], 20)) if ot.sum() > 5 else float("nan")
            print(f"  s_foot={sf:.2f} | {fit['shoe_name']:4s}: heel_q15={h_q15:+.2f}mm, ball_q15={b_q15:+.2f}mm, toe_q20={t_q20:+.2f}mm, min={g.min():+.2f}mm, <-5mm={(g<-5).sum()}, <-10mm={(g<-10).sum()}")


def render_inspection(foot: dict, fits: list[dict], fig_out: Path) -> None:
    """High-res 6-panel sagittal + plantar-gap + coronal inspection for FR3 & Dev3."""
    fr = foot["right"]
    pv, hull = fr["patch_w"], fr["hull_w"]
    mtp_w, mtp_ax = fr["mtp_w"], fr["mtp_axis_w"]
    colors = {"FR3": "#2563eb", "Dev3": "#ea580c"}

    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.5), dpi=160)
    for row, fit in enumerate(fits):
        name, col = fit["shoe_name"], colors[fit["shoe_name"]]
        diag = fit["diag_r"]
        bot, top = diag["bot_w"], diag["top_w"]
        hit = diag["conn"] == int(TOP_PRESSED)
        gap_mm = diag["gap"] * 1e3
        bonded = diag["bonded"]
        toe_deg = fit["right_toe_rest_deg"]

        mtp_n = np.cross(mtp_ax, [0.0, 0.0, 1.0])
        R_toe = Rotation.from_rotvec(mtp_ax * np.deg2rad(toe_deg)).as_matrix()
        pv_posed = pv.copy()
        is_toe_v = (pv - mtp_w) @ mtp_n > 0
        pv_posed[is_toe_v] = mtp_w + (pv[is_toe_v] - mtp_w) @ R_toe.T
        hull_posed = hull.copy()
        is_toe_h = (hull - mtp_w) @ mtp_n > 0
        hull_posed[is_toe_h] = mtp_w + (hull[is_toe_h] - mtp_w) @ R_toe.T

        y_mid = 0.5 * (float(pv[:, 1].min()) + float(pv[:, 1].max()))
        ax = axes[row, 0]
        ms_h = np.abs(hull_posed[:, 1] - y_mid) < 0.025
        ax.scatter(hull_posed[ms_h, 0]*1e3, hull_posed[ms_h, 2]*1e3, s=2, c="#cbd5e1", alpha=0.45, label="Foot hull (posed)")
        ms_c = np.abs(bot[:, 1] - y_mid) < 0.015
        for b_pt, t_pt, is_b in zip(bot[ms_c], top[ms_c], bonded[ms_c]):
            ax.plot([b_pt[0]*1e3, t_pt[0]*1e3], [b_pt[2]*1e3, t_pt[2]*1e3],
                    color=col if is_b else "#94a3b8", lw=1.4 if is_b else 0.7, alpha=0.8 if is_b else 0.35)
        ax.scatter(top[ms_c & bonded, 0]*1e3, top[ms_c & bonded, 2]*1e3, s=14, c=col, zorder=4, label="Insole top (bonded)")
        ax.scatter(bot[ms_c, 0]*1e3, bot[ms_c, 2]*1e3, s=12, c="#1e293b", zorder=4, label="Outsole bottom")
        ms_p = np.abs(pv_posed[:, 1] - y_mid) < 0.012
        ax.scatter(pv_posed[ms_p, 0]*1e3, pv_posed[ms_p, 2]*1e3, s=10, c="#10b981", zorder=5, label=f"Canonical plantar (toe={toe_deg:+.1f}°)")
        ax.axvline(mtp_w[0]*1e3, color="#dc2626", ls="--", lw=1.2, label=f"MTP ({mtp_w[0]*1e3:.0f}mm)")
        ax.set_title(f"{name} Sagittal (drop={fit['physical_drop_mm']:+.1f}mm, toe_rest={toe_deg:+.1f}°)", fontweight="bold")
        ax.set_xlabel("Anterior-Posterior X (mm)"); ax.set_ylabel("Vertical Z in neutral foot frame (mm)")
        ax.set_xlim(-145, 170); ax.set_ylim(-45, 95); ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
        if row == 0:
            ax.legend(fontsize=7.5, loc="upper left")

        ax = axes[row, 1]
        ax.scatter(bot[~hit, 0]*1e3, bot[~hit, 1]*1e3, s=10, c="#e2e8f0", alpha=0.7)
        sc = ax.scatter(bot[hit, 0]*1e3, bot[hit, 1]*1e3, c=gap_mm[hit], cmap="RdBu", vmin=-6, vmax=12, s=24, edgecolors="none")
        t_line = np.linspace(-0.06, 0.06, 2)
        ax.plot((mtp_w[0] + t_line*mtp_ax[0])*1e3, (mtp_w[1] + t_line*mtp_ax[1])*1e3, "r--", lw=1.4)
        plt.colorbar(sc, ax=ax, label="Warp gap: z_foot − z_insole (mm)")
        ax.set_title(f"{name} Warp Plantar Gap (hits={hit.sum()}, min={gap_mm[hit].min():+.1f}mm, <-10mm:{int((gap_mm[hit]<-10).sum())})", fontweight="bold")
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)  [+Y=Medial, -Y=Lateral]")
        ax.set_aspect("equal"); ax.grid(True, alpha=0.25)

        ax = axes[row, 2]
        for x_sl, z_off, lbl_p in ((-0.075, 0.0, "Heel (-75mm)"), (0.0, 50.0, "Arch (0mm, +50)"), (0.050, 100.0, "Ball (+50mm, +100)")):
            mc = np.abs(bot[:, 0] - x_sl) < 0.006
            mp = np.abs(pv_posed[:, 0] - x_sl) < 0.006
            ax.scatter(bot[mc, 1]*1e3, top[mc, 2]*1e3 + z_off, s=22, c=col, alpha=0.9, label="Insole top" if z_off == 0 else None)
            ax.scatter(bot[mc, 1]*1e3, bot[mc, 2]*1e3 + z_off, s=14, c="#64748b", alpha=0.6, label="Outsole" if z_off == 0 else None)
            ax.scatter(pv_posed[mp, 1]*1e3, pv_posed[mp, 2]*1e3 + z_off, s=14, c="#10b981", marker="^", zorder=5, label="Foot sole" if z_off == 0 else None)
            ax.text(-138, z_off + 28, lbl_p, fontsize=8, fontweight="bold", color="#334155")
        ax.set_title(f"{name} Coronal Cross-Sections (+Y=Medial)", fontweight="bold")
        ax.set_xlabel("Medial (+Y) / Lateral (−Y) (mm)"); ax.set_ylabel("Z (mm, stacked +50 / +100)")
        ax.set_xlim(-142, -24); ax.grid(True, alpha=0.25)
        if row == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out)
    plt.close(fig)
    print(f"\nSaved inspection figure -> {fig_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foot-scan", type=Path, default=DEFAULT_FOOT_SCAN)
    parser.add_argument("--real-foot-scan", type=Path, default=DEFAULT_REAL_FOOT_SCAN)
    parser.add_argument(
        "--heel-arch-blend", type=float, default=DEFAULT_HEEL_ARCH_BLEND,
        help="Blend weight of real anatomical heel+arch onto the lasted forefoot (0=pure last, 0.30=loaded running arch).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_OUT_DIR / "canonical_shoe_attachment.png")
    args = parser.parse_args()

    wp.init()
    model = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)

    foot = build_canonical_foot(model, d, args.foot_scan)
    if args.heel_arch_blend > 0.0 and args.real_foot_scan.is_file():
        foot = blend_real_heel_arch(model, d, foot, args.real_foot_scan, alpha=float(args.heel_arch_blend))
    rp_path, lp_path = export_canonical_plantar(args.out_dir, foot)

    fits = [
        fit_canonical_shoe(model, d, args.out_dir, name, spec["right_src"], spec["left_src"], spec["mass_kg"], foot)
        for name, spec in SHOE_SPECS.items()
    ]
    check_foot_scale_invariance(foot, fits)
    render_inspection(foot, fits, args.fig_out)

    manifest = {
        "right_plantar_mesh": str(rp_path.relative_to(ROOT)),
        "left_plantar_mesh": str(lp_path.relative_to(ROOT)),
        "canonical_foot": {
            "last_scan": str(args.foot_scan),
            "real_foot_scan": str(args.real_foot_scan) if args.heel_arch_blend > 0.0 else "",
            "heel_arch_blend": float(args.heel_arch_blend),
            "mtp_axis_obliquity_deg": float(MTP_AXIS_OBLIQUITY_DEG),
        },
        "shoes": {
            f["shoe_name"]: {
                "right_artifact": str(Path(f["right_artifact"]).relative_to(ROOT)),
                "left_artifact": str(Path(f["left_artifact"]).relative_to(ROOT)),
                "right_plantar_mesh": str(rp_path.relative_to(ROOT)),
                "left_plantar_mesh": str(lp_path.relative_to(ROOT)),
                "right_offset_m": f["right_offset_m"],
                "left_offset_m": f["left_offset_m"],
                "right_pitch_deg": f["right_pitch_deg"],
                "left_pitch_deg": f["left_pitch_deg"],
                "right_roll_deg": f["right_roll_deg"],
                "left_roll_deg": f["left_roll_deg"],
                "right_yaw_deg": f["right_yaw_deg"],
                "left_yaw_deg": f["left_yaw_deg"],
                "right_mass_kg": f["right_mass_kg"],
                "left_mass_kg": f["left_mass_kg"],
                "right_toe_rest_deg": f["right_toe_rest_deg"],
                "left_toe_rest_deg": f["left_toe_rest_deg"],
                "human_mtp_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["human_mtp_stiffness_nm_rad"],
                "right_shoe_bending_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["shoe_bending_stiffness_nm_rad"],
                "left_shoe_bending_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["shoe_bending_stiffness_nm_rad"],
                "right_mtp_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["mtp_stiffness_nm_rad"],
                "left_mtp_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["mtp_stiffness_nm_rad"],
                "measured_bending_stiffness_nm_rad": SHOE_SPECS[f["shoe_name"]]["measured_bending_stiffness_nm_rad"],
                "friction": f["friction"],
                "normal_damping": f["normal_damping"],
                "outsole_shear_stiffness_pa_per_m": f["outsole_shear_stiffness_pa_per_m"],
                "bristle_shear_fraction": f["bristle_shear_fraction"],
                "outsole_rubber_shear_modulus_pa": f["outsole_rubber_shear_modulus_pa"],
                "bristle_damping_time_s": f["bristle_damping_time_s"],
                "physical_drop_mm": f["physical_drop_mm"],
                "shear_layer_fraction": float(SHEAR_LAYER_FRACTION),
                "baked_cad_fit": f["baked_cad_fit"],
            }
            for f in fits
        },
    }
    manifest_path = args.out_dir / "canonical_mounts.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved canonical manifest -> {manifest_path}")


if __name__ == "__main__":
    main()

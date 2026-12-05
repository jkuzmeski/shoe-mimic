"""Build ONE canonical anatomical plantar surface + zero-warp canonical shoe artifacts (FR3 & Dev3).

First-principles foot-to-shoe attachment:
1. ONE canonical anatomical foot (from upright 3D foot scan 0002-B.obj, pressed 4 mm onto a flat
   weight-bearing glass floor with 0.8 mm smooth softplus rounding) registered to MS-Human-700's
   neutral right foot skeleton, plus an EXACT Y-mirror left foot. Identical across ALL shoes and subjects.
2. ONE canonical rigid alignment per shoe model (FR3, Dev3) fitted purely geometrically to that ONE
   canonical plantar surface using the exact Warp raycast & MTP kinematics used by ShoeContact.
3. The rigid CAD-frame rotation is baked cleanly into data/canonical_shoes/{FR3,Dev3}_{right,left}.json
   so runtime mount is zero-warp (offset=[0,0,0], pitch=roll=yaw=0), exact 0.0000 mm L/R mirror, and
   invariant across human foot_scale in [0.92, 1.15].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_FREE, TOP_PRESSED, _raycast_plantar
from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import SubjectScale
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    _moving_plantar_rays,
    _ToeSurface,
    load_foot_shoe,
    mount_rotation,
    mounted_anchors,
    scale_shoe_footprint,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOOT_SCAN = Path(r"D:\Biomotions\newton\FeetFinder\0002-B.obj")
DEFAULT_OUT_DIR = ROOT / "data" / "canonical_shoes"

SHOE_SPECS = {
    "FR3": {
        "right_src": ROOT / "logs/f01-contact-scratch/2026-11-24_09-20-49/FR3/shoe/digital_shoe_right.json",
        "left_src": ROOT / "logs/f01-contact-scratch/2026-11-24_09-20-49/FR3/shoe/digital_shoe.json",
        "mass_kg": 0.173,
    },
    "Dev3": {
        "right_src": ROOT / "logs/f01-contact-scratch/2026-11-24_09-20-49/Dev3/shoe/digital_shoe_right.json",
        "left_src": ROOT / "logs/f01-contact-scratch/2026-11-24_09-20-49/Dev3/shoe/digital_shoe.json",
        "mass_kg": 0.204,
    },
}

CONTACT_DEFAULTS = {
    "friction": 0.8,
    "normal_damping": 0.0,
    "bristle_shear_fraction": 0.15,
    "bristle_damping_time_s": 0.002,
}


def build_canonical_foot(model: mujoco.MjModel, d: mujoco.MjData, foot_scan: Path) -> dict:
    """Build ONE upright weight-bearing anatomical right foot (+ exact Y-mirror left foot) on MS-Human-700."""
    src = trimesh.load(foot_scan, force="mesh", process=True)
    v_raw = np.asarray(src.vertices, dtype=np.float64)
    f_raw = np.asarray(src.faces, dtype=np.int32)

    # 0002-B.obj is Blender Y-up: +X = heel->toe, +Y = UP (ankle cuff), +Z = big-toe side.
    # Map to MS-Human-700 RIGHT foot world convention (+X forward, +Y medial/left, +Z up).
    v0 = np.column_stack([v_raw[:, 0], v_raw[:, 2], v_raw[:, 1]])
    f0 = f_raw[:, [0, 2, 1]].copy()
    tri0 = v0[f0]
    n0 = np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])
    c0 = tri0.mean(axis=1)
    if np.mean(n0[c0[:, 2] < np.percentile(c0[:, 2], 15), 2]) > 0:
        f0 = f0[:, [0, 2, 1]].copy()

    # 1. Align longitudinal axis (+X) using lowest 25 mm of sole
    sole0 = v0[v0[:, 2] < v0[:, 2].min() + 0.025]
    _, eig = np.linalg.eigh(np.cov(sole0[:, :2].T))
    pa = eig[:, 1]
    if pa[0] < 0:
        pa = -pa
    v1 = (v0 - v0.mean(axis=0)) @ Rotation.from_euler("z", -np.arctan2(pa[1], pa[0])).as_matrix().T
    if v1[v1[:, 0] > np.percentile(v1[:, 0], 98), 1].mean() <= 0:
        raise RuntimeError("Expected big toe on +Y (medial right foot)")

    # 2. Level the standing weight-bearing tripod (heel pad + medial ball + lateral ball) to exact Z=0
    x_min, x_max = v1[:, 0].min(), v1[:, 0].max()
    L0 = x_max - x_min
    heel_pts = v1[(v1[:, 0] >= x_min + 0.10 * L0) & (v1[:, 0] <= x_min + 0.26 * L0)]
    ball_pts = v1[(v1[:, 0] >= x_min + 0.62 * L0) & (v1[:, 0] <= x_min + 0.76 * L0)]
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

    # Fine-tune yaw so heel-pad contact center to ball contact center runs strictly along +X
    x_min2, x_max2 = v2[:, 0].min(), v2[:, 0].max()
    L2 = x_max2 - x_min2
    h2 = v2[(v2[:, 0] >= x_min2 + 0.10 * L2) & (v2[:, 0] <= x_min2 + 0.26 * L2)]
    b2 = v2[(v2[:, 0] >= x_min2 + 0.62 * L2) & (v2[:, 0] <= x_min2 + 0.76 * L2)]
    hc = h2[h2[:, 2] <= np.percentile(h2[:, 2], 15)].mean(axis=0)
    bc = b2[b2[:, 2] <= np.percentile(b2[:, 2], 15)].mean(axis=0)
    v3 = v2 @ Rotation.from_euler("z", -np.arctan2(bc[1] - hc[1], bc[0] - hc[0])).as_matrix().T

    # 3. Scale & place cleanly onto MS-Human-700 right foot skeleton
    heel_g = model.geom("calcn_skin_1_r").id
    mtp_j = model.joint("mtp_angle_r").id
    cal_id = model.body("calcn_r").id
    cal_p = d.xpos[cal_id].copy()
    cal_R = d.xmat[cal_id].reshape(3, 3).copy()

    raw_len = float(v3[:, 0].max() - v3[:, 0].min())
    ball_band = v3[(v3[:, 0] > v3[:, 0].min() + 0.60 * raw_len) & (v3[:, 0] < v3[:, 0].min() + 0.80 * raw_len)]
    raw_wid = float(ball_band[:, 1].max() - ball_band[:, 1].min())

    target_len = 0.260   # 260 mm anatomical foot: X in [-115.0, +145.0] mm, MTP at +63.8 mm (68.8%)
    target_wid = 0.096   # 96 mm anatomical forefoot width
    sx = target_len / raw_len
    sy = target_wid / raw_wid
    sz = 0.5 * (sx + sy)
    v4 = v3 * np.array([sx, sy, sz])

    heel_depth = float(model.geom_size[heel_g, 0] + model.geom_size[heel_g, 1] * abs(d.geom_xmat[heel_g, 8]))
    heel_bottom_z = float(d.geom_xpos[heel_g, 2] - heel_depth)
    x4_min = float(v4[:, 0].min())
    hb4 = v4[
        (v4[:, 0] < x4_min + 0.28 * target_len)
        | ((v4[:, 0] > x4_min + 0.60 * target_len) & (v4[:, 0] < x4_min + 0.78 * target_len))
    ]
    sole_z_ref = float(np.percentile(hb4[:, 2], 3))
    heel_y_ctr = float(np.median(v4[v4[:, 0] < x4_min + 0.28 * target_len, 1]))
    foot_target_y = float(d.geom_xpos[heel_g, 1])  # -77.4 mm (same Y anchor as mounted_anchors)

    v_world_r = v4 + np.array([
        float(d.xpos[cal_id, 0]) - x4_min,
        foot_target_y - heel_y_ctr,
        heel_bottom_z - sole_z_ref,
    ])

    # Standing-on-a-glass-plate weight-bearing plantar fat-pad flattening (4.0 mm compression, 0.8 mm smooth softplus)
    pad_compress_m = 0.0040
    smooth_m = 0.0008
    dz_floor = (v_world_r[:, 2] - pad_compress_m) - heel_bottom_z
    v_world_r[:, 2] = heel_bottom_z + np.maximum(dz_floor, 0.0) + smooth_m * np.log1p(np.exp(-np.abs(dz_floor) / smooth_m))

    # Extract downward-facing plantar patch below heel center Z (+42.6 mm)
    heel_center_z = float(d.geom_xpos[heel_g, 2])
    tri_r = v_world_r[f0]
    norms = np.cross(tri_r[:, 1] - tri_r[:, 0], tri_r[:, 2] - tri_r[:, 0])
    nlen = np.linalg.norm(norms, axis=1)
    good = (nlen > 1e-12) & (norms[:, 2] < -0.20 * nlen)
    pv_w_r, pf_r, _ = trimesh.intersections.slice_faces_plane(
        v_world_r, f0[good], [0.0, 0.0, -1.0], [0.0, 0.0, heel_center_z],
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
    f_l = f0[:, [0, 2, 1]].copy()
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
            "hull_w": v_world_r, "hull_f": f0,
            "patch_w": pv_w_r, "patch_f": pf_r,
            "patch_local": _to_local(pv_w_r, cal_p, cal_R),
            "axis_local": (np.array([0.0, 0.0, 1.0]) @ cal_R).astype(np.float32),
            "cal_p": cal_p, "cal_R": cal_R,
            "mtp_w": d.xanchor[mtp_j].copy(),
            "mtp_axis_w": d.xaxis[mtp_j].copy(),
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


def export_canonical_shoe_artifacts(
    out_dir: Path,
    shoe_name: str,
    art_r: Path,
    art_l: Path,
    pitch_r: float,
    roll_r: float,
    yaw_r: float,
) -> tuple[Path, Path]:
    """Bake the rigid canonical CAD alignment into canonical shoe JSONs so runtime mount = (0,0,0,0,0,0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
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
        raw["column_bed"]["anchor_bottom_m"] = np.round(anc_rot, 7).tolist()
        raw["canonical_alignment"] = {
            "source_artifact": str(src_path.relative_to(ROOT)),
            "baked_pitch_deg": round(pitch, 4),
            "baked_roll_deg": round(roll, 4),
            "baked_yaw_deg": round(yaw, 4),
        }
        out_p = out_dir / f"{shoe_name}_{'right' if side == 'r' else 'left'}.json"
        out_p.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        out_paths.append(out_p)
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

    f_heel_y = float(np.median(pv[(pv[:, 0] > -0.105) & (pv[:, 0] < -0.055), 1]))
    f_ball_y = float(np.median(pv[(pv[:, 0] > 0.030) & (pv[:, 0] < 0.080), 1]))
    f_rear_x, f_tip_x = float(pv[:, 0].min()), float(pv[:, 0].max())

    def _eval_heel(dx, dy, dz, pitch, roll, yaw):
        anc_loc = mounted_anchors(shoe_r, "r", (dx, dy, dz), pitch, roll, yaw, model=model)
        bot_w = (cal_p + anc_loc @ cal_R.T).astype(np.float32)
        bot_wp = wp.array(bot_w, dtype=wp.vec3, device=dev)
        wp.launch(
            _raycast_plantar, n_cols,
            inputs=[h_mesh_w.id, wp.vec3(*h_ctr), h_rad, wp.vec3(0.0, 0.0, 1.0), bot_wp, rl_wp],
            outputs=[c_buf, g_buf], device=dev,
        )
        return bot_w, c_buf.numpy(), g_buf.numpy()

    bot0, _, _ = _eval_heel(0, 0, 0, 0, 0, 0)
    x_b0 = bot0[bonded, 0]
    zt0 = bot0[bonded, 2] + rl[bonded]
    L_b = x_b0.max() - x_b0.min()
    mh0 = (x_b0 >= x_b0.min() + 0.12 * L_b) & (x_b0 <= x_b0.min() + 0.28 * L_b)
    mb0 = (x_b0 >= x_b0.min() + 0.62 * L_b) & (x_b0 <= x_b0.min() + 0.78 * L_b)
    pitch0 = -float(np.rad2deg(np.arctan2(np.median(zt0[mb0]) - np.median(zt0[mh0]), 0.50 * L_b)))
    dx0 = 0.5 * (f_rear_x + f_tip_x) - 0.5 * (float(bot0[:, 0].min()) + float(bot0[:, 0].max()))
    s_hy0 = float(np.median(bot0[bot0[:, 0] < bot0[:, 0].min() + 0.30 * np.ptp(bot0[:, 0]), 1]))
    s_by0 = float(np.median(bot0[(bot0[:, 0] > bot0[:, 0].min() + 0.60 * np.ptp(bot0[:, 0])) & (bot0[:, 0] < bot0[:, 0].min() + 0.80 * np.ptp(bot0[:, 0])), 1]))
    dy0 = 0.5 * ((f_heel_y - s_hy0) + (f_ball_y - s_by0))

    def _loss(x):
        dx, dy, dz, pitch, roll, yaw = (float(v) for v in x)
        if abs(dx) > 0.035 or abs(dy) > 0.025 or abs(dz) > 0.025 or abs(pitch) > 8.0 or abs(roll) > 4.0 or abs(yaw) > 6.0:
            return 1e6
        bot_w, hc, hg = _eval_heel(dx, dy, dz, pitch, roll, yaw)
        hit = hc == int(TOP_PRESSED)
        if hit.sum() < 120:
            return 1e5
        gap_mm = hg * 1e3
        xv, yv = bot_w[:, 0], bot_w[:, 1]
        is_heel = hit & (xv >= -0.100) & (xv <= -0.045)
        is_ball = hit & (xv >= 0.020) & (xv <= 0.072)
        if is_heel.sum() < 20 or is_ball.sum() < 20:
            return 1e5
        heel_q15 = float(np.percentile(gap_mm[is_heel], 15))
        ball_q15 = float(np.percentile(gap_mm[is_ball], 15))
        y_mid = float(np.median(yv[is_ball]))
        med_b, lat_b = is_ball & (yv > y_mid), is_ball & (yv <= y_mid)
        ml_diff = (float(np.percentile(gap_mm[med_b], 20)) - float(np.percentile(gap_mm[lat_b], 20))) if (med_b.sum() > 8 and lat_b.sum() > 8) else 0.0
        buried_pen = float(np.mean(np.maximum(0.0, -1.5 - gap_mm[hit]) ** 2)) * 25.0
        rear_margin = (f_rear_x - float(bot_w[:, 0].min())) * 1e3
        front_margin = (float(bot_w[:, 0].max()) - f_tip_x) * 1e3
        x_bal_pen = 0.08 * (rear_margin - front_margin) ** 2
        s_hy = float(np.median(bot_w[(xv >= -0.105) & (xv <= -0.055), 1]))
        s_by = float(np.median(bot_w[(xv >= 0.030) & (xv <= 0.080), 1]))
        y_pen = 0.5 * (((s_hy - f_heel_y) * 1e3) ** 2 + ((s_by - f_ball_y) * 1e3) ** 2)
        return 6.0 * heel_q15**2 + 6.0 * ball_q15**2 + 2.0 * ml_diff**2 + buried_pen + x_bal_pen + y_pen + 0.25 * roll**2 + 0.05 * yaw**2

    _, hc0, hg0 = _eval_heel(dx0, dy0, 0.0, pitch0, 0.0, 0.0)
    hit0 = hc0 == int(TOP_PRESSED)
    dz0 = float(np.percentile(hg0[hit0], 15)) if hit0.sum() > 50 else 0.0
    res = minimize(_loss, np.array([dx0, dy0, dz0, pitch0, 0.0, 0.0]), method="Nelder-Mead", options={"maxiter": 1000, "xatol": 1e-4, "fatol": 1e-4})
    dx, dy, dz, pitch, roll, yaw = (float(v) for v in res.x)

    canon_r_path, canon_l_path = export_canonical_shoe_artifacts(out_dir, shoe_name, art_r, art_l, pitch, roll, yaw)
    shoe_cr = load_foot_shoe(canon_r_path, "r")
    shoe_cl = load_foot_shoe(canon_l_path, "l")

    # Fit passive MTP toe_rest_deg directly using exact Warp _moving_plantar_rays on the canonical shoe
    # Constrain to realistic running-shoe toe-spring range [-14°, 0°] so distal toes stay in contact.
    best_toe, best_toe_loss = 0.0, 1e12
    for td in np.linspace(-14.0, 0.0, 57):
        dg = warp_raycast_plantar(model, d, shoe_cr, "r", fr["patch_local"], fr["patch_f"], fr["axis_local"], toe_deg=float(td))
        hit = dg["conn"] == int(TOP_PRESSED)
        ot = dg["on_toe"] & hit
        dist_ot = ot & (dg["bot_w"][:, 0] > 0.085)
        if dist_ot.sum() < 40:
            continue
        g_all = dg["gap"][hit] * 1e3
        g_dist = dg["gap"][dist_ot] * 1e3
        dist_med = float(np.median(g_dist))
        bur = float(np.sum(np.maximum(0.0, -3.5 - g_all) ** 2)) * 2.0 + float(np.sum(np.maximum(0.0, -5.0 - g_all) ** 2)) * 25.0
        cov_pen = max(0.0, 100.0 - float(dist_ot.sum())) * 0.15
        lval = 3.0 * (dist_med - 1.0) ** 2 + bur + cov_pen
        if lval < best_toe_loss:
            best_toe_loss, best_toe = lval, float(td)

    diag_r = warp_raycast_plantar(model, d, shoe_cr, "r", fr["patch_local"], fr["patch_f"], fr["axis_local"], toe_deg=best_toe)
    diag_l = warp_raycast_plantar(model, d, shoe_cl, "l", fl["patch_local"], fl["patch_f"], fl["axis_local"], toe_deg=best_toe)

    hit_r = diag_r["conn"] == int(TOP_PRESSED)
    gap_r = diag_r["gap"] * 1e3
    bot_r = diag_r["bot_w"]
    ot_r = diag_r["on_toe"]
    mh = hit_r & (~ot_r) & (bot_r[:, 0] >= -0.100) & (bot_r[:, 0] <= -0.045)
    mm = hit_r & (~ot_r) & (bot_r[:, 0] > -0.045) & (bot_r[:, 0] < 0.020)
    mb = hit_r & (~ot_r) & (bot_r[:, 0] >= 0.020)
    mt = hit_r & ot_r
    hz_out = float(np.percentile(bot_r[mh, 2], 15) * 1e3)
    bz_out = float(np.percentile(bot_r[mb, 2], 15) * 1e3)

    hit_l = diag_l["conn"] == int(TOP_PRESSED)
    lr_hit_diff = abs(int(hit_r.sum()) - int(hit_l.sum()))
    lr_gap_diff = abs(float(np.median(gap_r[hit_r])) - float(np.median(diag_l["gap"][hit_l] * 1e3)))

    print(f"\n=== CANONICAL {shoe_name} (ZERO-WARP RUNTIME MOUNT: offset=[0,0,0], rot=[0,0,0]) ===")
    print(f"  Baked CAD rot: pitch={pitch:+.2f}°, roll={roll:+.2f}°, yaw={yaw:+.2f}° | toe_rest={best_toe:+.2f}° | mass={mass_kg:.3f} kg")
    print(f"  Warp hits = {hit_r.sum()}/{n_cols} (bonded={(hit_r & bonded).sum()}/{bonded.sum()}, on_toe={mt.sum()}) | L/R diff: hits={lr_hit_diff}, med_gap={lr_gap_diff:.4f}mm")
    print(f"  Gaps (mm): heel_q15={np.percentile(gap_r[mh],15):+.2f} (med={np.median(gap_r[mh]):+.2f}) | arch_med={np.median(gap_r[mm]):+.2f} | ball_q15={np.percentile(gap_r[mb],15):+.2f} (med={np.median(gap_r[mb]):+.2f}) | toe_q20={np.percentile(gap_r[mt],20):+.2f} (med={np.median(gap_r[mt]):+.2f})")
    print(f"  Min gap = {gap_r[hit_r].min():+.2f}mm | <-5mm={(gap_r[hit_r]<-5).sum()} | <-10mm={(gap_r[hit_r]<-10).sum()} | drop={(bz_out-hz_out):+.2f}mm")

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
        "physical_drop_mm": round(bz_out - hz_out, 2),
        "baked_cad_fit": {"pitch_deg": round(pitch, 3), "roll_deg": round(roll, 3), "yaw_deg": round(yaw, 3)},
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

        y_mid = float(np.median(pv[:, 1]))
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
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_OUT_DIR / "canonical_shoe_attachment.png")
    args = parser.parse_args()

    wp.init()
    model = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)

    foot = build_canonical_foot(model, d, args.foot_scan)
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
                "friction": f["friction"],
                "normal_damping": f["normal_damping"],
                "bristle_shear_fraction": f["bristle_shear_fraction"],
                "bristle_damping_time_s": f["bristle_damping_time_s"],
                "physical_drop_mm": f["physical_drop_mm"],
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

"""Render a standalone slow-motion 3D Digital Shoe column-deformation GIF with passive MTP toe joint."""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import trimesh
import warp as wp
from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_BONDED, TOP_FREE, TOP_PRESSED, ColumnBed
from digital_shoe.runtime import FoundationConfig
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
    _moving_plantar_rays,
    _ToeSurface,
    load_foot_shoe,
    mounted_anchors,
)
from muscle_supermimic.tasks.tracking.scripts.render import (
    add_grf_arrow,
    add_shoe_columns,
    build_scene,
    compression_rgb,
    studio_option,
    update_shoe_mesh,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CANONICAL_MOUNTS = DATA / "canonical_shoes" / "canonical_mounts.json"

DT, MOTION_FPS, GIF_FPS = 0.0005, 50, 20
STRIDE = round(1 / (DT * MOTION_FPS))

WIDTH, HEIGHT = 960, 540
MACRO_W, MACRO_H = 596, 362
MAP_W, MAP_H = 316, 362
MAX_MM = 22.0

BG = "#f4f6f9"
CARD = "#ffffff"
BORDER = "#dce3ec"
INK = "#102132"
MUTED = "#52667a"
SOFT = "#8395a7"
TEAL = "#0d8a96"
CORAL = "#e0523c"
MTP_RGBA = np.array([0.88, 0.30, 0.22, 0.92], dtype=np.float32)
FONTS = Path("C:/Windows/Fonts")


@cache
def font(size: int, bold: bool = False):
    return ImageFont.truetype(str(FONTS / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)


def _load_canonical_mount(shoe_name: str) -> dict:
    manifest = json.loads(CANONICAL_MOUNTS.read_text(encoding="utf-8-sig"))
    mount = dict(manifest["shoes"][shoe_name])
    for key in ("right_artifact", "left_artifact", "right_plantar_mesh", "left_plantar_mesh"):
        if key in mount and mount[key]:
            p = Path(mount[key])
            if not p.is_absolute():
                mount[key] = str((ROOT / p).resolve())
    return mount


def _load_motion_passive_mtp(clip_path: Path, entity: mujoco.MjModel, side: str, toe_rest_rad: float):
    """Interpolate a calibrated clip onto the 2000 Hz physics clock for a passive-MTP model."""
    info = ModelInfo(entity)
    with np.load(clip_path, allow_pickle=False) as clip:
        names = list(clip["joint_names"])
        name_to_idx = {n: i for i, n in enumerate(names)}
        jpos_src = clip["joint_pos"]
        joints = np.zeros((len(jpos_src), len(info.indep_names)), dtype=np.float64)
        for j_i, jn in enumerate(info.indep_names):
            if jn in name_to_idx:
                joints[:, j_i] = jpos_src[:, name_to_idx[jn]]
            elif jn.startswith("mtp_angle_"):
                joints[:, j_i] = toe_rest_rad
        xyz = clip["root_pos"]
        t = np.arange(len(xyz), dtype=float) / float(clip["fps"])
        clock = np.arange(round(t[-1] / DT) + 1, dtype=float) * DT
        clock[-1] = t[-1]

        def interp(values):
            return np.stack([np.interp(clock, t, col) for col in values.T], axis=-1)

        hips = Slerp(t, Rotation.from_quat(clip["root_quat"], scalar_first=True))(clock).as_matrix()
        qroot = Rotation.from_matrix(hips @ root_offset(entity).T).as_quat(scalar_first=True)

    qpos = np.column_stack((interp(xyz), qroot, info.full_joint_pos(interp(joints))[0]))
    data = mujoco.MjData(entity)
    foot_id = entity.body(f"calcn_{side}").id
    poses = np.empty((len(qpos), 7), dtype=np.float64)
    com = np.empty((len(qpos), 3), dtype=np.float64)
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(entity, data)
        poses[i, :3] = data.xpos[foot_id]
        poses[i, 3:] = data.xquat[foot_id][[1, 2, 3, 0]]
        com[i] = data.xipos[foot_id]
    a = Rotation.from_quat(poses[2:, 3:])
    b = Rotation.from_quat(poses[:-2, 3:])
    omega = (a * b.inv()).as_rotvec() / (2 * DT)
    omega = np.pad(omega, ((1, 1), (0, 0)), mode="edge")
    vel = np.concatenate((np.gradient(com, DT, axis=0), omega), axis=-1)
    return clock, qpos, poses.astype(np.float32), vel.astype(np.float32)


def _find_best_stance(force_1d: np.ndarray, pad_ticks: int = 200) -> tuple[int, int]:
    """Find the cleanest complete stance window (non-edge, highest peak load) with pre/post swing padding."""
    loaded = force_1d > 40.0
    starts = np.where(np.diff(loaded.astype(int)) == 1)[0] + 1
    ends = np.where(np.diff(loaded.astype(int)) == -1)[0] + 1
    best = None
    for s in starts:
        e_cand = ends[ends > s]
        if not len(e_cand):
            continue
        e = int(e_cand[0])
        if e - s < 120 or s < pad_ticks or e + pad_ticks >= len(force_1d):
            continue
        peak = float(force_1d[s:e].max())
        if best is None or peak > best[0]:
            best = (peak, int(s - pad_ticks), int(e + pad_ticks))
    if best is None:
        p = int(np.argmax(force_1d))
        return max(0, p - 400), min(len(force_1d) - 1, p + 400)
    return best[1], best[2]


def _replay_plantar_mtp(entity: mujoco.MjModel, mount: dict, side: str, poses: np.ndarray, vel: np.ndarray):
    """Run exact Warp ColumnBed + split canonical plantar mesh + passive MTP spring-damper dynamics at 2000 Hz."""
    word = "right" if side == "r" else "left"
    shoe = load_foot_shoe(Path(mount[f"{word}_artifact"]), side)
    angles = tuple(mount.get(f"{word}_{ax}_deg", 0.0) for ax in ("pitch", "roll", "yaw"))
    offset = tuple(mount.get(f"{word}_offset_m", (0.0, 0.0, 0.0)))
    anchors = mounted_anchors(shoe, side, offset, *angles, model=entity)
    geom = shoe.column_bed
    ncol = len(anchors)
    device = "cuda:0"

    neutral = mujoco.MjData(entity)
    mujoco.mj_forward(entity, neutral)
    heel_id = entity.body(f"calcn_{side}").id
    toe_joint = entity.joint(f"mtp_angle_{side}").id
    heel_basis = neutral.xmat[heel_id].reshape(3, 3)
    pivot = (neutral.xanchor[toe_joint] - neutral.xpos[heel_id]) @ heel_basis
    axis = neutral.xaxis[toe_joint] @ heel_basis

    with np.load(mount[f"{word}_plantar_mesh"], allow_pickle=False) as pm:
        p_verts = pm["vertices_m"].astype(np.float64)
        p_faces = pm["triangles"].astype(np.int32)
        up = np.asarray(pm["axis_local"], dtype=np.float64)

    normal = np.cross(axis, up)
    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(p_verts, p_faces, -normal, pivot)
    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(p_verts, p_faces, normal, pivot)

    fcfg = FoundationConfig(
        ground_height_m=0.0,
        mu=float(mount.get("friction", 0.8)),
        normal_damping=float(mount.get("normal_damping", 0.0)),
        bristle_shear_fraction=float(mount.get("bristle_shear_fraction", 0.15)),
        bristle_damping_time_s=float(mount.get("bristle_damping_time_s", 4 * DT)),
    )
    cbed = ColumnBed(
        anchors,
        geom.rest_length_m,
        geom.area_m2,
        geom.neighbors,
        geom.spacing_m,
        np.where(geom.top_bonded, TOP_BONDED, TOP_FREE),
        shoe.material,
        fcfg,
        np.arange(1, dtype=np.int32),
        wp.array(entity.body_ipos[heel_id][None].astype(np.float32), dtype=wp.vec3, device=device),
        device=device,
        plantar_surface=(heel_v, heel_f),
        plantar_axis_local=tuple(up),
        per_world_plantar=True,
    )
    cbed.set_timesteps(DT)

    # Set up hinged distal toe plantar mesh + passive MTP parameters matching ShoeContact
    toe_v32 = np.ascontiguousarray(toe_v, dtype=np.float32)
    toe_mesh = wp.Mesh(
        points=wp.array(toe_v32, dtype=wp.vec3, device=device),
        indices=wp.array(toe_f.astype(np.int32).ravel(), device=device),
    )
    ctr = 0.5 * (toe_v32.max(axis=0) + toe_v32.min(axis=0))
    rad = float(np.linalg.norm(toe_v32 - ctr, axis=1).max() + 0.001)

    mtp = _ToeSurface()
    mtp.mesh = toe_mesh.id
    mtp.center = wp.vec3(*ctr)
    mtp.radius = rad
    mtp.pivot = wp.vec3(*pivot)
    mtp.axis = wp.vec3(*axis)
    mtp.qadr = 0
    mtp.vadr = 0
    mtp.q0 = float(entity.qpos0[entity.jnt_qposadr[toe_joint]])
    mtp.cutoff = float(PLANTAR_RAY_MAX_GAP_M)
    mtp.free = int(TOP_FREE)
    mtp.pressed = int(TOP_PRESSED)

    local_dof = entity.jnt_dofadr[toe_joint]
    full_m = np.empty((entity.nv, entity.nv))
    mujoco.mj_fullM(entity, neutral, full_m)
    inertia = float(full_m[local_dof, local_dof])
    damping = float(entity.dof_damping[local_dof])
    spring = float(mount.get(f"{word}_mtp_stiffness_nm_rad", entity.jnt_stiffness[toe_joint]))
    springref = float(np.deg2rad(mount.get(f"{word}_toe_rest_deg", 0.0)))
    min_ang, max_ang = (float(x) - mtp.q0 for x in entity.jnt_range[toe_joint])
    moment_arm = (np.cross(anchors - pivot, up) @ axis).astype(np.float64)
    distal = (anchors - pivot) @ normal > 0.0
    max_rate = 0.2 * float(geom.spacing_m) / (DT * float(np.abs(moment_arm[distal]).max()))

    heel_conn = wp.clone(cbed.bed.connection[:ncol])
    heel_gap = wp.clone(cbed.bed.top_gap[:ncol])
    on_toe = wp.zeros(ncol, dtype=wp.bool, device=device)
    env_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)
    q_wp = wp.zeros((1, 1), dtype=float, device=device)
    q_t = wp.to_torch(q_wp)
    on_toe_t = wp.to_torch(on_toe)
    carried_t = wp.to_torch(cbed.bed.carried).reshape(ncol)
    moment_arm_t = torch.as_tensor(moment_arm, dtype=torch.float32, device=device)

    st = SimpleNamespace(
        body_q=wp.zeros(1, dtype=wp.transform, device=device),
        body_qd=wp.zeros(1, dtype=wp.spatial_vector, device=device),
        body_f=wp.zeros(1, dtype=wp.spatial_vector, device=device),
    )
    bq, bqd = wp.to_torch(st.body_q), wp.to_torch(st.body_qd)
    pose_t = torch.as_tensor(np.ascontiguousarray(poses[:, None]), device=device)
    vel_t = torch.as_tensor(np.ascontiguousarray(vel[:, None]), device=device)
    f_sig = wp.to_torch(cbed.bed.normal_force)

    # Pass 1: run full clip to locate peak complete stance cleanly
    n_ticks = len(poses)
    all_forces = np.empty(n_ticks, dtype=np.float32)
    q_mtp = mtp.q0 + springref
    qd_mtp = 0.0

    def step_tick(tick: int):
        nonlocal q_mtp, qd_mtp
        q_t[0, 0] = q_mtp
        wp.launch(
            _moving_plantar_rays,
            (1, ncol),
            inputs=[
                env_wp, mtp, q_wp, wp.vec3(*up), ncol,
                cbed.bed.anchor_local, cbed.bed.rest_len, heel_conn, heel_gap,
            ],
            outputs=[cbed.bed.connection, cbed.bed.top_gap, on_toe],
            device=device,
        )
        bq.copy_(pose_t[tick])
        bqd.copy_(vel_t[tick])
        cbed.apply(st)

        # Exact passive MTP integration matching _apply_toe_torque + _project_toe_stop
        tau_c = float((carried_t * moment_arm_t * on_toe_t.float()).sum().item())
        ang = q_mtp - mtp.q0
        if tau_c != 0.0:
            direction = 1.0 if tau_c > 0.0 else -1.0
            stop = max_ang if direction > 0.0 else min_ang
            rate = float(np.clip((stop - ang) * direction / DT, 0.0, max_rate))
            t_lim = (inertia / DT + damping) * rate - (inertia / DT) * (qd_mtp * direction)
            t_lim = max(t_lim + spring * (ang - springref) * direction, 0.0)
            tau_c = direction * min(abs(tau_c), t_lim)

        tau_net = tau_c - spring * (ang - springref) - damping * qd_mtp
        qd_mtp = float(np.clip(qd_mtp + (tau_net / inertia) * DT, -max_rate, max_rate))
        ang_next = ang + qd_mtp * DT
        if (ang_next <= min_ang and qd_mtp < 0.0) or (ang_next >= max_ang and qd_mtp > 0.0):
            qd_mtp = 0.0
        q_mtp = mtp.q0 + float(np.clip(ang_next, min_ang, max_ang))
        return float(f_sig[0].item())

    with wp.ScopedDevice(device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        for tick in range(n_ticks):
            all_forces[tick] = step_tick(tick)

    # Return helper to replay and capture a specific stance window at high temporal density
    def capture_window(tick_start: int, tick_end: int, stride_hi: int):
        nonlocal q_mtp, qd_mtp
        cbed.reset()
        q_mtp = mtp.q0 + springref
        qd_mtp = 0.0
        n_hi = (tick_end - tick_start) // stride_hi + 1
        sigs = [wp.to_torch(getattr(cbed.bed, nm)).reshape(ncol) for nm in ("top", "bottom", "compression")]
        conn_t = wp.to_torch(cbed.bed.connection).reshape(ncol)
        hi_states = np.empty((n_hi, 3, ncol), dtype=np.float32)
        hi_forces = np.empty(n_hi, dtype=np.float32)
        hi_mtp = np.empty(n_hi, dtype=np.float64)
        hi_pressed = np.empty((n_hi, ncol), dtype=bool)
        hi_on_toe = np.empty((n_hi, ncol), dtype=bool)
        with wp.ScopedDevice(device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            for tick in range(tick_end + 1):
                fval = step_tick(tick)
                if tick >= tick_start and (tick - tick_start) % stride_hi == 0:
                    idx = (tick - tick_start) // stride_hi
                    if idx < n_hi:
                        for k, s_t in enumerate(sigs):
                            hi_states[idx, k] = s_t.cpu().numpy()
                        hi_forces[idx] = fval
                        hi_mtp[idx] = q_mtp
                        hi_pressed[idx] = (conn_t.cpu().numpy() == int(TOP_PRESSED))
                        hi_on_toe[idx] = on_toe_t.cpu().numpy()
        return hi_states, hi_forces, hi_mtp, hi_pressed, hi_on_toe

    # Also compute MTP line in shoe XY frame for the plantar column map
    # Map pivot & axis from calcn local frame back into shoe XY frame via least-squares fit on anchors
    xy_shoe = geom.anchor_bottom_m[:, :2]
    A = np.column_stack((anchors, np.ones(ncol)))
    M_xy, _, _, _ = np.linalg.lstsq(A, xy_shoe, rcond=None)
    p0_shoe = (np.append(pivot, 1.0) @ M_xy)
    p1_shoe = (np.append(pivot + 0.05 * axis, 1.0) @ M_xy)
    axis_shoe_xy = p1_shoe - p0_shoe
    axis_shoe_xy /= max(float(np.linalg.norm(axis_shoe_xy)), 1e-8)

    return all_forces, capture_window, {
        "xy_shoe": xy_shoe,
        "pivot_local": pivot,
        "axis_local": axis,
        "mtp_pivot_shoe_xy": p0_shoe,
        "mtp_axis_shoe_xy": axis_shoe_xy,
        "toe_qadr": int(entity.jnt_qposadr[toe_joint]),
        "toe_q0": float(mtp.q0),
        "ncol": ncol,
    }


def _add_mtp_hinge_marker(scene: mujoco.MjvScene, foot_pos: np.ndarray, foot_rot: np.ndarray, pivot_local: np.ndarray, axis_local: np.ndarray):
    """Draw a sleek coral-crimson hinge pin along the anatomical oblique MTP toe joint axis."""
    if scene.ngeom + 3 > scene.maxgeom:
        return
    p_w = foot_pos + foot_rot @ pivot_local
    a_w = foot_rot @ axis_local
    a_w /= max(float(np.linalg.norm(a_w)), 1e-8)
    end0 = p_w - 0.056 * a_w
    end1 = p_w + 0.056 * a_w
    zeros = np.zeros(3, dtype=np.float64)
    eye = np.eye(3, dtype=np.float64).ravel()

    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, zeros, zeros, eye, MTP_RGBA)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0022, end0, end1)
    g.specular, g.shininess = 0.35, 0.45
    scene.ngeom += 1

    for pt in (end0, end1):
        sg = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(sg, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.0038, 0.0, 0.0]), pt, eye, MTP_RGBA)
        sg.specular, sg.shininess = 0.35, 0.45
        scene.ngeom += 1


def _paste_rounded(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int = 10) -> None:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=radius, fill=255)
    canvas.paste(img, xy, mask)


def _draw_plantar_map(
    xy_shoe: np.ndarray,
    compression: np.ndarray,
    pressed: np.ndarray,
    force_n: float,
    mtp_pivot_xy: np.ndarray,
    mtp_axis_xy: np.ndarray,
    mtp_deg: float,
) -> Image.Image:
    """Render a crisp 2D plantar footprint map showing plantar-contacted columns, oblique MTP axis, and live COP."""
    img = Image.new("RGB", (MAP_W, MAP_H), "#f8fafc")
    draw = ImageDraw.Draw(img)

    x_long, y_lat = xy_shoe[:, 0], xy_shoe[:, 1]
    cx, cy = 0.5 * (x_long.min() + x_long.max()), 0.5 * (y_lat.min() + y_lat.max())
    span_x = max(x_long.max() - x_long.min(), 0.24)
    span_y = max(y_lat.max() - y_lat.min(), 0.10)
    scale = min((MAP_H - 76) / span_x, (MAP_W - 76) / span_y)

    def to_px(x_val, y_val):
        return MAP_W * 0.5 - (y_val - cy) * scale, MAP_H * 0.53 - (x_val - cx) * scale

    px, py = to_px(x_long, y_lat)

    for gy in range(44, MAP_H - 20, 44):
        draw.line((16, gy, MAP_W - 16, gy), fill="#edf2f7", width=1)
    for gx in range(36, MAP_W - 16, 44):
        draw.line((gx, 36, gx, MAP_H - 20), fill="#edf2f7", width=1)

    colors = compression_rgb(compression, max_mm=MAX_MM)
    r_full = max(2.3, 0.00215 * scale)
    r_rim = r_full * 0.58
    for x, y, rgb, is_p in zip(px, py, colors, pressed, strict=True):
        if is_p:
            c = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
            draw.ellipse((x - r_full, y - r_full, x + r_full, y + r_full), fill=c)
        else:
            draw.ellipse((x - r_rim, y - r_rim, x + r_rim, y + r_rim), fill="#cfd8e3")

    # Oblique dashed MTP hinge line across metatarsal heads
    p_a = mtp_pivot_xy - 0.064 * mtp_axis_xy
    p_b = mtp_pivot_xy + 0.064 * mtp_axis_xy
    ax, ay = to_px(p_a[0], p_a[1])
    bx, by = to_px(p_b[0], p_b[1])
    n_dash = 11
    for k in range(0, n_dash, 2):
        t0, t1 = k / n_dash, min(1.0, (k + 0.65) / n_dash)
        draw.line(
            (ax + t0 * (bx - ax), ay + t0 * (by - ay), ax + t1 * (bx - ax), ay + t1 * (by - ay)),
            fill=CORAL,
            width=2,
        )
    lbl_x = max(ax, bx) + 6
    lbl_y = ay if ax >= bx else by
    draw.text((min(lbl_x, MAP_W - 38), lbl_y), "MTP", font=font(10, True), fill=CORAL, anchor="lm")

    # Live COP crosshair when loaded
    if force_n > 35.0:
        w = np.maximum(compression, 0.0)
        ws = float(w.sum())
        if ws > 1e-9:
            cop_x = float((px * w).sum() / ws)
            cop_y = float((py * w).sum() / ws)
            draw.ellipse((cop_x - 8, cop_y - 8, cop_x + 8, cop_y + 8), outline=INK, width=2)
            draw.line((cop_x - 12, cop_y, cop_x + 12, cop_y), fill=INK, width=2)
            draw.line((cop_x, cop_y - 12, cop_x, cop_y + 12), fill=INK, width=2)

    draw.text((14, 10), "Plantar contact map", font=font(14, True), fill=INK)
    draw.text((MAP_W - 14, 12), f"MTP {mtp_deg:+5.1f}°", font=font(12, True), fill=CORAL, anchor="ra")
    draw.text((MAP_W * 0.5, 34), "TOES", font=font(10, True), fill=SOFT, anchor="mt")
    draw.text((MAP_W * 0.5, MAP_H - 12), "HEEL", font=font(10, True), fill=SOFT, anchor="mb")
    return img


def _phase_label(i: int, force_n: float, peak_idx: int) -> str:
    if force_n <= 40.0:
        return "Approach" if i < peak_idx else "Swing / Lift-off"
    if i < peak_idx - 4:
        return "Heel Strike & Loading"
    if i <= peak_idx + 4:
        return "Mid-Stance Peak Load"
    return "MTP Dorsiflexion & Push-Off"


def _draw_grf_mtp_panel(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    wh: tuple[int, int],
    forces: np.ndarray,
    mtp_deg: np.ndarray,
    idx: int,
):
    x, y = xy
    w, h = wh
    draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=CARD, outline=BORDER, width=1)
    draw.text((x + 14, y + 7), "Vertical GRF (N)", font=font(12, True), fill=TEAL)
    draw.text((x + 132, y + 7), "·  MTP Toe Dorsiflexion (°)", font=font(12, True), fill=CORAL)
    draw.text((x + w - 14, y + 7), f"{forces[idx]:4.0f} N  |  {mtp_deg[idx]:+5.1f}°", font=font(12, True), fill=INK, anchor="ra")

    px0, py0, px1, py1 = x + 44, y + 28, x + w - 42, y + h - 12
    fmax = max(float(forces.max()), 1500.0)
    fmax_round = int(np.ceil(fmax / 500.0) * 500)
    ang_lo, ang_hi = -50.0, 5.0

    for frac in (0.0, 0.5, 1.0):
        yy = py1 - frac * (py1 - py0)
        draw.line((px0, yy, px1, yy), fill="#e7edf4", width=1)
        draw.text((px0 - 6, yy), f"{int(frac * fmax_round)}", font=font(10), fill=SOFT, anchor="rm")
    draw.text((px1 + 6, py0), "-50°", font=font(10), fill=CORAL, anchor="lm")
    draw.text((px1 + 6, py1), "0°", font=font(10), fill=CORAL, anchor="lm")

    xs = np.linspace(px0, px1, len(forces))
    # GRF trace (teal)
    ys_f = py1 - np.clip(forces / fmax_round, 0.0, 1.0) * (py1 - py0)
    pts_f = list(zip(xs.tolist(), ys_f.tolist(), strict=True))
    draw.line(pts_f, fill="#d4e4e7", width=2)
    if idx > 0:
        draw.line(pts_f[: idx + 1], fill=TEAL, width=3)

    # MTP dorsiflexion trace (coral, plotting -mtp_deg upward so higher = more dorsiflexion!)
    ys_m = py1 - np.clip((-mtp_deg) / 50.0, 0.0, 1.0) * (py1 - py0)
    pts_m = list(zip(xs.tolist(), ys_m.tolist(), strict=True))
    draw.line(pts_m, fill="#f3d6d1", width=2)
    if idx > 0:
        draw.line(pts_m[: idx + 1], fill=CORAL, width=2)

    cx = xs[idx]
    draw.line((cx, py0, cx, py1), fill="#94a3b8", width=1)
    draw.ellipse((cx - 4.5, ys_f[idx] - 4.5, cx + 4.5, ys_f[idx] + 4.5), fill=TEAL, outline="#ffffff", width=2)
    draw.ellipse((cx - 4.0, ys_m[idx] - 4.0, cx + 4.0, ys_m[idx] + 4.0), fill=CORAL, outline="#ffffff", width=1)


def compose_frame(
    macro_img: Image.Image,
    map_img: Image.Image,
    forces: np.ndarray,
    mtp_deg: np.ndarray,
    idx: int,
    peak_mm: float,
    phase: str,
    shoe_title: str,
    n_cols: int,
    speed: float,
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((18, 10), f"{shoe_title} · Plantar & MTP Deformation", font=font(20, True), fill=INK)
    draw.text((18, 36), f"{n_cols} columns · passive MTP hinge · {speed:.2f}× slow motion · {phase}", font=font(13), fill=MUTED)
    draw.text((WIDTH - 18, 12), f"Peak {peak_mm:4.1f} mm", font=font(18, True), fill=TEAL, anchor="ra")
    draw.text((WIDTH - 18, 36), f"MTP {mtp_deg[idx]:+5.1f}°  ·  {forces[idx]:4.0f} N", font=font(13, True), fill=CORAL, anchor="ra")

    mx, my = 16, 62
    draw.rounded_rectangle((mx - 1, my - 1, mx + MACRO_W + 1, my + MACRO_H + 1), radius=12, fill=CARD, outline=BORDER, width=1)
    _paste_rounded(canvas, macro_img, (mx, my), radius=11)

    rx = mx + MACRO_W + 16
    draw.rounded_rectangle((rx - 1, my - 1, rx + MAP_W + 1, my + MAP_H + 1), radius=12, fill=CARD, outline=BORDER, width=1)
    _paste_rounded(canvas, map_img, (rx, my), radius=11)

    by = my + MACRO_H + 12
    _draw_grf_mtp_panel(draw, (mx, by), (MACRO_W, 92), forces, mtp_deg, idx)

    draw.rounded_rectangle((rx, by, rx + MAP_W, by + 92), radius=12, fill=CARD, outline=BORDER, width=1)
    draw.text((rx + 14, by + 10), "Column compression", font=font(13, True), fill=INK)
    draw.text((rx + MAP_W - 14, by + 12), "Plantar surface", font=font(11), fill=SOFT, anchor="ra")
    ramp_w = MAP_W - 28
    ramp = compression_rgb(np.linspace(0.0, MAX_MM / 1000.0, ramp_w), max_mm=MAX_MM)
    _paste_rounded(canvas, Image.fromarray(np.repeat(ramp[None], 12, axis=0)), (rx + 14, by + 36), radius=4)
    for val in (0, 7, 14, 22):
        xx = rx + 14 + (ramp_w - 1) * val / MAX_MM
        draw.line((xx, by + 50, xx, by + 55), fill=SOFT)
        lbl = f"{val} mm" + ("+" if val == int(MAX_MM) else "")
        anc = "lt" if val == 0 else ("rt" if val == int(MAX_MM) else "mt")
        draw.text((xx, by + 57), lbl, anchor=anc, font=font(11), fill=MUTED)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shoe", choices=("Dev3", "FR3"), default="Dev3")
    ap.add_argument("--side", choices=("r", "l"), default="r")
    ap.add_argument("--speed", type=float, default=0.10, help="playback speed relative to real time (e.g. 0.10 = 10x slower)")
    ap.add_argument("--out-dir", type=Path, default=DATA / "calibrated_motion_video")
    ap.add_argument("--no-upper", action="store_true")
    args = ap.parse_args()

    if args.shoe == "Dev3":
        clip_path = DATA / "f01_dev3_force_fit" / "calibrated" / "Dev3_1.npz"
        title = "Puma Deviate Nitro Elite 3"
    else:
        clip_path = DATA / "f01_fr3_force_fit" / "calibrated" / "FR3_1.npz"
        title = "Puma Fast-R Nitro Elite 3"

    mount = _load_canonical_mount(args.shoe)
    word = "right" if args.side == "r" else "left"
    toe_rest_rad = float(np.deg2rad(mount.get(f"{word}_toe_rest_deg", 0.0)))

    entity = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    clock, qpos, poses, vel = _load_motion_passive_mtp(clip_path, entity, args.side, toe_rest_rad)

    all_forces, capture_window, info = _replay_plantar_mtp(entity, mount, args.side, poses, vel)
    tick_start, tick_end = _find_best_stance(all_forces, pad_ticks=200)

    sample_hz = GIF_FPS / max(args.speed, 0.02)
    stride_hi = max(1, round(1.0 / (DT * sample_hz)))
    actual_speed = GIF_FPS * stride_hi * DT
    hi_states, hi_forces, hi_mtp, hi_pressed, _ = capture_window(tick_start, tick_end, stride_hi)
    n_hi = len(hi_forces)
    hi_qpos = np.empty((n_hi, qpos.shape[1]), dtype=np.float64)
    for i in range(n_hi):
        hi_qpos[i] = qpos[tick_start + i * stride_hi]
        hi_qpos[i, info["toe_qadr"]] = hi_mtp[i]
    hi_mtp_deg = np.rad2deg(hi_mtp - info["toe_q0"])

    model, handles = build_scene(
        lambda: get_spec(locomotion=True, digital_shoes=True, passive_mtp=True),
        shoe_mount=mount,
        shoe_style="columns",
        show_upper=not args.no_upper,
        upper_rgba=(0.16, 0.34, 0.52, 0.13),
        shadowsize=4096,
        offsamples=8,
        offwidth=MACRO_W,
        offheight=MACRO_H,
        return_shoe_handles=True,
    )
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, MACRO_H, MACRO_W, max_geom=8000)
    opt = studio_option(show_skin=False, show_tendons=False)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 104.0
    cam.elevation = -16.0
    cam.distance = 0.37

    handle = handles[args.side]
    bid = handle["bid"]
    peak_idx = int(np.argmax(hi_forces))

    data.qpos[:] = hi_qpos[peak_idx]
    mujoco.mj_forward(model, data)
    bw_mid, tw_mid, _ = update_shoe_mesh(model, [renderer], handle, data.xpos[bid], data.xmat[bid].reshape(3, 3))
    anchor_xy = 0.5 * (bw_mid.mean(axis=0) + tw_mid.mean(axis=0))

    frames: list[Image.Image] = []
    try:
        for i in range(n_hi):
            data.qpos[:] = hi_qpos[i]
            mujoco.mj_forward(model, data)
            fpos = data.xpos[bid]
            frot = data.xmat[bid].reshape(3, 3)
            bw, tw, comp = update_shoe_mesh(
                model,
                [renderer],
                handle,
                fpos,
                frot,
                top_disp=hi_states[i, 0],
                bot_disp=hi_states[i, 1],
                compression=hi_states[i, 2],
                max_mm=MAX_MM,
            )
            center = 0.5 * (bw.mean(axis=0) + tw.mean(axis=0))
            cam.lookat[:] = (
                0.75 * float(anchor_xy[0]) + 0.25 * float(center[0]),
                0.75 * float(anchor_xy[1]) + 0.25 * float(center[1]),
                0.056,
            )
            renderer.update_scene(data, cam, opt)
            scene = renderer.scene
            scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
            add_shoe_columns(scene, bw, tw, comp, radius_m=0.00105, max_mm=MAX_MM)
            _add_mtp_hinge_marker(scene, fpos, frot, info["pivot_local"], info["axis_local"])
            add_grf_arrow(scene, bw, comp, float(hi_forces[i]))
            macro_img = Image.fromarray(renderer.render())
            map_img = _draw_plantar_map(
                info["xy_shoe"],
                comp,
                hi_pressed[i],
                float(hi_forces[i]),
                info["mtp_pivot_shoe_xy"],
                info["mtp_axis_shoe_xy"],
                float(hi_mtp_deg[i]),
            )
            phase = _phase_label(i, float(hi_forces[i]), peak_idx)
            frames.append(
                compose_frame(
                    macro_img,
                    map_img,
                    hi_forces,
                    hi_mtp_deg,
                    i,
                    1000.0 * float(comp.max()),
                    phase,
                    title,
                    info["ncol"],
                    actual_speed,
                )
            )
    finally:
        renderer.close()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mp4_path = out / f"shoe_deformation_{args.shoe.lower()}.mp4"
    gif_path = out / f"shoe_deformation_{args.shoe.lower()}.gif"
    snap_path = out / f"shoe_deformation_{args.shoe.lower()}_peak.png"
    frames[peak_idx].save(snap_path)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(GIF_FPS), "-i", "-",
            "-an", "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-movflags", "+faststart", str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    for fr in frames:
        proc.stdin.write(np.asarray(fr).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg MP4 encode failed")

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(mp4_path),
            "-vf", f"fps={GIF_FPS},split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ],
        check=True,
    )
    print(
        f"Wrote {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB) and {mp4_path} "
        f"({n_hi} frames, peak {hi_forces.max():.0f} N, MTP range [{hi_mtp_deg.min():.1f}°, {hi_mtp_deg.max():.1f}°])"
    )


if __name__ == "__main__":
    main()

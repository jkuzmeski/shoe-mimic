"""Render the calibrated F01 motion clips and their Digital Shoe column histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp
from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, ColumnBed
from digital_shoe.runtime import FoundationConfig
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors
from muscle_supermimic.tasks.tracking.scripts.render import build_scene

DATA = Path(__file__).resolve().parents[1] / "data"
DT, MOTION_FPS, VIDEO_FPS = 0.0005, 50, 25
STRIDE = round(1 / (DT * MOTION_FPS))
WIDTH, HEIGHT = 1280, 720
MOTION_WIDTH, MOTION_HEIGHT = 820, 552
SHOE_SIDES = ("r", "l")
ENTITY = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
INFO = ModelInfo(ENTITY)
FONTS = Path("C:/Windows/Fonts")
PALETTE = np.array([[69, 99, 133], [40, 151, 197], [65, 206, 184], [248, 203, 107], [250, 101, 61]])
COLOR_MAX_MM = 30
NIGHT = "#132334"
LIGHT = "#f5f7fa"
_rest = mujoco.MjData(ENTITY)
mujoco.mj_kinematics(ENTITY, _rest)
REST_FEET = [_rest.xmat[ENTITY.body(f"calcn_{side}").id].reshape(3, 3).copy() for side in SHOE_SIDES]


@cache
def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)


def rgb_for(compression):
    value = np.clip(np.asarray(compression) / (COLOR_MAX_MM / 1000), 0.0, 1.0)
    xp = np.linspace(0.0, 1.0, len(PALETTE))
    return np.stack([np.interp(value, xp, channel) for channel in PALETTE.T], axis=-1).astype(np.uint8)


def motion(clip_path):
    with np.load(clip_path, allow_pickle=False) as clip:
        names = list(clip["joint_names"])
        joints = clip["joint_pos"][:, [names.index(name) for name in INFO.indep_names]]
        xyz = clip["root_pos"]
        t = np.arange(len(xyz), dtype=float) / float(clip["fps"])
        clock = np.arange(round(t[-1] / DT) + 1, dtype=float) * DT
        clock[-1] = t[-1]

        def interp(values):
            return np.stack([np.interp(clock, t, column) for column in values.T], axis=-1)

        hips = Slerp(t, Rotation.from_quat(clip["root_quat"], scalar_first=True))(clock).as_matrix()
        qroot = Rotation.from_matrix(hips @ root_offset(ENTITY).T).as_quat(scalar_first=True)
    qpos = np.column_stack((interp(xyz), qroot, INFO.full_joint_pos(interp(joints))[0]))
    data = mujoco.MjData(ENTITY)
    feet = [ENTITY.body(f"calcn_{side}").id for side in SHOE_SIDES]
    poses = np.empty((len(qpos), 2, 7), dtype=np.float64)
    com = np.empty((len(qpos), 2, 3), dtype=np.float64)
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(ENTITY, data)
        poses[i, :, :3] = data.xpos[feet]
        poses[i, :, 3:] = data.xquat[feet][:, [1, 2, 3, 0]]
        com[i] = data.xipos[feet]
    a = Rotation.from_quat(poses[2:, :, 3:].reshape(-1, 4))
    b = Rotation.from_quat(poses[:-2, :, 3:].reshape(-1, 4))
    omega = (a * b.inv()).as_rotvec().reshape(-1, 2, 3) / (2 * DT)
    omega = np.pad(omega, ((1, 1), (0, 0), (0, 0)), mode="edge")
    vel = np.concatenate((np.gradient(com, DT, axis=0), omega), axis=-1)
    return clock, qpos, poses.astype(np.float32), vel.astype(np.float32)


def replay_bed(mount, side_index, pose, velocity, frame_count):
    side, word = (("r", "right"), ("l", "left"))[side_index]
    asset_path = Path(mount[f"{word}_artifact"])
    shoe = load_foot_shoe(asset_path, side)
    angles = (mount.get(f"{word}_{axis}_deg", 0.0) for axis in ("pitch", "roll", "yaw"))
    anchors = mounted_anchors(shoe, side, tuple(mount[f"{word}_offset_m"]), *angles)
    geom = shoe.column_bed
    worlds = pose.shape[1]
    body = ENTITY.body(f"calcn_{side}").id
    device = "cuda:0"
    bed = ColumnBed(
        anchors,
        geom.rest_length_m,
        geom.area_m2,
        geom.neighbors,
        geom.spacing_m,
        np.where(geom.top_bonded, TOP_BONDED, TOP_FREE),
        shoe.material,
        FoundationConfig(ground_height_m=0.0, mu=0.8, bristle_damping_time_s=4 * DT),
        np.arange(worlds, dtype=np.int32),
        wp.array(np.repeat(ENTITY.body_ipos[body][None], worlds, axis=0), dtype=wp.vec3, device=device),
        device=device,
    )
    bed.set_timesteps(DT)
    state = SimpleNamespace(
        body_q=wp.zeros(worlds, dtype=wp.transform, device=device),
        body_qd=wp.zeros(worlds, dtype=wp.spatial_vector, device=device),
        body_f=wp.zeros(worlds, dtype=wp.spatial_vector, device=device),
    )
    body_q, body_qd = wp.to_torch(state.body_q), wp.to_torch(state.body_qd)
    pose = torch.as_tensor(np.ascontiguousarray(pose), device=device)
    velocity = torch.as_tensor(np.ascontiguousarray(velocity), device=device)
    ncol = len(anchors)
    signals = [wp.to_torch(getattr(bed.bed, name)).reshape(worlds, ncol) for name in ("top", "bottom", "compression")]
    force = wp.to_torch(bed.bed.normal_force)
    states = torch.empty((frame_count, worlds, 3, ncol), device=device)
    force_history = torch.empty((frame_count, worlds), device=device)
    with wp.ScopedDevice(device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        for i in range((frame_count - 1) * STRIDE + 1):
            body_q.copy_(pose[i])
            body_qd.copy_(velocity[i])
            bed.apply(state)
            if i % STRIDE == 0:
                frame = i // STRIDE
                for k, signal in enumerate(signals):
                    states[frame, :, k].copy_(signal)
                force_history[frame].copy_(force)
    return anchors, geom.rest_length_m, states.cpu().numpy(), force_history.cpu().numpy(), asset_path


def endpoints(anchors, lengths, shoe_pose, state):
    matrix = Rotation.from_quat(shoe_pose[3:]).as_matrix()
    rest_bottom = anchors @ matrix.T + shoe_pose[:3]
    bottom, top = rest_bottom.copy(), rest_bottom.copy()
    top[:, 2] += lengths - state[0]
    bottom[:, 2] -= state[1]
    return bottom, top, rgb_for(state[2])


class Renderer:
    def __init__(self):
        self.model = build_scene(lambda: get_spec(locomotion=True, digital_shoes=True))
        self.model.vis.quality.shadowsize = 4096
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, MOTION_HEIGHT, MOTION_WIDTH, max_geom=6000)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth = 106.0
        self.camera.elevation = -11.0
        self.camera.distance = 2.40
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 1
        self.identity = np.eye(3).ravel()
        self.gsize = np.zeros(3)
        self.gpos = np.zeros(3)

    def run_frame(self, qpos, soles):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = (qpos[0] + 0.05, qpos[1], 0.81)
        self.renderer.update_scene(self.data, self.camera, self.opt)
        scene = self.renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        for bottom, top, colors in soles:
            for a, b, rgb in zip(bottom[::3], top[::3], colors[::3], strict=True):
                geom = scene.geoms[scene.ngeom]
                color = np.asarray([*(rgb / 255.0), 1.0], dtype=np.float32)
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, self.gsize, self.gpos, self.identity, color)
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, a, b)
                scene.ngeom += 1
        return Image.fromarray(self.renderer.render())


def draw_sole(canvas, xy, title, sole, pose, foot, compression, force):
    x, y = xy
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((x, y, x + 366, y + 238), radius=14, fill=NIGHT)
    draw.text((x + 16, y + 12), title, fill="#ffffff", font=font(20, True))
    draw.text(
        (x + 16, y + 43),
        f"Peak {1000 * compression.max():4.1f} mm     Load {force:4.0f} N",
        fill="#b6c9da",
        font=font(15),
    )
    bottom, top, colors = sole
    to_view = Rotation.from_quat(pose[3:]).as_matrix() @ REST_FEET[foot].T
    bottom = (bottom - pose[:3]) @ to_view
    top = (top - pose[:3]) @ to_view
    origin = (bottom + top).mean(axis=0) * 0.5

    # Follow the shoe frame so rotation during swing never clips the close-up.
    def project(points):
        p = points - origin
        return np.column_stack((171 + 920 * (p[:, 0] - 0.48 * p[:, 1]), 82 - 920 * (p[:, 2] + 0.46 * p[:, 1])))

    pix_b, pix_t = project(bottom), project(top)
    layer = Image.new("RGB", (342, 160), NIGHT)
    detail = ImageDraw.Draw(layer)
    order = np.argsort(-bottom[:, 1] + bottom[:, 0] * 0.3)
    for i in order:
        anchor = pix_b[i]
        cap = pix_t[i]
        color = tuple(colors[i])
        detail.line((*anchor, *cap), fill=color, width=4)
        detail.ellipse((cap[0] - 2, cap[1] - 2, cap[0] + 2, cap[1] + 2), fill=color)
    canvas.paste(layer, (x + 12, y + 70))


def compose(body_view, soles, poses, states, force, shoe_name, title, time_s, duration):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), LIGHT)
    draw = ImageDraw.Draw(canvas)
    draw.text((34, 20), shoe_name, font=font(31, True), fill="#142c3b")
    draw.text((35, 62), f"{title}  |  Calibrated reference replay", font=font(19), fill="#486176")
    canvas.paste(body_view, (31, 104))
    xmark, ymark = 47, 661
    draw.text((xmark, ymark + 17), f"Motion time {time_s:04.2f} s   •   ½ speed", font=font(16), fill="#486176")
    draw.rounded_rectangle((xmark, ymark + 5, 832, ymark + 9), radius=2, fill="#d8e2e9")
    draw.rounded_rectangle(
        (xmark, ymark + 5, max(xmark + 1, xmark + (832 - xmark) * time_s / duration), ymark + 9), radius=2, fill="#1c8c91"
    )
    for col, name in enumerate(("Right shoe", "Left shoe")):
        draw_sole(canvas, (881, 104 + 249 * col), name, soles[col], poses[col], col, states[col][2], force[col])
    draw.text((893, 604), "Column compression", font=font(16, True), fill="#142c3b")
    ramp = rgb_for(np.linspace(0, COLOR_MAX_MM / 1000, 316))
    canvas.paste(Image.fromarray(np.repeat(ramp[None], 12, axis=0)), (895, 633))
    for value in (0, 10, 20, 30):
        xx = 895 + 315 * value / 30
        draw.line((xx, 646, xx, 652), fill="#486176")
        draw.text((xx, 657), f"{value} mm" + ("+" if value == 30 else ""), anchor="mt", font=font(13), fill="#486176")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DATA / "calibrated_motion_video")
    args = ap.parse_args()
    groups = [
        (
            "Puma Deviate Nitro Elite 3",
            DATA / "f01_dev3_force_fit" / "calibrated",
            [("Dev3_1", "mount fit"), ("full_markers/Dev3_2", "held out · five measured markers")],
        ),
        ("Puma Fast-R Nitro Elite 3", DATA / "f01_fr3_force_fit" / "calibrated", [("FR3_1", "mount fit"), ("FR3_2", "held out")]),
    ]
    if args.preview:
        groups = [(groups[0][0], groups[0][1], [groups[0][2][0]])]
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    output = out / ("preview_v2.mp4" if args.preview else "calibrated_motions.mp4")
    if output.exists():
        raise FileExistsError(output)
    renderer = Renderer()
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{WIDTH}x{HEIGHT}",
            "-framerate",
            str(VIDEO_FPS),
            "-i",
            "-",
            "-an",
            "-vf",
            "format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    delivered = []
    frames_written = 0
    try:
        for shoe_name, folder, names in groups:
            summary = folder / "summary.json"
            mount = json.loads(summary.read_text())["shoe_mount"]
            paths = [folder / f"{trial}.npz" for trial, _ in names]
            motions = [motion(path) for path in paths]
            ticks = min(len(m[0]) for m in motions)
            n = (ticks - 1) // STRIDE + 1
            if args.preview:
                n = 55
            all_pose = np.stack([m[2][:ticks] for m in motions], axis=1)
            all_vel = np.stack([m[3][:ticks] for m in motions], axis=1)
            replay = [replay_bed(mount, i, all_pose[:, :, i], all_vel[:, :, i], n) for i in range(2)]
            for j, ((trial, role), path, (clock, qpos, poses, _)) in enumerate(zip(names, paths, motions, strict=True)):
                label = f"{Path(trial).name} · {role}"
                comp_range = [float((1000 * bed[2][:, j, 2]).max()) for bed in replay]
                active = [int(np.count_nonzero(bed[3][:, j] > 50)) for bed in replay]
                if not np.isfinite(comp_range).all() or min(comp_range) <= 0 or min(active) <= 0:
                    raise RuntimeError(f"{label}: both shoes must show finite compression under load")
                start_frame = frames_written
                for i in range(n):
                    pose = poses[i * STRIDE]
                    state = [bed[2][i, j] for bed in replay]
                    force = [bed[3][i, j] for bed in replay]
                    soles = [endpoints(bed[0], bed[1], pose[k], state[k]) for k, bed in enumerate(replay)]
                    body = renderer.run_frame(qpos[i * STRIDE], soles)
                    result = compose(body, soles, pose, state, force, shoe_name, label, clock[i * STRIDE], clock[-1])
                    proc.stdin.write(np.asarray(result).tobytes())
                    if args.preview and i in (0, 10, 26, 42):
                        result.save(out / f"preview_v2_{i:02d}.png")
                    frames_written += 1
                sources = (path, summary, *(bed[4] for bed in replay))
                delivered.append(
                    {
                        "trial": Path(trial).name,
                        "role": role,
                        "shoe": shoe_name,
                        "video_start_s": start_frame / VIDEO_FPS,
                        "frames": n,
                        "peak_compression_mm_right_left": comp_range,
                        "loaded_frames_right_left": active,
                        "sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
                    }
                )
                print(label, n, "frames", "compression maxima mm", np.round(comp_range, 1), flush=True)
    finally:
        proc.stdin.close()
        code = proc.wait()
        renderer.renderer.close()
    if code:
        raise RuntimeError(f"ffmpeg exited with status {code}")
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "video": str(output),
                "mode": "prescribed calibrated kinematics with Digital Shoe deformation",
                "physics_dt_s": DT,
                "source_sampling_fps": MOTION_FPS,
                "video_fps": VIDEO_FPS,
                "video_frames": frames_written,
                "colorbar_max_mm": COLOR_MAX_MM,
                "chapters": delivered,
            },
            indent=2,
        )
        + "\n"
    )
    print(output, f"{frames_written / VIDEO_FPS:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()

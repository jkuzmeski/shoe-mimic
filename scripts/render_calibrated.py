"""Render calibrated F01 motion clips and 3D Digital Shoe deformation in Light Studio style."""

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
from muscle_supermimic.tasks.tracking.scripts.render import (
    COMPRESSION_MAX_MM,
    add_grf_arrow,
    add_shoe_columns,
    build_scene,
    compression_rgb,
    studio_option,
    update_shoe_mesh,
)

DATA = Path(__file__).resolve().parents[1] / "data"
DT, MOTION_FPS, VIDEO_FPS = 0.0005, 50, 25
STRIDE = round(1 / (DT * MOTION_FPS))

WIDTH, HEIGHT = 1280, 720
MOTION_WIDTH, MOTION_HEIGHT = 804, 548
CLOSEUP_WIDTH, CLOSEUP_HEIGHT = 388, 188
SHOE_SIDES = ("r", "l")
ENTITY = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
INFO = ModelInfo(ENTITY)
FONTS = Path("C:/Windows/Fonts")

BG_LIGHT = "#f4f6f9"
CARD_BG = "#ffffff"
CARD_BORDER = "#dce3ec"
INK_PRIMARY = "#102132"
INK_SECONDARY = "#52667a"
INK_MUTED = "#7b8fa3"
ACCENT_TEAL = "#0d8a96"
TRACK_BG = "#dfe7ef"


@cache
def font(size: int, bold: bool = False):
    return ImageFont.truetype(str(FONTS / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)


def motion(clip_path: Path):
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


def replay_bed(mount, side_index: int, pose, velocity, frame_count: int):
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
    return {
        "anchors": anchors,
        "lengths": geom.rest_length_m,
        "spacing_m": float(geom.spacing_m),
        "states": states.cpu().numpy(),
        "force": force_history.cpu().numpy(),
        "asset_path": asset_path,
    }


class StudioRenderer:
    """Light Studio MuJoCo renderer for full-body skeleton + real 3D close-up shoe views."""

    def __init__(
        self,
        shoe_mount: dict,
        *,
        shoe_style: str = "columns",
        show_upper: bool = True,
        show_skin: bool = False,
        show_grf: bool = True,
    ):
        self.shoe_style = shoe_style
        self.model, self.shoe_handles = build_scene(
            lambda: get_spec(locomotion=True, digital_shoes=True),
            shoe_mount=shoe_mount,
            shoe_style=shoe_style,
            show_upper=show_upper,
            shadowsize=4096,
            offsamples=8,
            offwidth=MOTION_WIDTH,
            offheight=MOTION_HEIGHT,
            return_shoe_handles=True,
        )
        self.data = mujoco.MjData(self.model)
        max_g = 8000 if shoe_style == "columns" else 4000
        self.body_renderer = mujoco.Renderer(self.model, MOTION_HEIGHT, MOTION_WIDTH, max_geom=max_g)
        self.closeup_renderer = mujoco.Renderer(self.model, CLOSEUP_HEIGHT, CLOSEUP_WIDTH, max_geom=max_g)
        self.opt = studio_option(show_skin=show_skin, show_tendons=True)
        self.closeup_opt = studio_option(show_skin=show_skin, show_tendons=False)
        self.show_grf = show_grf

        self.body_cam = mujoco.MjvCamera()
        self.body_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.body_cam.azimuth = 104.0
        self.body_cam.elevation = -9.5
        self.body_cam.distance = 2.72

        self.closeup_cam = mujoco.MjvCamera()
        self.closeup_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.closeup_cam.elevation = -18.0
        self.closeup_cam.distance = 0.42

    def render_views(self, qpos: np.ndarray, states, forces) -> tuple[Image.Image, list[Image.Image]]:
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

        # Compute rigidly-rotated deformed column endpoints (and update GPU mesh/texture if shoe_style == "mesh")
        world_soles = []
        renderers = [self.body_renderer, self.closeup_renderer]
        for side, state in zip(SHOE_SIDES, states, strict=True):
            handle = self.shoe_handles[side]
            bid = handle["bid"]
            bottom_w, top_w, comp = update_shoe_mesh(
                self.model,
                renderers,
                handle,
                self.data.xpos[bid],
                self.data.xmat[bid].reshape(3, 3),
                top_disp=state[0],
                bot_disp=state[1],
                compression=state[2],
                max_mm=COMPRESSION_MAX_MM,
            )
            world_soles.append((bottom_w, top_w, comp))

        # Full-body studio view (skull to shoes + ground shadow cleanly framed)
        self.body_cam.lookat[:] = (float(qpos[0]) + 0.04, float(qpos[1]), 0.90)
        self.body_renderer.update_scene(self.data, self.body_cam, self.opt)
        bscene = self.body_renderer.scene
        bscene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        bscene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        bscene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        if self.shoe_style == "columns":
            for bottom_w, top_w, comp in world_soles:
                add_shoe_columns(bscene, bottom_w, top_w, comp, radius_m=0.00105, max_mm=COMPRESSION_MAX_MM)
        body_img = Image.fromarray(self.body_renderer.render())

        # Dedicated 3D close-up view for Right (0) and Left (1) shoes
        closeups = []
        for idx, (bottom_w, top_w, comp) in enumerate(world_soles):
            center = 0.5 * (bottom_w.mean(axis=0) + top_w.mean(axis=0))
            self.closeup_cam.azimuth = 108.0
            self.closeup_cam.lookat[:] = (float(center[0]), float(center[1]), max(0.052, float(center[2]) + 0.012))
            self.closeup_renderer.update_scene(self.data, self.closeup_cam, self.closeup_opt)
            cscene = self.closeup_renderer.scene
            cscene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
            cscene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            cscene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
            if self.shoe_style == "columns":
                add_shoe_columns(cscene, bottom_w, top_w, comp, radius_m=0.0011, max_mm=COMPRESSION_MAX_MM)
            if self.show_grf:
                add_grf_arrow(cscene, bottom_w, comp, float(forces[idx]))
            closeups.append(Image.fromarray(self.closeup_renderer.render()))

        return body_img, closeups

    def close(self):
        self.body_renderer.close()
        self.closeup_renderer.close()


def _paste_rounded(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], radius: int = 10) -> None:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=radius, fill=255)
    canvas.paste(img, xy, mask)


def _draw_shoe_card(
    canvas: Image.Image,
    xy: tuple[int, int],
    title: str,
    closeup: Image.Image,
    compression: np.ndarray,
    force_n: float,
) -> None:
    x, y = xy
    w, h = 412, 252
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((x + 14, y + 10), title, fill=INK_PRIMARY, font=font(18, True))
    peak_mm = 1000.0 * float(compression.max())
    load_color = ACCENT_TEAL if force_n > 50.0 else INK_MUTED
    draw.text((x + w - 14, y + 12), f"{force_n:4.0f} N", fill=load_color, font=font(17, True), anchor="ra")
    draw.text((x + 14, y + 34), f"Peak compression {peak_mm:4.1f} mm", fill=INK_SECONDARY, font=font(13))
    _paste_rounded(canvas, closeup, (x + 12, y + 56), radius=10)
    draw.rounded_rectangle((x + 12, y + 56, x + 12 + CLOSEUP_WIDTH, y + 56 + CLOSEUP_HEIGHT), radius=10, outline="#e5ecf3", width=1)


def compose(body_view, closeups, states, force, shoe_name: str, title: str, time_s: float, duration: float) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG_LIGHT)
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.text((28, 16), shoe_name, font=font(28, True), fill=INK_PRIMARY)
    draw.text((29, 54), f"{title}  ·  Calibrated reference replay", font=font(16), fill=INK_SECONDARY)

    # Main 3D studio skeleton + shoe viewport card
    bx, by = 24, 92
    draw.rounded_rectangle(
        (bx - 1, by - 1, bx + MOTION_WIDTH + 1, by + MOTION_HEIGHT + 1),
        radius=14,
        fill=CARD_BG,
        outline=CARD_BORDER,
        width=1,
    )
    _paste_rounded(canvas, body_view, (bx, by), radius=13)

    # Timeline footer under main viewport
    xmark, ymark = 30, 658
    bar_end = bx + MOTION_WIDTH - 6
    draw.rounded_rectangle((xmark, ymark, bar_end, ymark + 6), radius=3, fill=TRACK_BG)
    progress_x = max(xmark + 6, xmark + (bar_end - xmark) * min(1.0, time_s / max(duration, 1e-6)))
    draw.rounded_rectangle((xmark, ymark, progress_x, ymark + 6), radius=3, fill=ACCENT_TEAL)
    draw.text((xmark, ymark + 14), f"Motion time {time_s:04.2f} s   ·   ½ speed   ·   8× MSAA Light Studio", font=font(14), fill=INK_SECONDARY)

    # Right column: Right & Left 3D shoe close-ups
    rx = 846
    for col, name in enumerate(("Right shoe", "Left shoe")):
        _draw_shoe_card(canvas, (rx, 92 + 264 * col), name, closeups[col], states[col][2], float(force[col]))

    # Colorbar card
    cy = 620
    draw.rounded_rectangle((rx, cy, rx + 412, cy + 78), radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((rx + 14, cy + 10), "Midsole compression", font=font(14, True), fill=INK_PRIMARY)
    draw.text((rx + 398, cy + 12), "Light foam → peak load", font=font(12), fill=INK_MUTED, anchor="ra")
    ramp_w = 384
    ramp = compression_rgb(np.linspace(0.0, COMPRESSION_MAX_MM / 1000.0, ramp_w), max_mm=COMPRESSION_MAX_MM)
    ramp_img = Image.fromarray(np.repeat(ramp[None], 12, axis=0))
    _paste_rounded(canvas, ramp_img, (rx + 14, cy + 34), radius=4)
    for value in (0, 6, 12, 18, 24):
        xx = rx + 14 + (ramp_w - 1) * value / COMPRESSION_MAX_MM
        draw.line((xx, cy + 48, xx, cy + 53), fill=INK_MUTED)
        label = f"{value} mm" + ("+" if value == int(COMPRESSION_MAX_MM) else "")
        anchor = "lt" if value == 0 else ("rt" if value == int(COMPRESSION_MAX_MM) else "mt")
        draw.text((xx, cy + 55), label, anchor=anchor, font=font(12), fill=INK_SECONDARY)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DATA / "calibrated_motion_video")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing output video if present")
    ap.add_argument("--shoe-style", choices=("columns", "mesh"), default="columns", help="thin column filaments or smooth mesh")
    ap.add_argument("--no-upper", action="store_true", help="hide translucent shoe upper meshes")
    ap.add_argument("--no-grf", action="store_true", help="hide 3D GRF arrows in shoe close-ups")
    ap.add_argument("--show-skin", action="store_true", help="show translucent collision skin capsules")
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
    output = out / ("preview_v3.mp4" if args.preview else "calibrated_motions.mp4")
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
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
            "18",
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
            renderer = StudioRenderer(
                mount,
                shoe_style=args.shoe_style,
                show_upper=not args.no_upper,
                show_skin=args.show_skin,
                show_grf=not args.no_grf,
            )
            try:
                for j, ((trial, role), path, (clock, qpos, poses, _)) in enumerate(zip(names, paths, motions, strict=True)):
                    label = f"{Path(trial).name} · {role}"
                    comp_range = [float((1000 * bed["states"][:, j, 2]).max()) for bed in replay]
                    active = [int(np.count_nonzero(bed["force"][:, j] > 50)) for bed in replay]
                    if not np.isfinite(comp_range).all() or min(comp_range) <= 0 or min(active) <= 0:
                        raise RuntimeError(f"{label}: both shoes must show finite compression under load")
                    peak_frames = {int(np.argmax(bed["force"][:, j])) for bed in replay}
                    preview_frames = {0, 10, 26, 42} | peak_frames
                    start_frame = frames_written
                    for i in range(n):
                        state = [bed["states"][i, j] for bed in replay]
                        force = [bed["force"][i, j] for bed in replay]
                        body, closeups = renderer.render_views(qpos[i * STRIDE], state, force)
                        result = compose(body, closeups, state, force, shoe_name, label, clock[i * STRIDE], clock[-1])
                        proc.stdin.write(np.asarray(result).tobytes())
                        if args.preview and i in preview_frames:
                            result.save(out / f"preview_v3_{i:02d}.png")
                        frames_written += 1
                    sources = (path, summary, *(bed["asset_path"] for bed in replay))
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
                renderer.close()
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise RuntimeError(f"ffmpeg exited with status {code}")
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "video": str(output),
                "mode": "prescribed calibrated kinematics with 3D Light Studio Digital Shoe deformation",
                "physics_dt_s": DT,
                "source_sampling_fps": MOTION_FPS,
                "video_fps": VIDEO_FPS,
                "video_frames": frames_written,
                "colorbar_max_mm": COMPRESSION_MAX_MM,
                "chapters": delivered,
            },
            indent=2,
        )
        + "\n"
    )
    print(output, f"{frames_written / VIDEO_FPS:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()

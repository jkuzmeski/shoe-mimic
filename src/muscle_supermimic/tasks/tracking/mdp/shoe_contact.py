"""Use the Digital Shoe column beds as MuJoCo-Warp foot contact."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from muscle_supermimic.assets.robots import mshuman700


@dataclass(kw_only=True)
class ShoeContactCfg:
    right_artifact: str = ""
    left_artifact: str = ""
    right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_pitch_deg: float = 0.0
    left_pitch_deg: float = 0.0
    friction: float = 0.8


def load_foot_shoe(path, side: str):
    try:
        from digital_shoe.artifact import load_artifact
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the sibling checkout with uv pip install --no-deps -e ../digital-shoe") from error

    shoe = load_artifact(path)
    if shoe.raw["coordinate_system"].get("x_axis") != "heel_to_toe_verified_for_this_asset":
        raise ValueError(f"{shoe.shoe_id}: shoe axes must be +X heel to toe and +Z up")
    if not shoe.shoe_id.endswith("_right" if side == "r" else "_left"):
        raise ValueError(f"{shoe.shoe_id}: artifact does not declare the matching shoe side")
    return shoe


def mounted_anchors(
    shoe, side: str, correction_m: tuple[float, float, float], pitch_deg: float = 0.0
) -> np.ndarray:
    """Register heel and forefoot from the neutral model to the shoe's bonded footprint.

    The shoe axes follow the neutral model's world axes. Place the posterior
    bonded column tops against the anatomical heel capsule's plantar surface.
    Positive pitch lifts the toe about the heel body origin. Offsets are applied
    afterward in neutral +X forward, +Y left, +Z up axes.
    """
    m = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    foot = m.body(f"calcn_{side}").id
    heel = m.geom(f"calcn_skin_1_{side}").id
    toe = m.geom(f"toes_skin_2_{side}").id
    bed = shoe.column_bed
    bonded = bed.anchor_bottom_m[bed.top_bonded]
    if not len(bonded):
        raise ValueError(f"{shoe.shoe_id}: shoe requires a bonded footprint")
    heel_rows = bonded[:, 0] <= np.quantile(bonded[:, 0], 0.25)
    insole_z = np.median(bonded[heel_rows, 2] + bed.rest_length_m[bed.top_bonded][heel_rows])
    # Match the heel-to-forefoot midpoint in x and heel centroid in y.
    x = (d.geom_xpos[heel, 0] + d.geom_xpos[toe, 0] - bonded[:, 0].min() - bonded[:, 0].max()) / 2.0
    y = d.geom_xpos[heel, 1] - np.median(bonded[heel_rows, 1])
    heel_depth = m.geom_size[heel, 0] + m.geom_size[heel, 1] * abs(d.geom_xmat[heel, 8])
    z = d.geom_xpos[heel, 2] - heel_depth - insole_z
    translation = np.array([x, y, z]) - d.xpos[foot]
    angle = np.deg2rad(pitch_deg)
    s, c = np.sin(angle), np.cos(angle)
    pitch = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return ((bed.anchor_bottom_m + translation) @ pitch + correction_m) @ d.xmat[foot].reshape(3, 3)


@wp.kernel
def _read_carrier(
    body: int,
    root: int,
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    xipos: wp.array2d[wp.vec3],
    subtree_com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
):
    world = wp.tid()
    # MuJoCo stores wxyz and angular:linear, with linear velocity referenced
    # to the root subtree COM. Digital Shoe takes xyzw and linear:angular at
    # the carrier body's own COM.
    q = xquat[world, body]
    vel = cvel[world, body]
    omega = wp.spatial_top(vel)
    linear = wp.spatial_bottom(vel) + wp.cross(omega, xipos[world, body] - subtree_com[world, root])
    pose[world] = wp.transform(xpos[world, body], wp.quat(q[1], q[2], q[3], q[0]))
    twist[world] = wp.spatial_vector(linear, omega)


@wp.kernel
def _write_wrench(
    body: int,
    wrench: wp.array[wp.spatial_vector],
    applied: wp.array2d[wp.spatial_vector],
):
    world = wp.tid()
    # Both runtimes use world force:torque about the body's own COM.
    applied[world, body] = wrench[world]


class ShoeContact:
    def __init__(self, cfg: ShoeContactCfg, env, robot):
        try:
            from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, ColumnBed
            from digital_shoe.runtime import FoundationConfig
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the sibling checkout with uv pip install --no-deps -e ../digital-shoe") from error
        right = cfg.right_artifact or os.environ.get("SHOEMIMIC_RIGHT_SHOE")
        left = cfg.left_artifact or os.environ.get("SHOEMIMIC_LEFT_SHOE")
        if not right or not left:
            raise ValueError("Set both Digital Shoe artifact paths or use SHOEMIMIC_RIGHT_SHOE and SHOEMIMIC_LEFT_SHOE")
        values = (cfg.friction, cfg.right_pitch_deg, cfg.left_pitch_deg, *cfg.right_offset_m, *cfg.left_offset_m)
        if not np.isfinite(values).all() or cfg.friction < 0:
            raise ValueError("Shoe mount values must be finite and friction must be finite and nonnegative")
        if env.physics_dt > 0.0005:
            raise ValueError("Digital Shoe requires a physics timestep at or below 0.5 ms")
        self.sim = env.sim
        device = self.sim.wp_device
        if not device.is_cuda:
            raise ValueError("Digital Shoe contact requires CUDA")
        terrain = env.cfg.scene.terrain
        if terrain is None or terrain.terrain_type != "plane" or torch.any(env.scene.env_origins[:, 2] != 0):
            raise ValueError("Digital Shoe requires a flat ground plane at z=0")
        self.nworld = env.num_envs
        self.root = robot.indexing.root_body_id
        self.feet = []
        self.reset_mask = torch.zeros(self.nworld, dtype=torch.bool, device=env.device)
        self.reset_mask_wp = wp.from_torch(self.reset_mask, dtype=wp.bool)
        self.touch = torch.zeros((self.nworld, 4), device=env.device)
        self.applied_wrenches = wp.to_torch(self.sim.wp_data.xfrc_applied)
        for side, path, offset, pitch in (
            ("r", right, cfg.right_offset_m, cfg.right_pitch_deg),
            ("l", left, cfg.left_offset_m, cfg.left_pitch_deg),
        ):
            shoe = load_foot_shoe(path, side)
            body = int(robot.indexing.body_ids[robot.body_names.index(f"calcn_{side}")])
            geometry = shoe.column_bed
            com_local = np.broadcast_to(self.sim.mj_model.body_ipos[body], (self.nworld, 3)).copy()
            bed = ColumnBed(
                mounted_anchors(shoe, side, offset, pitch),
                geometry.rest_length_m,
                geometry.area_m2,
                geometry.neighbors,
                geometry.spacing_m,
                np.where(geometry.top_bonded, TOP_BONDED, TOP_FREE),
                shoe.material,
                FoundationConfig(ground_height_m=0.0, mu=cfg.friction, bristle_damping_time_s=4 * env.physics_dt),
                np.arange(self.nworld, dtype=np.int32),
                wp.array(com_local, dtype=wp.vec3, device=device),
                device=device,
            )
            bed.set_timesteps(env.physics_dt)
            carrier = SimpleNamespace(
                body_q=wp.zeros(self.nworld, dtype=wp.transform, device=device),
                body_qd=wp.zeros(self.nworld, dtype=wp.spatial_vector, device=device),
                body_f=wp.zeros(self.nworld, dtype=wp.spatial_vector, device=device),
            )
            self.feet.append((body, bed, carrier, wp.to_torch(bed.bed.normal_force)))

    def apply(self, *, scoped: bool = False) -> None:
        m, d = self.sim.wp_model, self.sim.wp_data
        device = self.sim.wp_device
        # The collector already shares its Warp stream with Torch during CUDA capture.
        stream_scope = (
            nullcontext() if scoped else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.touch.device)))
        )
        # MuJoCo-Warp's derived pose/twist can be one physics step behind qpos/qvel.
        with stream_scope:
            mjwarp.kinematics(m, d)
            mjwarp.com_pos(m, d)
            mjwarp.com_vel(m, d)
            for i, (body, bed, carrier, normal) in enumerate(self.feet):
                wp.launch(
                    _read_carrier,
                    self.nworld,
                    inputs=[
                        body,
                        self.root,
                        d.xpos,
                        d.xquat,
                        d.xipos,
                        d.subtree_com,
                        d.cvel,
                        carrier.body_q,
                        carrier.body_qd,
                    ],
                    device=device,
                )
                bed.apply(carrier)
                wp.launch(_write_wrench, self.nworld, inputs=[body, carrier.body_f, d.xfrc_applied], device=device)
                self.touch[:, 2 * i].copy_(normal)

    def reset(self, ids: torch.Tensor, *, masked: bool = False) -> None:
        if masked:
            self.reset_mask.copy_(ids)
        else:
            self.reset_mask.fill_(False)
            self.reset_mask[ids] = True
        stream_scope = (
            nullcontext() if masked else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.touch.device)))
        )
        with stream_scope:
            for body, bed, _, _ in self.feet:
                bed.reset(self.reset_mask_wp)
                self.applied_wrenches[:, body].masked_fill_(self.reset_mask[:, None], 0.0)
        self.touch.masked_fill_(self.reset_mask[:, None], 0.0)

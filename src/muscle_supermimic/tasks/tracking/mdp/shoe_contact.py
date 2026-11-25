"""Use the Digital Shoe column beds as MuJoCo-Warp foot contact."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics
from muscle_supermimic.utils.rotations import mat_to_quat, mm3, mv3, so3_exp, yaw_mat


@dataclass(kw_only=True)
class ShoeContactCfg:
    right_artifact: str = ""
    left_artifact: str = ""
    right_plantar_contact: str = ""
    left_plantar_contact: str = ""
    right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_pitch_deg: float = 0.0
    left_pitch_deg: float = 0.0
    right_roll_deg: float = 0.0
    left_roll_deg: float = 0.0
    right_yaw_deg: float = 0.0
    left_yaw_deg: float = 0.0
    friction: float = 0.8
    normal_damping: float = 0.0
    bristle_shear_fraction: float = 1.0
    bristle_damping_time_s: float | None = None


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


def load_plantar_contact(path, shoe, mount):
    """Read signed column stops and connection modes for a frozen mount."""
    from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, TOP_PRESSED

    if not path:
        return np.where(shoe.column_bed.top_bonded, TOP_BONDED, TOP_FREE), None
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["mount"], mount):
            raise ValueError(f"{path}: plantar contact belongs to a different shoe mount")
        connection, gap = archive["connection"], archive["top_gap_m"]
    n = len(shoe.column_bed.area_m2)
    if connection.shape != (n,) or gap.shape != (n,) or not np.isfinite(gap).all():
        raise ValueError(f"{path}: expected one finite gap and connection per column")
    if not np.isin(connection, (TOP_BONDED, TOP_FREE, TOP_PRESSED)).all():
        raise ValueError(f"{path}: invalid plantar connection mode")
    return connection, gap


def mount_rotation(pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Column-vector rotation about neutral X, -Y (toe up), then Z."""
    angles = np.deg2rad((roll_deg, pitch_deg, yaw_deg))
    sr, sp, sy = np.sin(angles)
    cr, cp, cy = np.cos(angles)
    roll = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    pitch = np.array([[cp, 0., -sp], [0., 1., 0.], [sp, 0., cp]])
    yaw = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    return yaw @ pitch @ roll


def mounted_anchors(
    shoe, side: str, correction_m: tuple[float, float, float],
    pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0,
    *, model: mujoco.MjModel | None = None,
) -> np.ndarray:
    """Register heel and forefoot from the neutral model to the shoe's bonded footprint.

    The shoe axes follow the neutral model's world axes. Place the posterior
    bonded column tops against the anatomical heel capsule's plantar surface.
    Rotate about the heel body origin, then translate in the neutral +X
    forward, +Y left, +Z up axes.
    """
    m = model if model is not None else mshuman700.compiled_model(locomotion=True)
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
    rotation = mount_rotation(pitch_deg, roll_deg, yaw_deg)
    return ((bed.anchor_bottom_m + translation) @ rotation.T + correction_m) @ d.xmat[foot].reshape(3, 3)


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


def _sole_probes(anchors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Four lowest sole anchors spanning the masked region's x quartiles (shape (4, 3))."""
    pts = anchors[mask]
    edges = np.quantile(pts[:, 0], np.linspace(0.0, 1.0, 5))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        band = pts[(pts[:, 0] >= lo - 1.0e-6) & (pts[:, 0] <= hi + 1.0e-6)]
        if len(band) == 0:
            band = pts
        out.append(band[int(np.argmin(band[:, 2]))])
    return np.asarray(out, dtype=np.float32)


class ShoeContact:
    def __init__(self, cfg: ShoeContactCfg, env, robot, *, model: mujoco.MjModel | None = None):
        try:
            from digital_shoe.column_bed import ColumnBed
            from digital_shoe.runtime import FoundationConfig
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the sibling checkout with uv pip install --no-deps -e ../digital-shoe") from error
        right = cfg.right_artifact or os.environ.get("SHOEMIMIC_RIGHT_SHOE")
        left = cfg.left_artifact or os.environ.get("SHOEMIMIC_LEFT_SHOE")
        if not right or not left:
            raise ValueError("Set both Digital Shoe artifact paths or use SHOEMIMIC_RIGHT_SHOE and SHOEMIMIC_LEFT_SHOE")
        values = (cfg.friction, cfg.right_pitch_deg, cfg.left_pitch_deg, cfg.right_roll_deg, cfg.left_roll_deg,
                  cfg.right_yaw_deg, cfg.left_yaw_deg, *cfg.right_offset_m, *cfg.left_offset_m)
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
        self.dt = env.physics_dt
        self.step_dt = float(env.step_dt)
        self.root = robot.indexing.root_body_id
        self.feet = []
        self.reset_mask = torch.zeros(self.nworld, dtype=torch.bool, device=env.device)
        self.reset_mask_wp = wp.from_torch(self.reset_mask, dtype=wp.bool)
        self.touch = torch.zeros((self.nworld, 4), device=env.device)
        self.impulse = torch.zeros((self.nworld, 2, 3), device=env.device)
        self.heel_forefoot = torch.zeros((self.nworld, 4), device=env.device)
        self.applied_wrenches = wp.to_torch(self.sim.wp_data.xfrc_applied)
        self._body_f, self._reaction, self._fore_mask = [], [], []
        probes = []
        for side, path, offset, angles, plantar in (
            ("r", right, cfg.right_offset_m, (cfg.right_pitch_deg, cfg.right_roll_deg, cfg.right_yaw_deg), cfg.right_plantar_contact),
            ("l", left, cfg.left_offset_m, (cfg.left_pitch_deg, cfg.left_roll_deg, cfg.left_yaw_deg), cfg.left_plantar_contact),
        ):
            shoe = load_foot_shoe(path, side)
            body = int(robot.indexing.body_ids[robot.body_names.index(f"calcn_{side}")])
            geometry = shoe.column_bed
            anchors = mounted_anchors(shoe, side, offset, *angles, model=model)
            connection, gap = load_plantar_contact(plantar, shoe, (*offset, *angles))
            bonded = anchors[geometry.top_bonded]
            x_split = float(0.5 * (bonded[:, 0].min() + bonded[:, 0].max()))
            fore_mask = anchors[:, 0] >= x_split
            probes.append(np.stack((_sole_probes(anchors, ~fore_mask), _sole_probes(anchors, fore_mask))))
            com_local = np.broadcast_to(self.sim.mj_model.body_ipos[body], (self.nworld, 3)).copy()
            damping_time_s = 4 * env.physics_dt if cfg.bristle_damping_time_s is None else cfg.bristle_damping_time_s
            bed = ColumnBed(
                anchors,
                geometry.rest_length_m,
                geometry.area_m2,
                geometry.neighbors,
                geometry.spacing_m,
                connection,
                shoe.material,
                FoundationConfig(
                    ground_height_m=0.0,
                    mu=cfg.friction,
                    normal_damping=cfg.normal_damping,
                    bristle_shear_fraction=cfg.bristle_shear_fraction,
                    bristle_damping_time_s=damping_time_s,
                ),
                np.arange(self.nworld, dtype=np.int32),
                wp.array(com_local, dtype=wp.vec3, device=device),
                top_gap_m=gap,
                device=device,
            )
            bed.set_timesteps(env.physics_dt)
            carrier = SimpleNamespace(
                body_q=wp.zeros(self.nworld, dtype=wp.transform, device=device),
                body_qd=wp.zeros(self.nworld, dtype=wp.spatial_vector, device=device),
                body_f=wp.zeros(self.nworld, dtype=wp.spatial_vector, device=device),
            )
            self.feet.append((body, bed, carrier, wp.to_torch(bed.bed.normal_force)))
            self._body_f.append(wp.to_torch(carrier.body_f))
            self._reaction.append(wp.to_torch(bed.bed.reaction).view(self.nworld, -1))
            self._fore_mask.append(torch.as_tensor(fore_mask, dtype=torch.float32, device=env.device).unsqueeze(-1))
        self.sole_probes = torch.as_tensor(np.stack(probes), dtype=torch.float32, device=env.device)

    def begin_step(self) -> None:
        self.impulse.zero_()

    def heading_contact_targets(self, root_R: torch.Tensor) -> torch.Tensor:
        """[R_Jx, R_Jy, R_Jz, L_Jx, L_Jy, L_Jz, R_heel, R_fore, L_heel, L_fore] in the pelvis heading frame."""
        to_heading = yaw_mat(root_R).transpose(-1, -2)[:, None]
        imp_h = mv3(to_heading, self.impulse).flatten(1)
        return torch.cat((imp_h, self.heel_forefoot), dim=-1)

    def step_force_xyz(self) -> torch.Tensor:
        """Mean world 3D ground reaction force [N] over the control step, shape (nworld, 2, 3)."""
        return self.impulse / self.step_dt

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
                self.impulse[:, i].add_(self._body_f[i][:, :3], alpha=self.dt)
                fore = (self._reaction[i] @ self._fore_mask[i]).squeeze(-1)
                self.heel_forefoot[:, 2 * i].copy_(normal - fore)
                self.heel_forefoot[:, 2 * i + 1].copy_(fore)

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
        self.impulse.masked_fill_(self.reset_mask[:, None, None], 0.0)
        self.heel_forefoot.masked_fill_(self.reset_mask[:, None], 0.0)


class WorldModelShoeContact:
    """Read replay snapshots from the simulator and advance independent beds in imagination."""

    def __init__(self, contact: ShoeContact, kin, step_dt: float, *, impulse_substeps: int = 0):
        try:
            from digital_shoe import differentiable, torch_contact
        except ImportError as error:
            raise RuntimeError("Differentiable contact requires the updated sibling Digital Shoe checkout") from error

        # mjlab disables Warp adjoints by default. Opt in only for the contact modules.
        for module in (differentiable, torch_contact):
            wp.set_module_options({"enable_backward": True}, module=module)
        self.kin = kin
        self.substeps = impulse_substeps or 1
        self.dt = step_dt / self.substeps
        self.dynamics = ShoeImpulseDynamics(kin.info.m, kin.device) if impulse_substeps else None
        self.state_type = differentiable.ContactState
        self.bed_type = differentiable.DifferentiableColumnBed
        self.step_contact = torch_contact.step
        self.live = tuple(bed for _, bed, _, _ in contact.feet)
        self.foot_idx = tuple(kin.body_names.index(name) for name in ("calcn_r", "calcn_l"))
        model = contact.sim.mj_model
        self.com = tuple(model.body_ipos[body].astype(np.float32) for body, _, _, _ in contact.feet)
        self.com_t = torch.as_tensor(np.stack(self.com), device=contact.touch.device)
        self.counts = tuple(runtime.column_count for runtime in self.live)
        self.state_dim = 8 * sum(self.counts)
        self.live_state = []
        for runtime, count in zip(self.live, self.counts, strict=True):
            bed = runtime.bed
            fields = (bed.top, bed.bottom, bed.q_state, bed.peq_prev, bed.slider_state, bed.strain_prev, bed.deflection)
            self.live_state.append(tuple(wp.to_torch(field).view(contact.nworld, count, -1) for field in fields))
        self.batches = {}

    def snapshot(self):
        """Pack the current column ends, material memory and friction deflection for replay."""
        return torch.cat([torch.cat(fields, dim=-1).flatten(1) for fields in self.live_state], dim=-1)

    def contact_step(self, S, state):
        """Advance the shoes and return the two wrenches about the foot COMs in world coordinates."""
        batch = S[0].shape[0]
        if batch not in self.batches:
            beds = []
            for runtime, com in zip(self.live, self.com, strict=True):
                bed = replace(runtime, carrier=np.arange(batch, dtype=np.int32), body_com=wp.array(
                    np.broadcast_to(com, (batch, 3)).copy(), dtype=wp.vec3, device=runtime.device,
                ))
                bed.set_timesteps(self.dt)
                beds.append(self.bed_type(bed))
            self.batches[batch] = tuple(beds)

        p, R, v, w = self.kin.forward(*S[:6], all_bodies=True)
        wrenches, next_state = [], []
        chunks = state.split(tuple(8 * n for n in self.counts), dim=-1)
        for i, (idx, bed, chunk) in enumerate(zip(self.foot_idx, self.batches[batch], chunks, strict=True)):
            previous = self.state_type(*chunk.reshape(batch, self.counts[i], 8).split((2, 4, 2), dim=-1))
            rotation, angular = R[:, idx], w[:, idx]
            linear = v[:, idx] + torch.cross(angular, mv3(rotation, self.com_t[i]), dim=-1)
            quat = mat_to_quat(rotation)
            pose = torch.cat((p[:, idx], quat[:, 1:], quat[:, :1]), dim=-1)
            twist = torch.cat((linear, angular), dim=-1)
            result = self.step_contact(bed, pose, twist, previous)
            wrenches.append(result.wrench)
            memory = result.state
            next_state.append(torch.cat((memory.ends, memory.material, memory.bristle), dim=-1).flatten(1))
        return torch.stack(wrenches, dim=1), torch.cat(next_state, dim=-1)

    def features(self, S, wrenches: torch.Tensor) -> torch.Tensor:
        """World-frame shoe wrenches ``(B, 2, 6)`` -> heading-frame normalized features ``(B, 12)``."""
        to_heading = yaw_mat(S[1]).transpose(-1, -2)[:, None]
        force, moment = wrenches.split(3, dim=-1)
        return torch.cat((mv3(to_heading, force) / 1000.0, mv3(to_heading, moment) / 100.0), dim=-1).flatten(1)

    def __call__(self, S, state):
        wrenches, state = self.contact_step(S, state)
        return self.features(S, wrenches), state

    def advance_impulse(self, S, free, state, *, return_grf: bool = False):
        """Integrate contact on the predicted free trajectory, with the mass matrix and Jacobians frozen for one control step."""
        assert self.dynamics is not None
        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = free
        free_increment = torch.cat((v1 - v, w1 - w, qd1 - qd), -1) / self.substeps
        vel_sizes = (3, 3, q.shape[-1])
        av, aw, aq = free_increment.split(vel_sizes, dim=-1)
        mobility = self.dynamics.mobility(R, q)
        free_R = R
        delta_u = torch.zeros_like(free_increment)
        dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
        delta_p, delta_q = torch.zeros_like(p), torch.zeros_like(q)
        grf_sum = p.new_zeros(p.shape[0], 2, 3) if return_grf else None
        for _ in range(self.substeps):
            wrench, state = self.contact_step((p + delta_p, R, v + dv, w + dw, q + delta_q, qd + dqd), state)
            if grf_sum is not None:
                grf_sum = grf_sum + wrench[..., :3]
            delta_u = delta_u + self.dt * (mobility @ wrench.flatten(1).unsqueeze(-1)).squeeze(-1)
            dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
            v, w, qd = v + av, w + aw, qd + aq
            p, q = p + self.dt * v, q + self.dt * qd
            delta_p, delta_q = delta_p + self.dt * dv, delta_q + self.dt * dqd
            R = mm3(so3_exp(self.dt * (w + dw)), R)
            free_R = mm3(so3_exp(self.dt * w), free_R)
        rotation = mm3(mm3(R, free_R.transpose(-1, -2)), R1)
        out = (p1 + delta_p, rotation, v1 + dv, w1 + dw, q1 + delta_q, qd1 + dqd)
        return (out, state, grf_sum / self.substeps) if return_grf else (out, state)

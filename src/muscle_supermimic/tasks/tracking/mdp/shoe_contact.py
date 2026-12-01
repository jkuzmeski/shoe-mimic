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
            from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, ColumnBed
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
        self.wrench_impulse = torch.zeros((self.nworld, 2, 6), device=env.device)
        self.impulse = self.wrench_impulse[..., :3]
        self.heel_forefoot = torch.zeros((self.nworld, 4), device=env.device)
        self.applied_wrenches = wp.to_torch(self.sim.wp_data.xfrc_applied)
        self._body_f, self._reaction, self._fore_mask = [], [], []
        probes, coms = [], []
        for side, path, offset, angles in (
            ("r", right, cfg.right_offset_m, (cfg.right_pitch_deg, cfg.right_roll_deg, cfg.right_yaw_deg)),
            ("l", left, cfg.left_offset_m, (cfg.left_pitch_deg, cfg.left_roll_deg, cfg.left_yaw_deg)),
        ):
            shoe = load_foot_shoe(path, side)
            body = int(robot.indexing.body_ids[robot.body_names.index(f"calcn_{side}")])
            geometry = shoe.column_bed
            anchors = mounted_anchors(shoe, side, offset, *angles, model=model)
            connection = np.where(geometry.top_bonded, TOP_BONDED, TOP_FREE)
            bonded = anchors[geometry.top_bonded]
            x_split = float(0.5 * (bonded[:, 0].min() + bonded[:, 0].max()))
            fore_mask = anchors[:, 0] >= x_split
            probes.append(np.stack((_sole_probes(anchors, ~fore_mask), _sole_probes(anchors, fore_mask))))
            com_local = np.broadcast_to(self.sim.mj_model.body_ipos[body], (self.nworld, 3)).copy()
            coms.append(self.sim.mj_model.body_ipos[body].astype(np.float32))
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
        self._com = np.stack(coms).astype(np.float32)

    def shoe_prior_data(self) -> tuple[torch.Tensor, ...]:
        """Static mounted shoe column geometry and Hyperfoam parameters for the learned world-model contact head."""
        from digital_shoe.column_bed import TOP_BONDED

        dev = self.touch.device
        max_cols = max(bed.column_count for _, bed, _, _ in self.feet)
        anchors = torch.zeros((2, max_cols, 3), dtype=torch.float32, device=dev)
        rest = torch.ones((2, max_cols), dtype=torch.float32, device=dev)
        area = torch.zeros((2, max_cols), dtype=torch.float32, device=dev)
        fore = torch.zeros((2, max_cols), dtype=torch.float32, device=dev)
        ground_h = torch.zeros((2,), dtype=torch.float32, device=dev)
        params = torch.zeros((2, 9), dtype=torch.float32, device=dev)
        param_keys = ("g_eq", "alpha", "g_eq2", "alpha2", "beta", "one_minus_two_poisson",
                      "stretch_floor", "onset_stretch", "onset_pressure")
        for i, (_, bed, _, _) in enumerate(self.feet):
            c = bed.column_count
            anchors[i, :c] = torch.as_tensor(bed.anchor_local, dtype=torch.float32, device=dev)
            rest[i, :c] = torch.as_tensor(bed.rest_len, dtype=torch.float32, device=dev)
            raw_area = np.broadcast_to(np.asarray(bed.area, np.float32), (c,))
            bonded = np.asarray(bed.connection, np.int32) == TOP_BONDED
            area[i, :c] = torch.as_tensor(np.where(bonded, raw_area, 0.0).astype(np.float32), device=dev)
            fore[i, :c] = self._fore_mask[i].squeeze(-1)
            ground_h[i] = float(bed.config.ground_height_m)
            p0 = bed.bed.params.numpy()[0]
            params[i] = torch.tensor([float(p0[k]) for k in param_keys], dtype=torch.float32, device=dev)
        com = torch.as_tensor(self._com, dtype=torch.float32, device=dev)
        return (anchors, rest, area, fore, com, ground_h, params)

    def begin_step(self) -> None:
        self.wrench_impulse.zero_()

    def heading_contact_targets(self, root_R: torch.Tensor, include_moments: bool = False) -> torch.Tensor:
        """Heading-frame contact targets: 10D (linear impulses + heel/forefoot) or 16D (6D wrench impulses + heel/forefoot)."""
        to_heading = yaw_mat(root_R).transpose(-1, -2)[:, None]
        if include_moments:
            imp_h = mv3(to_heading[:, None], self.wrench_impulse.unflatten(-1, (2, 3))).flatten(1)
        else:
            imp_h = mv3(to_heading, self.impulse).flatten(1)
        return torch.cat((imp_h, self.heel_forefoot), dim=-1)

    def step_force_xyz(self) -> torch.Tensor:
        """Mean world 3D ground reaction force [N] over the control step, shape (nworld, 2, 3)."""
        return self.impulse / self.step_dt

    def apply(self, *, scoped: bool = False, sync_kinematics: bool = True) -> None:
        m, d = self.sim.wp_model, self.sim.wp_data
        device = self.sim.wp_device
        # The collector already shares its Warp stream with Torch during CUDA capture.
        stream_scope = (
            nullcontext() if scoped else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.touch.device)))
        )
        # step1() already populates xpos/xquat/xipos/subtree_com/cvel; callers outside step1/step2 sync first.
        with stream_scope:
            if sync_kinematics:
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
                self.wrench_impulse[:, i].add_(self._body_f[i], alpha=self.dt)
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
        self.wrench_impulse.masked_fill_(self.reset_mask[:, None, None], 0.0)
        self.heel_forefoot.masked_fill_(self.reset_mask[:, None], 0.0)


class WorldModelShoeContact:
    """Read replay snapshots from the simulator and advance independent beds in imagination."""

    def __init__(
        self,
        contact: ShoeContact,
        kin,
        step_dt: float,
        *,
        impulse_substeps: int = 0,
        ckpt_chunk: int = 0,
        diff_sweeps: int = 0,
        ckpt_contact: bool = False,
    ):
        try:
            from digital_shoe import differentiable, torch_contact
        except ImportError as error:
            raise RuntimeError("Differentiable contact requires the updated sibling Digital Shoe checkout") from error

        # mjlab disables Warp adjoints by default. Opt in only for the contact modules.
        for module in (differentiable, torch_contact):
            wp.set_module_options({"enable_backward": True}, module=module)
        self.kin = kin
        self.substeps = impulse_substeps or 1
        self.ckpt_chunk = max(0, int(ckpt_chunk))
        self.diff_sweeps = int(diff_sweeps) if diff_sweeps > 0 else None
        self.ckpt_contact = bool(ckpt_contact)
        self.dt = step_dt / self.substeps
        self.dynamics = ShoeImpulseDynamics(kin.info.m, kin.device) if impulse_substeps else None
        self.state_type = differentiable.ContactState
        self.bed_type = differentiable.DifferentiableColumnBed
        self.step_contact = torch_contact.step
        self.live = tuple(bed for _, bed, _, _ in contact.feet)
        self.foot_idx = tuple(kin.body_names.index(name) for name in ("calcn_r", "calcn_l"))
        tracked = [kin.body_names[i] for i in getattr(kin, "tracked_idx", ())]
        self.fk_foot_idx = (
            (tracked.index("calcn_r"), tracked.index("calcn_l"))
            if ("calcn_r" in tracked and "calcn_l" in tracked)
            else None
        )
        device = contact.touch.device
        self.anchors_t = tuple(
            torch.as_tensor(runtime.anchor_local, dtype=torch.float32, device=device) for runtime in self.live
        )
        self.ground_h = tuple(float(runtime.config.ground_height_m) for runtime in self.live)
        model = contact.sim.mj_model
        self.com = tuple(model.body_ipos[body].astype(np.float32) for body, _, _, _ in contact.feet)
        self.com_t = torch.as_tensor(np.stack(self.com), device=device)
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

    def _ensure_batch(self, batch: int):
        if batch not in self.batches:
            beds = []
            decays = []
            for runtime, com in zip(self.live, self.com, strict=True):
                bed = replace(runtime, carrier=np.arange(batch, dtype=np.int32), body_com=wp.array(
                    np.broadcast_to(com, (batch, 3)).copy(), dtype=wp.vec3, device=runtime.device,
                ))
                bed.set_timesteps(self.dt)
                diff_bed = self.bed_type(bed)
                tau_s = bed.bed.params.numpy()["tau_s"]
                decay = np.where(tau_s > 0.0, np.exp(-self.dt / np.maximum(tau_s, 1e-12)), 0.0).astype(np.float32)
                decays.append(torch.as_tensor(decay, device=self.com_t.device)[:, None, None])
                beds.append(diff_bed)
            self.batches[batch] = tuple(zip(beds, decays, strict=True))
        return self.batches[batch]

    def _solve_foot(self, i: int, bed, air_decay: torch.Tensor, pose: torch.Tensor, twist: torch.Tensor,
                    previous, min_z: torch.Tensor):
        batch = pose.shape[0]
        ends_p, mat_p, br_p = previous.ends, previous.material, previous.bristle
        active = (
            (min_z <= self.ground_h[i] + 1e-4)
            | (ends_p.abs().amax(dim=(-1, -2)) > 1e-6)
            | (br_p.abs().amax(dim=(-1, -2)) > 1e-6)
        )
        idx = active.nonzero(as_tuple=False).squeeze(-1)
        n_act = idx.numel()
        if n_act == batch:
            res = self.step_contact(bed, pose, twist, previous, diff_sweeps=self.diff_sweeps)
            mem = res.state
            return res.wrench, torch.cat((mem.ends, mem.material, mem.bristle), dim=-1).flatten(1)
        air_mat = torch.cat((
            mat_p[..., :1] * air_decay,
            mat_p.new_zeros(mat_p[..., 1:2].shape),
            mat_p[..., 2:3],
            mat_p.new_zeros(mat_p[..., 3:4].shape),
        ), dim=-1)
        air_state = torch.cat(
            (ends_p.new_zeros(ends_p.shape), air_mat, br_p.new_zeros(br_p.shape)), dim=-1
        ).flatten(1)
        if n_act == 0:
            return pose.new_zeros((batch, 6)), air_state
        sub_prev = self.state_type(ends_p[idx], mat_p[idx], br_p[idx])
        res = self.step_contact(
            bed, pose[idx], twist[idx], sub_prev, diff_sweeps=self.diff_sweeps, world_idx=idx.to(torch.int32)
        )
        mem = res.state
        sub_state = torch.cat((mem.ends, mem.material, mem.bristle), dim=-1).flatten(1)
        return pose.new_zeros((batch, 6)).index_copy(0, idx, res.wrench), air_state.index_copy(0, idx, sub_state)

    def _solve_from_poses(self, pose_0, twist_0, min_z_0, pose_1, twist_1, min_z_1, state):
        batch = pose_0.shape[0]
        batch_beds = self._ensure_batch(batch)
        chunks = state.split(tuple(8 * n for n in self.counts), dim=-1)
        poses = ((pose_0, twist_0, min_z_0), (pose_1, twist_1, min_z_1))
        wrenches, next_state = [], []
        for i, ((bed, air_decay), chunk, (pose, twist, min_z)) in enumerate(
            zip(batch_beds, chunks, poses, strict=True)
        ):
            previous = self.state_type(*chunk.reshape(batch, self.counts[i], 8).split((2, 4, 2), dim=-1))
            w_i, s_i = self._solve_foot(i, bed, air_decay, pose, twist, previous, min_z)
            wrenches.append(w_i)
            next_state.append(s_i)
        return torch.stack(wrenches, dim=1), torch.cat(next_state, dim=-1)

    def contact_step(self, S, state, fk=None):
        """Advance the shoes and return the two wrenches about the foot COMs in world coordinates."""
        if fk is not None and self.fk_foot_idx is not None:
            p, R, v, w = fk
            foot_idx = self.fk_foot_idx
        else:
            p, R, v, w = self.kin.forward(*S[:6], all_bodies=True)
            foot_idx = self.foot_idx
        feet_kin = []
        for i, idx in enumerate(foot_idx):
            rotation, angular = R[:, idx], w[:, idx]
            linear = v[:, idx] + torch.cross(angular, mv3(rotation, self.com_t[i]), dim=-1)
            quat = mat_to_quat(rotation)
            pose = torch.cat((p[:, idx], quat[:, 1:], quat[:, :1]), dim=-1)
            twist = torch.cat((linear, angular), dim=-1)
            min_z = p[:, idx, 2] + (rotation[:, 2, :] @ self.anchors_t[i].T).amin(dim=-1)
            feet_kin.extend((pose, twist, min_z))
        args = (*feet_kin, state)
        if self.ckpt_contact and torch.is_grad_enabled() and any(t.requires_grad for t in args):
            return torch.utils.checkpoint.checkpoint(self._solve_from_poses, *args, use_reentrant=True)
        return self._solve_from_poses(*args)

    def features(self, S, wrenches: torch.Tensor) -> torch.Tensor:
        """World-frame shoe wrenches ``(B, 2, 6)`` -> heading-frame normalized features ``(B, 12)``."""
        to_heading = yaw_mat(S[1]).transpose(-1, -2)[:, None]
        force, moment = wrenches.split(3, dim=-1)
        return torch.cat((mv3(to_heading, force) / 1000.0, mv3(to_heading, moment) / 100.0), dim=-1).flatten(1)

    def __call__(self, S, state):
        wrenches, state = self.contact_step(S, state)
        return self.features(S, wrenches), state

    def _advance_chunk(self, n_sub: int, return_grf: bool, mobility: torch.Tensor,
                       p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq):
        vel_sizes = (3, 3, q.shape[-1])
        grf = p.new_zeros(p.shape[0], 2, 3) if return_grf else p.new_zeros(())
        dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
        for _ in range(n_sub):
            wrench, state = self.contact_step((p + delta_p, R, v + dv, w + dw, q + delta_q, qd + dqd), state)
            if return_grf:
                grf = grf + wrench[..., :3]
            delta_u = delta_u + self.dt * (mobility @ wrench.flatten(1).unsqueeze(-1)).squeeze(-1)
            dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
            v, w, qd = v + av, w + aw, qd + aq
            p, q = p + self.dt * v, q + self.dt * qd
            delta_p, delta_q = delta_p + self.dt * dv, delta_q + self.dt * dqd
            R = mm3(so3_exp(self.dt * (w + dw)), R)
            free_R = mm3(so3_exp(self.dt * w), free_R)
        return p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf

    def advance_impulse(self, S, free, state, *, return_grf: bool = False):
        """Integrate contact on the predicted free trajectory, with the mass matrix and Jacobians frozen for one control step."""
        assert self.dynamics is not None
        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = free
        free_increment = torch.cat((v1 - v, w1 - w, qd1 - qd), -1) / self.substeps
        av, aw, aq = free_increment.split((3, 3, q.shape[-1]), dim=-1)
        mobility = self.dynamics.mobility(R, q)
        free_R = R
        delta_u = torch.zeros_like(free_increment)
        delta_p, delta_q = torch.zeros_like(p), torch.zeros_like(q)
        chunk_args = (mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq)
        if self.ckpt_chunk > 0 and torch.is_grad_enabled() and any(t.requires_grad for t in chunk_args):
            grf_sum = p.new_zeros(p.shape[0], 2, 3) if return_grf else None
            pos = 0
            while pos < self.substeps:
                n_sub = min(self.ckpt_chunk, self.substeps - pos)
                p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf_chunk = (
                    torch.utils.checkpoint.checkpoint(
                        lambda *args, _n=n_sub: self._advance_chunk(_n, return_grf, *args),
                        mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq,
                        use_reentrant=True,
                    )
                )
                if return_grf:
                    grf_sum = grf_sum + grf_chunk
                pos += n_sub
        else:
            p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf_sum = self._advance_chunk(
                self.substeps, return_grf, mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq
            )
        dv, dw, dqd = delta_u.split((3, 3, q.shape[-1]), dim=-1)
        rotation = mm3(mm3(R, free_R.transpose(-1, -2)), R1)
        out = (p1 + delta_p, rotation, v1 + dv, w1 + dw, q1 + delta_q, qd1 + dqd)
        return (out, state, grf_sum / self.substeps) if return_grf else (out, state)


@wp.func
def _ogden_p_and_dp(stretch: float, mu: float, a: float, beta: float, om2nu: float):
    """Return one Ogden-Hill equilibrium pressure term [Pa] and d(pressure)/d(stretch)."""
    if wp.abs(a) < 1.0e-3:
        ln_s = wp.log(stretch)
        fac = -beta * om2nu - 1.0
        p = 2.0 * mu / stretch * (fac * ln_s)
        dp_ds = (2.0 * mu / (stretch * stretch)) * fac * (1.0 - ln_s)
        return p, dp_ds
    ab = a * beta * om2nu
    s_ab = wp.pow(stretch, -ab)
    s_a = wp.pow(stretch, a)
    inv_as = 2.0 * mu / (a * stretch)
    p = inv_as * (s_ab - s_a)
    dp_ds = (inv_as / stretch) * (-(ab + 1.0) * s_ab - (a - 1.0) * s_a)
    return p, dp_ds


@wp.kernel
def _shoe_prior_fwd(
    Pf: wp.array2d[wp.vec3],
    Rf: wp.array2d[wp.mat33],
    Vf: wp.array2d[wp.vec3],
    Wf: wp.array2d[wp.vec3],
    H_t: wp.array[wp.mat33],
    anc: wp.array2d[wp.vec3],
    rest: wp.array2d[float],
    area: wp.array2d[float],
    fore: wp.array2d[float],
    com: wp.array[wp.vec3],
    ground_h: wp.array[float],
    params: wp.array2d[float],
    tot_area: wp.array[float],
    dt_half: float,
    solid_pa: float,
    B: int,
    C_cols: int,
    out: wp.array4d[float],
):
    tid = wp.tid()
    inst = tid // (B * 2)
    rem = tid - inst * (B * 2)
    bi = rem // 2
    f = rem - bi * 2
    t_off = float(inst) * dt_half

    pf_z = Pf[bi, f][2]
    rf = Rf[bi, f]
    vf_z = Vf[bi, f][2]
    wf = Wf[bi, f]
    ht = H_t[bi]
    com_w = rf * com[f]
    gh = ground_h[f]

    g_eq = params[f, 0]
    alpha = params[f, 1]
    g_eq2 = params[f, 2]
    alpha2 = params[f, 3]
    beta = params[f, 4]
    om2nu = params[f, 5]
    s_floor = params[f, 6]
    onset_s = params[f, 7]
    onset_p = params[f, 8]
    floor_cap = (onset_s > 0.0) and (onset_s < s_floor)

    fz_sum = float(0.0)
    ff_sum = float(0.0)
    mx_sum = float(0.0)
    my_sum = float(0.0)
    af_sum = float(0.0)
    ms_val = float(0.0)

    for c in range(C_cols):
        ar = area[f, c]
        if ar <= 0.0:
            continue
        off_w = rf * anc[f, c]
        vz = vf_z + wf[0] * off_w[1] - wf[1] * off_w[0]
        zc = pf_z + off_w[2] + t_off * vz
        pen = gh - zc
        if pen > 0.0:
            strain = pen / rest[f, c]
            if strain > ms_val:
                ms_val = strain
            af_sum = af_sum + ar
            stretch = wp.max(1.0 - strain, s_floor)
            p1, _ = _ogden_p_and_dp(stretch, g_eq, alpha, beta, om2nu)
            p2, _ = _ogden_p_and_dp(stretch, g_eq2, alpha2, beta, om2nu)
            p = p1 + p2
            if floor_cap:
                if strain > (1.0 - s_floor):
                    p = p + solid_pa * (strain - (1.0 - s_floor))
            elif (1.0 - strain) < onset_s:
                p = onset_p + solid_pa * (strain - (1.0 - onset_s))
            fn = p * ar
            fz_sum = fz_sum + fn
            ff_sum = ff_sum + fn * fore[f, c]
            arm = ht * (off_w - com_w)
            mx_sum = mx_sum + fn * arm[1]
            my_sum = my_sum - fn * arm[0]

    out[inst, bi, f, 0] = fz_sum * 1.0e-3
    out[inst, bi, f, 1] = (fz_sum - ff_sum) * 1.0e-3
    out[inst, bi, f, 2] = ff_sum * 1.0e-3
    out[inst, bi, f, 3] = mx_sum * 1.0e-2
    out[inst, bi, f, 4] = my_sum * 1.0e-2
    out[inst, bi, f, 5] = af_sum / tot_area[f]
    out[inst, bi, f, 6] = wp.min(ms_val, 1.5)


@wp.kernel
def _shoe_prior_bwd(
    Pf: wp.array2d[wp.vec3],
    Rf: wp.array2d[wp.mat33],
    Vf: wp.array2d[wp.vec3],
    Wf: wp.array2d[wp.vec3],
    H_t: wp.array[wp.mat33],
    anc: wp.array2d[wp.vec3],
    rest: wp.array2d[float],
    area: wp.array2d[float],
    fore: wp.array2d[float],
    com: wp.array[wp.vec3],
    ground_h: wp.array[float],
    params: wp.array2d[float],
    dt_half: float,
    solid_pa: float,
    B: int,
    C_cols: int,
    grad_out: wp.array4d[float],
    g_Pf: wp.array2d[wp.vec3],
    g_Rf: wp.array2d[wp.mat33],
    g_Vf: wp.array2d[wp.vec3],
    g_Wf: wp.array2d[wp.vec3],
    g_H_t: wp.array[wp.mat33],
):
    tid = wp.tid()
    inst = tid // (B * 2)
    rem = tid - inst * (B * 2)
    bi = rem // 2
    f = rem - bi * 2
    t_off = float(inst) * dt_half

    pf_z = Pf[bi, f][2]
    rf = Rf[bi, f]
    vf_z = Vf[bi, f][2]
    wf = Wf[bi, f]
    ht = H_t[bi]
    com_f = com[f]
    com_w = rf * com_f
    gh = ground_h[f]

    g_eq = params[f, 0]
    alpha = params[f, 1]
    g_eq2 = params[f, 2]
    alpha2 = params[f, 3]
    beta = params[f, 4]
    om2nu = params[f, 5]
    s_floor = params[f, 6]
    onset_s = params[f, 7]
    onset_p = params[f, 8]
    floor_cap = (onset_s > 0.0) and (onset_s < s_floor)

    g_fz = (grad_out[inst, bi, f, 0] + grad_out[inst, bi, f, 1]) * 1.0e-3
    g_ff = (grad_out[inst, bi, f, 2] - grad_out[inst, bi, f, 1]) * 1.0e-3
    g_mx = grad_out[inst, bi, f, 3] * 1.0e-2
    g_my = grad_out[inst, bi, f, 4] * 1.0e-2
    g_ms = grad_out[inst, bi, f, 6]

    ms_val = float(0.0)
    ms_col = int(-1)
    if g_ms != 0.0:
        for c in range(C_cols):
            if area[f, c] <= 0.0:
                continue
            off_w = rf * anc[f, c]
            vz = vf_z + wf[0] * off_w[1] - wf[1] * off_w[0]
            pen = gh - (pf_z + off_w[2] + t_off * vz)
            if pen > 0.0:
                st_c = pen / rest[f, c]
                if st_c > ms_val:
                    ms_val = st_c
                    ms_col = c

    acc_pfz = float(0.0)
    acc_vfz = float(0.0)
    acc_wfx = float(0.0)
    acc_wfy = float(0.0)
    acc_comw = wp.vec3(0.0, 0.0, 0.0)
    acc_rf = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    acc_ht = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ht_t = wp.transpose(ht)

    for c in range(C_cols):
        ar = area[f, c]
        if ar <= 0.0:
            continue
        anc_c = anc[f, c]
        off_w = rf * anc_c
        vz = vf_z + wf[0] * off_w[1] - wf[1] * off_w[0]
        zc = pf_z + off_w[2] + t_off * vz
        pen = gh - zc
        if pen > 0.0:
            rc = rest[f, c]
            strain = pen / rc
            stretch = wp.max(1.0 - strain, s_floor)
            p1, dp1 = _ogden_p_and_dp(stretch, g_eq, alpha, beta, om2nu)
            p2, dp2 = _ogden_p_and_dp(stretch, g_eq2, alpha2, beta, om2nu)
            p = p1 + p2
            dp_dstrain = -(dp1 + dp2) if (1.0 - strain > s_floor) else float(0.0)
            if floor_cap:
                if strain > (1.0 - s_floor):
                    p = p + solid_pa * (strain - (1.0 - s_floor))
                    dp_dstrain = dp_dstrain + solid_pa
            elif (1.0 - strain) < onset_s:
                p = onset_p + solid_pa * (strain - (1.0 - onset_s))
                dp_dstrain = solid_pa

            fn = p * ar
            d_rel = off_w - com_w
            arm = ht * d_rel
            g_fn = g_fz + g_ff * fore[f, c] + g_mx * arm[1] - g_my * arm[0]
            gz = -g_fn * (ar * dp_dstrain / rc)
            if c == ms_col and ms_val < 1.5:
                gz = gz - g_ms / rc

            acc_pfz = acc_pfz + gz
            acc_vfz = acc_vfz + t_off * gz
            acc_wfx = acc_wfx + t_off * off_w[1] * gz
            acc_wfy = acc_wfy - t_off * off_w[0] * gz

            g_arm = wp.vec3(-g_my * fn, g_mx * fn, 0.0)
            g_drel = ht_t * g_arm
            acc_comw = acc_comw - g_drel
            g_offw = g_drel + wp.vec3(-t_off * wf[1] * gz, t_off * wf[0] * gz, gz)
            acc_rf = acc_rf + wp.outer(g_offw, anc_c)
            acc_ht = acc_ht + wp.outer(g_arm, d_rel)

    acc_rf = acc_rf + wp.outer(acc_comw, com_f)
    wp.atomic_add(g_Pf, bi, f, wp.vec3(0.0, 0.0, acc_pfz))
    wp.atomic_add(g_Vf, bi, f, wp.vec3(0.0, 0.0, acc_vfz))
    wp.atomic_add(g_Wf, bi, f, wp.vec3(acc_wfx, acc_wfy, 0.0))
    wp.atomic_add(g_Rf, bi, f, acc_rf)
    wp.atomic_add(g_H_t, bi, acc_ht)


def _warp_stream(dev, torch_dev):
    """Return ``dev.stream`` if it already wraps ``torch.cuda.current_stream`` (e.g. inside Collector capture)."""
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@torch.library.custom_op("shoemimic::shoe_prior_fwd", mutates_args=())
def _shoe_prior_fwd_op(
    Pf: torch.Tensor, Rf: torch.Tensor, Vf: torch.Tensor, Wf: torch.Tensor, H_t: torch.Tensor,
    anc: torch.Tensor, rest: torch.Tensor, area: torch.Tensor, fore: torch.Tensor,
    com: torch.Tensor, ground_h: torch.Tensor, params: torch.Tensor, tot_area: torch.Tensor,
    dt_half: float, solid_pa: float,
) -> torch.Tensor:
    Pf_c, Rf_c, Vf_c, Wf_c, H_c = (x.float().contiguous() for x in (Pf, Rf, Vf, Wf, H_t))
    B, C_cols = Pf_c.shape[0], anc.shape[1]
    out = Pf_c.new_empty((2, B, 2, 7))
    dev = wp.device_from_torch(Pf_c.device)
    st = _warp_stream(dev, Pf_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _shoe_prior_fwd,
        dim=2 * B * 2,
        inputs=[
            wf(Pf_c, wp.vec3), wf(Rf_c, wp.mat33), wf(Vf_c, wp.vec3), wf(Wf_c, wp.vec3), wf(H_c, wp.mat33),
            wf(anc, wp.vec3), wf(rest, wp.float32), wf(area, wp.float32), wf(fore, wp.float32),
            wf(com, wp.vec3), wf(ground_h, wp.float32), wf(params, wp.float32), wf(tot_area, wp.float32),
            dt_half, solid_pa, B, C_cols, wf(out, wp.float32),
        ],
        stream=st,
        device=dev,
    )
    return out


@_shoe_prior_fwd_op.register_fake
def _(Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, tot_area, dt_half, solid_pa):
    return Pf.new_empty((2, Pf.shape[0], 2, 7), dtype=torch.float32)


@torch.library.custom_op("shoemimic::shoe_prior_bwd", mutates_args=())
def _shoe_prior_bwd_op(
    Pf: torch.Tensor, Rf: torch.Tensor, Vf: torch.Tensor, Wf: torch.Tensor, H_t: torch.Tensor,
    anc: torch.Tensor, rest: torch.Tensor, area: torch.Tensor, fore: torch.Tensor,
    com: torch.Tensor, ground_h: torch.Tensor, params: torch.Tensor,
    dt_half: float, solid_pa: float, grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Pf_c, Rf_c, Vf_c, Wf_c, H_c = (x.float().contiguous() for x in (Pf, Rf, Vf, Wf, H_t))
    B, C_cols = Pf_c.shape[0], anc.shape[1]
    go = grad_out.float().contiguous()
    g_Pf, g_Rf, g_Vf, g_Wf, g_Ht = (torch.zeros_like(x) for x in (Pf_c, Rf_c, Vf_c, Wf_c, H_c))
    dev = wp.device_from_torch(Pf_c.device)
    st = _warp_stream(dev, Pf_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _shoe_prior_bwd,
        dim=2 * B * 2,
        inputs=[
            wf(Pf_c, wp.vec3), wf(Rf_c, wp.mat33), wf(Vf_c, wp.vec3), wf(Wf_c, wp.vec3), wf(H_c, wp.mat33),
            wf(anc, wp.vec3), wf(rest, wp.float32), wf(area, wp.float32), wf(fore, wp.float32),
            wf(com, wp.vec3), wf(ground_h, wp.float32), wf(params, wp.float32),
            dt_half, solid_pa, B, C_cols, wf(go, wp.float32),
            wf(g_Pf, wp.vec3), wf(g_Rf, wp.mat33), wf(g_Vf, wp.vec3), wf(g_Wf, wp.vec3), wf(g_Ht, wp.mat33),
        ],
        stream=st,
        device=dev,
    )
    return g_Pf, g_Rf, g_Vf, g_Wf, g_Ht


@_shoe_prior_bwd_op.register_fake
def _(Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, dt_half, solid_pa, grad_out):
    return (
        Pf.new_empty(Pf.shape, dtype=torch.float32),
        Rf.new_empty(Rf.shape, dtype=torch.float32),
        Vf.new_empty(Vf.shape, dtype=torch.float32),
        Wf.new_empty(Wf.shape, dtype=torch.float32),
        H_t.new_empty(H_t.shape, dtype=torch.float32),
    )


def _shoe_prior_setup_context(ctx, inputs, output):
    Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, _tot_area, dt_half, solid_pa = inputs
    ctx.save_for_backward(Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params)
    ctx.meta = (float(dt_half), float(solid_pa))


def _shoe_prior_autograd(ctx, grad_out):
    Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params = ctx.saved_tensors
    dt_half, solid_pa = ctx.meta
    g_Pf, g_Rf, g_Vf, g_Wf, g_Ht = _shoe_prior_bwd_op(
        Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, dt_half, solid_pa, grad_out
    )
    return (g_Pf, g_Rf, g_Vf, g_Wf, g_Ht) + (None,) * 10


_shoe_prior_fwd_op.register_autograd(_shoe_prior_autograd, setup_context=_shoe_prior_setup_context)


_WP_READY = False


def shoe_prior_warp(Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, tot_area, dt_half: float, solid_pa: float) -> torch.Tensor:
    """Fused Warp kernel computing shape ``(2, B, 2, 7)`` analytical Hyperfoam footprint features on CUDA."""
    global _WP_READY
    if not _WP_READY:
        wp.init()
        _WP_READY = True
    return _shoe_prior_fwd_op(Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, tot_area, dt_half, solid_pa)

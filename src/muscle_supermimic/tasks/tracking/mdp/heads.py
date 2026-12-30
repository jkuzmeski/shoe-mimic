"""Analytic MDP heads shared by the simulator and the world model.

The MDP is MuscleMimic's: its observation (root height and orientation, every joint position and velocity,
muscle length / velocity / force / excitation / activation, foot touch, and the root-relative positions,
rotations and velocities of the mimic sites), its goal (a concise lookahead of 5 reference frames 0.2 s apart
and the motion phase), its ``MimicReward`` and its deviation terminations. Tracked bodies stand in for
MuscleMimic's 17 mimic sites (pelvis, torso, head, shoulders, elbows, hands, hips, knees, ankles, toes): on
MyoFullBody they are the sites' own bodies (each site at its body's origin), on MS-Human-700 17 bodies whose
origins sit at the joints the sites mark. Quantities are computed the way MuscleMimic computes them, quirks
included (noted where they occur).

The state tuple is ``S = (p, R, v, w, q, qd, act, touch)``: root position, canonical root rotation
matrix, world linear and angular velocity of the root link frame, the independent joint positions and
velocities, the muscle activations and the four foot touch values. Every observation, reward and
termination term of the mjlab task is a function of a :class:`StepCtx` built on such a state, so the same
code labels simulator transitions (through the managers) and imagined ones (in the SuperMimic runner).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from muscle_supermimic.utils.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, so3_log, yaw_mat

from .kinematics import SkeletonKinematics
from .metabolics import TorchMetabolicCost
from .motion import MotionLib, _flight_mask_from_valid
from .muscle_geometry import MuscleGeometry

BODY_STATE_DIM_EXTRA = 3 + 4 + 3 + 3  # p, quat, v, w (+ q, qd)
NUM_TOUCH = 4  # right heel, right toes, left heel, left toes (MyoFullBody's foot touch sensors)


@dataclass
class StepCtx:
    """What an analytic term may look at.

    ``S`` is the state, ``f`` the reference frame it is compared with, ``a`` the action that led to
    ``S`` (the excitation it observes) and ``a_prev`` the action before it.
    """

    S: tuple
    f: torch.Tensor
    a: torch.Tensor | None = None
    a_prev: torch.Tensor | None = None
    cache: dict = field(default_factory=dict)


def flatten_body(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_body(x: torch.Tensor, nq: int):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + nq], x[..., 13 + nq : 13 + 2 * nq]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant body-state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(mm3(H.transpose(-1, -2), R)), mv3(Rt, v), mv3(Rt, w), q, qd), -1)


def rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Geodesic angle between rotations (via the relative quaternion: exact near 0, finite gradient)."""
    q = mat_to_quat(mm3(Ra.transpose(-1, -2), Rb))
    return 2 * torch.atan2((q[..., 1:] ** 2).sum(-1).clamp(min=1e-30).sqrt(), q[..., 0].abs())


def rel_sites(P, R, V, W):
    """MuscleMimic's ``calculate_relative_site_quantities`` with the first body (the pelvis) as the main site:
    world-frame position offsets, rotation vectors of R_main^T R_site, and its 6D relative velocity
    [ang, lin]. As in MuscleMimic, the linear part is R_main (v_main - v_site) and the angular part
    (R_main^T R_site)^T w_site - w_main."""
    P0, R0, V0, W0 = P[..., :1, :], R[..., :1, :, :], V[..., :1, :], W[..., :1, :]
    rrot = mm3(R0.transpose(-1, -2), R[..., 1:, :, :])
    rpos = P[..., 1:, :] - P0
    lin = mv3(R0, V0 - V[..., 1:, :])
    ang = mv3(rrot.transpose(-1, -2), W[..., 1:, :]) - W0
    return rpos, so3_log(rrot), torch.cat((ang, lin), -1)


_mv = mv3


class TrackingHeads:
    def __init__(self, kin: SkeletonKinematics, motion: MotionLib, geometry: MuscleGeometry, lookahead: int = 5,
                 stride: int = 20, *, passive_joints: tuple[str, ...] = (), include_phase: bool = True):  # fmt: skip
        assert kin.tracked_on_root[0], "the first tracked body must be rigid with the root (MuscleMimic's main site)"
        self.kin, self.motion, self.geo, self.lookahead, self.stride = kin, motion, geometry, lookahead, stride
        self.include_phase = bool(include_phase)
        self.nq = kin.num_q
        self.body_state_dim = BODY_STATE_DIM_EXTRA + 2 * self.nq
        self.inv_dim = 1 + 6 + 3 + 3 + 2 * self.nq
        self.num_tracked = len(kin.tracked_idx)
        m = kin.info.m
        self.body_weight_n = float(m.body_mass.sum() * abs(m.opt.gravity[2]))
        self.metabolics = TorchMetabolicCost(m, motion.q.device)
        # per reference frame, in MuscleMimic's conventions: every joint, the free joint's qvel [v world, w body],
        # the root velocity of its reward [R^T v, w body] and the relative site quantities
        m = motion
        self.ref_q, self.ref_qd = kin.full_joint_state(m.q, m.qd)
        tracked_joints = [i for i, name in enumerate(kin.info.joint_names) if name not in passive_joints]
        passive_joint_idx = [i for i, name in enumerate(kin.info.joint_names) if name in passive_joints]
        controlled_indep = [i for i, name in enumerate(kin.info.indep_names) if name not in passive_joints]
        self.n_tracked_joints = len(tracked_joints)
        self.tracked_joints = torch.as_tensor(tracked_joints, device=self.ref_q.device) if passive_joints else slice(None)
        self.controlled_indep_idx = torch.as_tensor(controlled_indep, device=self.ref_q.device, dtype=torch.long)
        self.passive_joint_idx = torch.as_tensor(passive_joint_idx, device=self.ref_q.device, dtype=torch.long)
        if passive_joint_idx:
            obs_joint_mask = torch.ones(len(kin.info.joint_names), device=self.ref_q.device, dtype=self.ref_q.dtype)
            obs_joint_mask[self.passive_joint_idx] = 0.0
            self.obs_joint_mask: torch.Tensor | None = obs_joint_mask
        else:
            self.obs_joint_mask = None
        Rp = m.root_R @ kin.R_off.T
        w_body = _mv(Rp.transpose(-1, -2), m.root_w)
        self.ref_root_qvel = torch.cat((m.root_v, w_body), -1)
        self.ref_root_vel = torch.cat((_mv(Rp.transpose(-1, -2), m.root_v), w_body), -1)
        self.ref_rpos, self.ref_rangles, self.ref_rvel = rel_sites(m.body_p, m.body_R, m.body_v, m.body_w)
        foot_mask = [1.0 if kin.body_names[i].startswith("calcn_") else 0.0 for i in kin.tracked_idx[1:]]
        self.rquat_foot_mask = torch.as_tensor(foot_mask, device=self.ref_q.device, dtype=self.ref_q.dtype).view(1, -1, 1)
        calcn_slots = [slot for slot, i in enumerate(kin.tracked_idx) if kin.body_names[i].startswith("calcn_")]
        self.calcn_tracked_slots = torch.as_tensor(calcn_slots, device=self.ref_q.device, dtype=torch.long)
        if calcn_slots:
            self.ref_calcn_rpos = m.body_p[:, self.calcn_tracked_slots] - m.body_p[:, :1]
            self.ref_calcn_fwd = m.body_R[:, self.calcn_tracked_slots, :, 0]
            self.ref_calcn_R: torch.Tensor | None = m.body_R[:, self.calcn_tracked_slots]
        else:
            self.ref_calcn_rpos = None
            self.ref_calcn_fwd = None
            self.ref_calcn_R = None
        if m.grf_z_valid is not None:
            # Un-eroded double-flight mask (0 ms margin) covers full flight arc through pre-TD while excluding stance.
            uneroded = _flight_mask_from_valid(m.grf_z_valid, m.clip_start, m.clip_len, m.dt, boundary_margin_s=0.0)
            if m.grf_z_flight is not None:
                uneroded = (uneroded | m.grf_z_flight) & (~m.grf_z_valid)
            self.ref_both_flight: torch.Tensor | None = uneroded.all(-1)
        elif m.grf_z_flight is not None:
            self.ref_both_flight = m.grf_z_flight.all(-1)
        else:
            self.ref_both_flight = None

    # ---------------- shared pieces (cached per ctx) ----------------
    def fk(self, ctx: StepCtx):
        if "fk" not in ctx.cache:
            p, R, v, w, q, qd = ctx.S[:6]
            ctx.cache["fk"] = self.kin.forward(p, R, v, w, q, qd)
        return ctx.cache["fk"]

    def sites(self, ctx: StepCtx):
        if "sites" not in ctx.cache:
            ctx.cache["sites"] = rel_sites(*self.fk(ctx))
        return ctx.cache["sites"]

    def joints(self, ctx: StepCtx):
        if "joints" not in ctx.cache:
            ctx.cache["joints"] = self.kin.full_joint_state(ctx.S[4], ctx.S[5])
        return ctx.cache["joints"]

    def muscles(self, ctx: StepCtx):
        """Muscle lengths, velocities and forces of the state."""
        if "muscles" not in ctx.cache:
            L, Ld = self.geo.length_velocity(ctx.S[4], ctx.S[5])
            f_act_cap, f_pass = self.geo.hill_gains(L, Ld)
            ctx.cache["muscles"] = (L, Ld, -f_act_cap * ctx.S[6] - f_pass)
            ctx.cache["f_act_cap"] = f_act_cap
        return ctx.cache["muscles"]

    def pelvis(self, ctx: StepCtx):
        """The free joint's rotation (its body's frame: MS-Human-700's pelvis, MyoFullBody's ``Full Body``, to
        which the pelvis is welded) and its qvel [v world, w body]."""
        if "pelvis" not in ctx.cache:
            Rp = mm3(ctx.S[1], self.kin.R_off.T)
            ctx.cache["pelvis"] = (Rp, torch.cat((ctx.S[2], _mv(Rp.transpose(-1, -2), ctx.S[3])), -1))
        return ctx.cache["pelvis"]

    def precompute(self, S, muscles: bool = True) -> dict:
        """The pieces the terms of a state share -- kinematics, sites, joints, the free joint and, if asked, muscle
        geometry -- as one function for the simulator side to compile (imagination builds them inside its own
        compiled graphs). Returns a StepCtx cache."""
        ctx = StepCtx(S, None)
        self.fk(ctx), self.sites(ctx), self.joints(ctx), self.pelvis(ctx)
        if muscles:
            self.muscles(ctx)
        return ctx.cache

    # ---------------- observation pieces (MyoFullBody's observation, then the goal's state part) ----------------
    def root_pos(self, ctx: StepCtx) -> torch.Tensor:
        """Free joint position without x, y: height and quaternion (wxyz)."""
        return torch.cat((ctx.S[0][..., 2:3], mat_to_quat(self.pelvis(ctx)[0])), -1)

    def joint_pos(self, ctx: StepCtx) -> torch.Tensor:
        q = self.joints(ctx)[0]
        return q * self.obs_joint_mask if self.obs_joint_mask is not None else q

    def root_vel(self, ctx: StepCtx) -> torch.Tensor:
        return self.pelvis(ctx)[1]

    def joint_vel(self, ctx: StepCtx) -> torch.Tensor:
        qd = self.joints(ctx)[1]
        return qd * self.obs_joint_mask if self.obs_joint_mask is not None else qd

    def muscle_length(self, ctx: StepCtx) -> torch.Tensor:
        return self.muscles(ctx)[0]

    def muscle_velocity(self, ctx: StepCtx) -> torch.Tensor:
        return self.muscles(ctx)[1]

    def muscle_force(self, ctx: StepCtx) -> torch.Tensor:
        return self.muscles(ctx)[2]

    def muscle_excitation(self, ctx: StepCtx) -> torch.Tensor:
        return ctx.a

    def muscle_activation(self, ctx: StepCtx) -> torch.Tensor:
        return ctx.S[6]

    def touch(self, ctx: StepCtx) -> torch.Tensor:
        return ctx.S[7]

    def grf_xyz(self, ctx: StepCtx) -> torch.Tensor:
        """Per-foot 3D ground reaction force [N] in world (Fx, Fy, Fz), shape (..., 2, 3)."""
        return ctx.cache["grf_xyz"]

    def grf_xy(self, ctx: StepCtx) -> torch.Tensor:
        """Per-foot horizontal ground reaction force [N] in world (Fx, Fy), shape (..., 2, 2)."""
        return ctx.cache["grf_xyz"][..., :2] if "grf_xyz" in ctx.cache else ctx.cache["grf_xy"]

    def grf_z(self, ctx: StepCtx, step_avg: bool = False) -> torch.Tensor:
        """Per-foot vertical load [N] (step-averaged impulse if ``step_avg``, else last-substep touch)."""
        return self.grf_xyz(ctx)[..., 2] if step_avg else self.touch(ctx)[..., ::2]

    def site_rpos(self, ctx: StepCtx) -> torch.Tensor:
        return self.sites(ctx)[0].flatten(-2)

    def site_rangles(self, ctx: StepCtx) -> torch.Tensor:
        return self.sites(ctx)[1].flatten(-2)

    def site_rvel(self, ctx: StepCtx) -> torch.Tensor:
        return self.sites(ctx)[2].flatten(-2)

    # ---------------- goal: the reference-only part of GoalTrajMimic (concise lookahead + motion phase) ----------------
    def goal(self, ctx: StepCtx) -> torch.Tensor:
        m, f = self.motion, ctx.f
        c = m.clip_id[f]
        parts = [self.ref_rpos[f].flatten(-2)]
        for k in range(1, self.lookahead):
            g = torch.minimum(f + k * self.stride, m.clip_end[c])
            parts += [m.root_p[g] - m.root_p[f], self.ref_root_qvel[g] - self.ref_root_qvel[f], self.ref_rpos[g].flatten(-2)]
        if self.include_phase:
            phase = ((f - m.clip_start[c]).float() / m.clip_len[c].float()).unsqueeze(-1)
        else:
            phase = torch.zeros(f.shape + (1,), device=f.device, dtype=self.ref_rpos.dtype)
        parts.append(phase)
        return torch.cat(parts, -1)

    def goal_dim(self) -> int:
        n = 3 * (self.num_tracked - 1)
        return n + (self.lookahead - 1) * (3 + 6 + n) + 1

    # ---------------- critic: privileged reference errors ----------------
    def critic_extras(self, ctx: StepCtx) -> torch.Tensor:
        m, f = self.motion, ctx.f
        p, R = ctx.S[0], ctx.S[1]
        e_root = _mv(yaw_mat(R).transpose(-1, -2), m.root_p[f] - p)
        Rr = m.root_R[f]
        dyaw = torch.atan2(Rr[..., 1, 0], Rr[..., 0, 0]) - torch.atan2(R[..., 1, 0], R[..., 0, 0])
        q, qd = self.joints(ctx)
        j = self.tracked_joints
        return torch.cat((e_root, torch.sin(dyaw).unsqueeze(-1), torch.cos(dyaw).unsqueeze(-1),
                          (self.ref_q[f] - q)[..., j], (self.ref_qd[f] - qd)[..., j]), -1)

    def critic_extras_dim(self) -> int:
        return 3 + 2 + 2 * self.n_tracked_joints


# ---------------- declarative MDP term registry (single source of truth for env + imagination) ----------------
REWARDS: dict[str, Callable] = {}
TERMINATIONS: dict[str, Callable] = {}
OBSERVATIONS: dict[str, Callable] = {}


def _make_env_term(fn: Callable, *, ctx_attr: str, strip_soft_width: bool = False, name: str | None = None) -> Callable:
    """Wrap an analytic ``(heads, ctx, **params)`` term into an mjlab ``(env, command_name, **params)`` term."""
    sig = inspect.signature(fn)
    extra = list(sig.parameters.values())[2:]
    env_sig = inspect.Signature(
        [
            inspect.Parameter("env", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter("command_name", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *extra,
        ]
    )

    def _env_term(env, command_name: str, **kwargs) -> torch.Tensor:
        if strip_soft_width:
            kwargs.pop("soft_width", None)
        cmd = env.command_manager.get_term(command_name)
        return fn(cmd.heads, getattr(cmd, ctx_attr)(), **kwargs)

    _env_term.__name__ = name or fn.__name__
    _env_term.__qualname__ = fn.__qualname__
    _env_term.__doc__ = fn.__doc__
    _env_term.__signature__ = env_sig
    _env_term.analytic = fn
    return _env_term


def reward(fn: Callable | None = None, *, name: str | None = None):
    """Register a reward term ``fn(heads, ctx, **params) -> Tensor`` for both mjlab env and imagination."""
    def deco(f: Callable) -> Callable:
        key = name or f.__name__
        f.env_term = _make_env_term(f, ctx_attr="transition_ctx", name=key)
        REWARDS[key] = f
        return f
    return deco if fn is None else deco(fn)


def termination(fn: Callable | None = None, *, name: str | None = None):
    """Register a termination term ``fn(heads, ctx, **params) -> Tensor`` (hard in env, soft in imagination)."""
    def deco(f: Callable) -> Callable:
        key = name or f.__name__
        f.env_term = _make_env_term(f, ctx_attr="transition_ctx", strip_soft_width=True, name=key)
        TERMINATIONS[key] = f
        return f
    return deco if fn is None else deco(fn)


def observation(fn: Callable | None = None, *, name: str | None = None):
    """Register an observation term ``fn(heads, ctx, **params) -> Tensor`` for both mjlab env and imagination."""
    def deco(f: Callable) -> Callable:
        key = name or f.__name__
        f.env_term = _make_env_term(f, ctx_attr="obs_ctx", name=key)
        OBSERVATIONS[key] = f
        return f
    return deco if fn is None else deco(fn)


def _deadzone(err: torch.Tensor, tol: float) -> torch.Tensor:
    """C^1-smooth deadzone residual: 0 inside [-tol, +tol], (|err| - tol) outside."""
    return (err.abs() - tol).clamp_min(0.0) if tol > 0.0 else err


@reward
def mimic_qpos(
    h: TrackingHeads, ctx: StepCtx, w_exp: float, controlled_only: bool = False, q_tol_rad: float = 0.0,
) -> torch.Tensor:
    """Root position and joints (squared errors, averaged) plus the root quaternion's angle.

    When ``controlled_only=True``, averages over the independent controlled joints (excluding dependent
    knee/patella spline coordinates and passive MTP joints) instead of all full-skeleton joints.
    When ``q_tol_rad > 0``, applies a C^1 deadzone to joint angle errors while keeping root tracking tight.
    """
    f = ctx.f
    if controlled_only:
        error = (h.motion.q[f] - ctx.S[4])[..., h.controlled_indep_idx]
    else:
        error = (h.ref_q[f] - h.joints(ctx)[0])[..., h.tracked_joints]
    if q_tol_rad > 0.0:
        error = _deadzone(error, q_tol_rad)
    e = torch.cat(((h.motion.root_p[f] - ctx.S[0]) ** 2, error ** 2), -1).mean(-1)
    return torch.exp(-w_exp * (e + rot_angle(h.motion.root_R[f], ctx.S[1])))


@reward
def mimic_passive_mtp(
    h: TrackingHeads, ctx: StepCtx, w_exp: float = 10.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    """Softly track measured RTOE/LTOE passive MTP angles via proximal ankle/knee/hip coordination."""
    if h.passive_joint_idx.numel() == 0:
        return torch.ones(ctx.f.shape, device=ctx.f.device, dtype=h.ref_q.dtype)
    error = _deadzone((h.ref_q[ctx.f] - h.joints(ctx)[0])[..., h.passive_joint_idx], tol_rad)
    return torch.exp(-w_exp * (error ** 2).mean(-1))


@reward
def mimic_qvel(h: TrackingHeads, ctx: StepCtx, w_exp: float) -> torch.Tensor:
    f = ctx.f
    error = (h.ref_qd[f] - h.joints(ctx)[1])[..., h.tracked_joints]
    e = torch.cat(((h.ref_root_qvel[f] - h.pelvis(ctx)[1]) ** 2, error ** 2), -1).mean(-1)
    return torch.exp(-w_exp * e)


@reward
def mimic_root_pos(
    h: TrackingHeads, ctx: StepCtx, w_exp: float, z_weight: float = 1.0, flight_z_weight: float = 0.0,
) -> torch.Tensor:
    err = h.motion.root_p[ctx.f] - ctx.S[0]
    if flight_z_weight > 0.0 and (h.ref_both_flight is not None or h.motion.grf_z_flight is not None):
        both_flight = h.ref_both_flight[ctx.f] if h.ref_both_flight is not None else h.motion.grf_z_flight[ctx.f].all(-1)
        zw = torch.where(both_flight, flight_z_weight, z_weight)
        sq = (err[..., 0].square() + err[..., 1].square() + zw * err[..., 2].square()) / 3.0
    elif z_weight != 1.0:
        sq = (err[..., 0].square() + err[..., 1].square() + z_weight * err[..., 2].square()) / 3.0
    else:
        sq = err.square().mean(-1)
    return torch.exp(-w_exp * sq)


@reward
def mimic_root_vel(h: TrackingHeads, ctx: StepCtx, w_exp: float) -> torch.Tensor:
    """[R^T v, w body] (MuscleMimic calls the body-frame angular velocity of qvel global)."""
    Rp, qvel = h.pelvis(ctx)
    vel = torch.cat((_mv(Rp.transpose(-1, -2), qvel[..., :3]), qvel[..., 3:]), -1)
    return torch.exp(-w_exp * ((h.ref_root_vel[ctx.f] - vel) ** 2).mean(-1))


def _forward_speed(h: TrackingHeads, ctx: StepCtx) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (actual_forward_speed, target_clip_speed) projected onto the clip travel direction."""
    target = h.motion.clip_velocity_xy[h.motion.clip_id[ctx.f]]
    speed = torch.linalg.vector_norm(target, dim=-1)
    vel = ctx.S[2][..., :2]
    projected = (vel * target).sum(-1) / speed.clamp_min(1e-6)
    forward = torch.where(speed > 1e-6, projected, torch.linalg.vector_norm(vel, dim=-1))
    return forward, speed


@reward
def mimic_forward_speed(h: TrackingHeads, ctx: StepCtx, scale_mps: float = 1.0) -> torch.Tensor:
    """Track mean clip speed along its direction of travel, with configurable Cauchy width (m/s)."""
    forward, speed = _forward_speed(h, ctx)
    return (1.0 + ((forward - speed) / max(scale_mps, 1e-6)).square()).reciprocal()


@reward
def mimic_rpos(
    h: TrackingHeads, ctx: StepCtx, w_exp: float, calcn_forefoot_offset_m: float = 0.0, tol_m: float = 0.0,
) -> torch.Tensor:
    diff = h.ref_rpos[ctx.f] - h.sites(ctx)[0]
    if calcn_forefoot_offset_m != 0.0 and h.ref_calcn_rpos is not None:
        P, R, _, _ = h.fk(ctx)
        slots = h.calcn_tracked_slots
        sim_ball = (P[..., slots, :] - P[..., :1, :]) + calcn_forefoot_offset_m * R[..., slots, :, 0]
        ref_ball = h.ref_calcn_rpos[ctx.f] + calcn_forefoot_offset_m * h.ref_calcn_fwd[ctx.f]
        diff = torch.cat((diff, ref_ball - sim_ball), dim=-2)
    if tol_m > 0.0:
        excess = (_norm(diff) - tol_m).clamp_min(0.0)
        return torch.exp(-w_exp * (excess.square().mean(-1) / 3.0))
    return torch.exp(-w_exp * (diff ** 2).mean((-1, -2)))


@reward
def mimic_rquat(
    h: TrackingHeads, ctx: StepCtx, w_exp: float, foot_weight: float = 1.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    diff = h.ref_rangles[ctx.f] - h.sites(ctx)[1]
    if tol_rad > 0.0:
        sq = ((_norm(diff) - tol_rad).clamp_min(0.0).square() / 3.0).unsqueeze(-1)
    else:
        sq = diff ** 2
    if foot_weight != 1.0:
        w = 1.0 + (foot_weight - 1.0) * h.rquat_foot_mask
        return torch.exp(-w_exp * (sq * w).mean((-1, -2)))
    return torch.exp(-w_exp * sq.mean((-1, -2)))


@reward
def mimic_foot_ori(
    h: TrackingHeads, ctx: StepCtx, w_exp: float = 15.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    """Undiluted world-frame orientation tracking on tracked calcanei (immune to pelvis tilt)."""
    if h.ref_calcn_R is None:
        return torch.ones(ctx.f.shape, device=ctx.f.device, dtype=h.ref_q.dtype)
    _, R, _, _ = h.fk(ctx)
    angles = rot_angle(h.ref_calcn_R[ctx.f], R[..., h.calcn_tracked_slots, :, :])
    if tol_rad > 0.0:
        angles = (angles - tol_rad).clamp_min(0.0)
    return torch.exp(-w_exp * (angles ** 2).mean(-1))


@reward
def mimic_rvel_rot(h: TrackingHeads, ctx: StepCtx, w_exp: float) -> torch.Tensor:
    return torch.exp(-w_exp * ((h.ref_rvel[ctx.f][..., :3] - h.sites(ctx)[2][..., :3]) ** 2).mean((-1, -2)))


@reward
def mimic_rvel_lin(h: TrackingHeads, ctx: StepCtx, w_exp: float) -> torch.Tensor:
    return torch.exp(-w_exp * ((h.ref_rvel[ctx.f][..., 3:] - h.sites(ctx)[2][..., 3:]) ** 2).mean((-1, -2)))


def _grf_reward(error: torch.Tensor, bw: float, scale_bw: float, wide_bw: float) -> torch.Tensor:
    """Cauchy GRF kernel, optionally blended with a wide-scale tail so large landing spikes keep gradient."""
    base = (1.0 + error / (scale_bw * bw) ** 2).reciprocal()
    if wide_bw > 0:
        return 0.5 * (base + (1.0 + error / (wide_bw * bw) ** 2).reciprocal())
    return base


@reward
def mimic_grf(
    h: TrackingHeads, ctx: StepCtx, scale_bw: float = 0.5, wide_bw: float = 0.0, step_avg: bool = False,
    flight_zero: bool = False, flight_scale_bw: float = 0.0, tol_bw: float = 0.0,
) -> torch.Tensor:
    """Track per-foot vertical load. With ``flight_zero``, also penalize loads during confirmed flight against 0."""
    target, valid = h.motion.grf_z_n, h.motion.grf_z_valid
    assert target is not None and valid is not None
    load = h.grf_z(ctx, step_avg=step_avg) if step_avg else h.touch(ctx)[..., ::2]
    measured = valid[ctx.f]
    diff = torch.where(measured, load - target[ctx.f], 0.0)
    if tol_bw > 0.0:
        diff = _deadzone(diff, tol_bw * h.body_weight_n)
    mean_sq = diff.square().sum(-1) / measured.sum(-1).clamp(min=1)
    if flight_zero and h.motion.grf_z_flight is not None:
        flight = h.motion.grf_z_flight[ctx.f]
        flight_sq = torch.where(flight, load, 0.0).square().sum(-1) / flight.sum(-1).clamp(min=1)
        if flight_scale_bw > 0:
            r_stance = _grf_reward(mean_sq, h.body_weight_n, scale_bw, wide_bw)
            r_flight = _grf_reward(flight_sq, h.body_weight_n, flight_scale_bw, scale_bw)
            return r_stance * r_flight
        mean_sq = mean_sq + flight_sq
    return _grf_reward(mean_sq, h.body_weight_n, scale_bw, wide_bw)


@reward
def mimic_grf_xy(
    h: TrackingHeads, ctx: StepCtx, scale_bw: float = 0.25, wide_bw: float = 0.0, flight_zero: bool = False,
    flight_scale_bw: float = 0.0, tol_bw: float = 0.0,
) -> torch.Tensor:
    """Track per-foot horizontal shear forces (Fx, Fy). With ``flight_zero``, also penalize flight shear against 0."""
    target, valid = h.motion.grf_xy_n, h.motion.grf_z_valid
    assert target is not None and valid is not None
    measured = valid[ctx.f]
    grf_xy = h.grf_xy(ctx)
    diff = torch.where(measured.unsqueeze(-1), grf_xy - target[ctx.f], 0.0)
    if tol_bw > 0.0:
        excess = torch.where(measured, (_norm(diff) - tol_bw * h.body_weight_n).clamp_min(0.0), 0.0)
        mean_sq = excess.square().sum(-1) / (2 * measured.sum(-1).clamp(min=1))
    else:
        mean_sq = diff.square().sum((-1, -2)) / (2 * measured.sum(-1).clamp(min=1))
    if flight_zero and h.motion.grf_z_flight is not None:
        flight = h.motion.grf_z_flight[ctx.f]
        flight_sq = (
            torch.where(flight.unsqueeze(-1), grf_xy, 0.0).square().sum((-1, -2)) / (2 * flight.sum(-1).clamp(min=1))
        )
        if flight_scale_bw > 0:
            r_stance = _grf_reward(mean_sq, h.body_weight_n, scale_bw, wide_bw)
            r_flight = _grf_reward(flight_sq, h.body_weight_n, flight_scale_bw, scale_bw)
            return r_stance * r_flight
        mean_sq = mean_sq + flight_sq
    return _grf_reward(mean_sq, h.body_weight_n, scale_bw, wide_bw)


@reward
def muscle_effort(h: TrackingHeads, ctx: StepCtx, w_exp: float = 2.0) -> torch.Tensor:
    """Reward economical muscle activations in (0, 1] to curb unnatural landing co-contraction."""
    del h
    return torch.exp(-w_exp * ctx.S[6].square().mean(-1))


@reward
def metabolic_cost(
    h: TrackingHeads,
    ctx: StepCtx,
    w_exp: float = 1.0,
    scale_w_kg: float = 20.0,
    compliant_tendons: bool = True,
    use_uchida_recruitment: bool = True,
    use_cot: bool = False,
    basal_w_kg: float = 1.2,
) -> torch.Tensor:
    """Reward low Umberger (2010) + Uchida (2016) metabolic power (W/kg) or gross CoT (J/kg/m)."""
    L, Ld, _ = h.muscles(ctx)
    f_act_cap = ctx.cache["f_act_cap"]
    power_w_kg = h.metabolics.net_power_w_kg(
        L,
        Ld,
        f_act_cap,
        ctx.S[6],
        ctx.a,
        compliant_tendons=compliant_tendons,
        use_uchida_recruitment=use_uchida_recruitment,
    )
    if use_cot:
        forward, _ = _forward_speed(h, ctx)
        metric = (power_w_kg + basal_w_kg) / forward.clamp_min(1.0)
    else:
        metric = power_w_kg
    return torch.exp(-w_exp * metric / max(scale_w_kg, 1e-6))


# MuscleMimic's MeanRelativeSiteDeviationWithRootTerminalStateHandler, sigmoid-softened in imagination


def _exceeds(e: torch.Tensor, threshold: float, soft_width: float | None) -> torch.Tensor:
    """Hard termination in the simulator; sigmoid-softened in imagination (``soft_width`` set)."""
    return e > threshold if soft_width is None else torch.sigmoid((e - threshold) / soft_width)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return (x**2).sum(-1).add(1e-12).sqrt()  # finite gradient at 0


@termination
def bad_body_pos_dev(h: TrackingHeads, ctx: StepCtx, threshold: float, soft_width: float | None = None) -> torch.Tensor:
    """Mean distance between robot and reference site positions relative to the root (world frame)."""
    return _exceeds(_norm(h.ref_rpos[ctx.f] - h.sites(ctx)[0]).mean(-1), threshold, soft_width)


@termination
def bad_root_pos_dev(
    h: TrackingHeads, ctx: StepCtx, threshold: float, soft_width: float | None = None, z_only: bool = False,
) -> torch.Tensor:
    """Distance between robot and reference root positions (horizontal drift included unless ``z_only``)."""
    diff = h.motion.root_p[ctx.f] - ctx.S[0]
    if z_only:
        dist = diff[..., 2].abs() if soft_width is None else diff[..., 2].square().add(1e-12).sqrt()
    else:
        dist = _norm(diff)
    return _exceeds(dist, threshold, soft_width)


@termination
def bad_root_ori_dev(h: TrackingHeads, ctx: StepCtx, threshold: float, soft_width: float | None = None) -> torch.Tensor:
    """Geodesic angle between robot and reference root orientations (heading included)."""
    return _exceeds(rot_angle(h.motion.root_R[ctx.f], ctx.S[1]), threshold, soft_width)


def passive_shoe_state_error(S) -> torch.Tensor:
    """Dimensionless envelope for numerical failures well outside the FR3 gait."""
    p, R, v, w, q, qd, act, touch = S
    rate = torch.stack((_norm(v) / 20.0, _norm(w) / 80.0, qd.abs().amax(-1) / 150.0), dim=-1).amax(-1)
    nonfinite = ~torch.isfinite(torch.cat((p, R.flatten(-2), v, w, q, qd, act, touch), dim=-1)).all(-1)
    return torch.where(nonfinite, torch.inf, rate)


@termination
def bad_passive_shoe_state(h: TrackingHeads, ctx: StepCtx, soft_width: float | None = None) -> torch.Tensor:
    return _exceeds(passive_shoe_state_error(ctx.S), 1.0, soft_width)


for _obs_name, _obs_attr in (
    ("root_pos", "root_pos"),
    ("joint_pos", "joint_pos"),
    ("root_vel", "root_vel"),
    ("joint_vel", "joint_vel"),
    ("muscle_length", "muscle_length"),
    ("muscle_velocity", "muscle_velocity"),
    ("muscle_force", "muscle_force"),
    ("muscle_excitation", "muscle_excitation"),
    ("muscle_activation", "muscle_activation"),
    ("touch", "touch"),
    ("site_rpos", "site_rpos"),
    ("site_rangles", "site_rangles"),
    ("site_rvel", "site_rvel"),
    ("motion_goal", "goal"),
):
    observation(name=_obs_name)(getattr(TrackingHeads, _obs_attr))


def analytic(fn):
    """Attach the analytic implementation ``fn(heads, ctx, **params)`` to a manager term function, so the
    SuperMimic runner can evaluate the term on imagined states with the env cfg's own params."""

    def deco(term):
        term.analytic = fn
        return term

    return deco

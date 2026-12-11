"""Analytic MDP terms for the generative impedance runner (Nigg HMP corridor + upright + fall termination)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads, _exceeds, analytic

from .habitual_path import HabitualMotionPath

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.tasks.tracking.mdp.commands import MotionCommand


def ensure_hmp(h: TrackingHeads) -> HabitualMotionPath:
    """Lazily attach ``hmp``, ``unanchor_alpha``, and ``active_indep_mask`` to ``TrackingHeads``."""
    hmp = getattr(h, "hmp", None)
    if hmp is not None:
        return hmp
    device = h.motion.q.device
    hmp = HabitualMotionPath.from_motion(h.kin, h.motion)
    h.hmp = hmp
    h.unanchor_alpha = torch.zeros((), dtype=torch.float32, device=device)
    if isinstance(h.tracked_joints, slice):
        h.active_indep_mask = torch.ones(h.nq, dtype=torch.bool, device=device)
    else:
        tracked = {h.kin.info.joint_names[int(i)] for i in h.tracked_joints.tolist()}
        h.active_indep_mask = torch.tensor(
            [name in tracked for name in h.kin.info.indep_names],
            dtype=torch.bool,
            device=device,
        )
    return hmp


def _obs_ctx(env: ManagerBasedRlEnv, command_name: str) -> tuple[TrackingHeads, StepCtx]:
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    return cmd.heads, cmd.obs_ctx()


def _trans_ctx(env: ManagerBasedRlEnv, command_name: str) -> tuple[TrackingHeads, StepCtx]:
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    return cmd.heads, cmd.transition_ctx()


# ------------------------------------------------------------------ analytic implementations


def generative_goal_analytic(h: TrackingHeads, ctx: StepCtx) -> torch.Tensor:
    """Phase- and speed-conditioned generative goal: [sin(phi), cos(phi), target_speed, q_hmp(phi), alpha]."""
    hmp = ensure_hmp(h)
    f = ctx.f
    sc = hmp.phase_sin_cos(f)
    target_v = h.motion.clip_velocity_xy[h.motion.clip_id[f]]
    speed = torch.linalg.vector_norm(target_v, dim=-1, keepdim=True)
    q_hmp, _, _ = hmp.sample_at_frame(f)
    alpha = h.unanchor_alpha.expand(*f.shape, 1)
    return torch.cat((sc, speed, q_hmp, alpha), dim=-1)


def hmp_corridor_analytic(
    h: TrackingHeads,
    ctx: StepCtx,
    w_exp: float = 10.0,
    band_scale: float = 1.0,
    min_band_rad: float = 0.035,
    lower_limb_weight: float = 2.0,
) -> torch.Tensor:
    """Nigg's Habitual Motion Path corridor reward: 1.0 inside the runner's habitual band, Gaussian decay outside."""
    hmp = ensure_hmp(h)
    excess = hmp.corridor_excess(ctx.S[4], ctx.f, band_scale=band_scale, min_band_rad=min_band_rad)
    w = torch.where(hmp.lower_limb_mask, float(lower_limb_weight), 1.0) * h.active_indep_mask.to(excess.dtype)
    mean_sq = (excess.square() * w).sum(-1) / w.sum().clamp(min=1.0)
    return torch.exp(-w_exp * mean_sq)


def upright_pelvis_analytic(
    h: TrackingHeads,
    ctx: StepCtx,
    w_exp: float = 4.0,
    height_band_m: float = 0.12,
) -> torch.Tensor:
    """Reward upright pelvis orientation and physiological running height without locking world (x, y)."""
    hmp = ensure_hmp(h)
    up_err = 1.0 - ctx.S[1][..., 2, 2]
    h_excess = ((ctx.S[0][..., 2] - hmp.mean_pelvis_height).abs() - height_band_m).clamp(min=0.0)
    return torch.exp(-w_exp * (up_err.square() + (h_excess / max(height_band_m, 1e-3)).square()))


def heading_alignment_analytic(h: TrackingHeads, ctx: StepCtx, w_exp: float = 2.0) -> torch.Tensor:
    """Penalize lateral drift relative to the clip's direction of travel without locking world position."""
    target = h.motion.clip_velocity_xy[h.motion.clip_id[ctx.f]]
    speed = torch.linalg.vector_norm(target, dim=-1, keepdim=True)
    dir_xy = target / speed.clamp(min=1e-6)
    vel = ctx.S[2][..., :2]
    proj = (vel * dir_xy).sum(-1, keepdim=True) * dir_xy
    lat_sq = (vel - proj).square().sum(-1)
    has_dir = (speed.squeeze(-1) > 1e-6).to(vel.dtype)
    return torch.exp(-w_exp * lat_sq * has_dir)


def bad_fall_analytic(
    h: TrackingHeads,
    ctx: StepCtx,
    min_height_frac: float = 0.55,
    max_tilt_rad: float = 1.0,
    soft_width: float | None = None,
) -> torch.Tensor:
    """Generative fall termination: pelvis drops below ``min_height_frac * mean_height`` or tilts past ``max_tilt_rad``."""
    hmp = ensure_hmp(h)
    min_h = min_height_frac * hmp.mean_pelvis_height
    h_margin = (min_h - ctx.S[0][..., 2]) / max(min_h, 1e-3)
    tilt = torch.acos(ctx.S[1][..., 2, 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    tilt_margin = (tilt - max_tilt_rad) / max(max_tilt_rad, 1e-3)
    return _exceeds(torch.maximum(h_margin, tilt_margin), 0.0, soft_width)


# ------------------------------------------------------------------ mjlab manager term wrappers


@analytic(generative_goal_analytic)
def generative_goal(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    return generative_goal_analytic(*_obs_ctx(env, command_name))


@analytic(hmp_corridor_analytic)
def hmp_corridor(
    env: ManagerBasedRlEnv,
    command_name: str,
    w_exp: float = 10.0,
    band_scale: float = 1.0,
    min_band_rad: float = 0.035,
    lower_limb_weight: float = 2.0,
) -> torch.Tensor:
    return hmp_corridor_analytic(
        *_trans_ctx(env, command_name),
        w_exp=w_exp,
        band_scale=band_scale,
        min_band_rad=min_band_rad,
        lower_limb_weight=lower_limb_weight,
    )


@analytic(upright_pelvis_analytic)
def upright_pelvis(
    env: ManagerBasedRlEnv,
    command_name: str,
    w_exp: float = 4.0,
    height_band_m: float = 0.12,
) -> torch.Tensor:
    return upright_pelvis_analytic(*_trans_ctx(env, command_name), w_exp=w_exp, height_band_m=height_band_m)


@analytic(heading_alignment_analytic)
def heading_alignment(env: ManagerBasedRlEnv, command_name: str, w_exp: float = 2.0) -> torch.Tensor:
    return heading_alignment_analytic(*_trans_ctx(env, command_name), w_exp=w_exp)


@analytic(bad_fall_analytic)
def bad_fall(
    env: ManagerBasedRlEnv,
    command_name: str,
    min_height_frac: float = 0.55,
    max_tilt_rad: float = 1.0,
    soft_width: float = 0.05,
) -> torch.Tensor:
    del soft_width  # imagination only
    return bad_fall_analytic(*_trans_ctx(env, command_name), min_height_frac=min_height_frac, max_tilt_rad=max_tilt_rad)

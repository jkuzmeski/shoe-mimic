"""Reward terms: MuscleMimic's MimicReward, one term per component (exp(-w_exp * mean squared error)), each
comparing the post-step state with reference frame f + 1. Its penalties are all off in MuscleMimic's
full-body configuration, so there are none."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import heads as H
from .heads import analytic

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .commands import MotionCommand


def _ctx(env: ManagerBasedRlEnv, command_name: str):
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    return cmd.heads, cmd.transition_ctx()


@analytic(H.mimic_qpos)
def mimic_qpos(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float, controlled_only: bool = False, q_tol_rad: float = 0.0,
) -> torch.Tensor:
    return H.mimic_qpos(
        *_ctx(env, command_name), w_exp=w_exp, controlled_only=controlled_only, q_tol_rad=q_tol_rad,
    )


@analytic(H.mimic_passive_mtp)
def mimic_passive_mtp(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float = 10.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    return H.mimic_passive_mtp(*_ctx(env, command_name), w_exp=w_exp, tol_rad=tol_rad)


@analytic(H.mimic_qvel)
def mimic_qvel(env: ManagerBasedRlEnv, command_name: str, w_exp: float) -> torch.Tensor:
    return H.mimic_qvel(*_ctx(env, command_name), w_exp=w_exp)


@analytic(H.mimic_root_pos)
def mimic_root_pos(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float, z_weight: float = 1.0, flight_z_weight: float = 0.0,
) -> torch.Tensor:
    return H.mimic_root_pos(
        *_ctx(env, command_name), w_exp=w_exp, z_weight=z_weight, flight_z_weight=flight_z_weight,
    )


@analytic(H.mimic_root_vel)
def mimic_root_vel(env: ManagerBasedRlEnv, command_name: str, w_exp: float) -> torch.Tensor:
    return H.mimic_root_vel(*_ctx(env, command_name), w_exp=w_exp)


@analytic(H.mimic_forward_speed)
def mimic_forward_speed(env: ManagerBasedRlEnv, command_name: str, scale_mps: float = 1.0) -> torch.Tensor:
    return H.mimic_forward_speed(*_ctx(env, command_name), scale_mps=scale_mps)


@analytic(H.mimic_rpos)
def mimic_rpos(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float, calcn_forefoot_offset_m: float = 0.0, tol_m: float = 0.0,
) -> torch.Tensor:
    return H.mimic_rpos(
        *_ctx(env, command_name), w_exp=w_exp, calcn_forefoot_offset_m=calcn_forefoot_offset_m, tol_m=tol_m,
    )


@analytic(H.mimic_rquat)
def mimic_rquat(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float, foot_weight: float = 1.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    return H.mimic_rquat(*_ctx(env, command_name), w_exp=w_exp, foot_weight=foot_weight, tol_rad=tol_rad)


@analytic(H.mimic_foot_ori)
def mimic_foot_ori(
    env: ManagerBasedRlEnv, command_name: str, w_exp: float = 15.0, tol_rad: float = 0.0,
) -> torch.Tensor:
    return H.mimic_foot_ori(*_ctx(env, command_name), w_exp=w_exp, tol_rad=tol_rad)


@analytic(H.mimic_rvel_rot)
def mimic_rvel_rot(env: ManagerBasedRlEnv, command_name: str, w_exp: float) -> torch.Tensor:
    return H.mimic_rvel_rot(*_ctx(env, command_name), w_exp=w_exp)


@analytic(H.mimic_rvel_lin)
def mimic_rvel_lin(env: ManagerBasedRlEnv, command_name: str, w_exp: float) -> torch.Tensor:
    return H.mimic_rvel_lin(*_ctx(env, command_name), w_exp=w_exp)


@analytic(H.mimic_grf)
def mimic_grf(
    env: ManagerBasedRlEnv, command_name: str, scale_bw: float = 0.5, wide_bw: float = 0.0, step_avg: bool = False,
    flight_zero: bool = False, flight_scale_bw: float = 0.0, tol_bw: float = 0.0,
) -> torch.Tensor:
    return H.mimic_grf(
        *_ctx(env, command_name),
        scale_bw=scale_bw, wide_bw=wide_bw, step_avg=step_avg, flight_zero=flight_zero,
        flight_scale_bw=flight_scale_bw, tol_bw=tol_bw,
    )


@analytic(H.mimic_grf_xy)
def mimic_grf_xy(
    env: ManagerBasedRlEnv, command_name: str, scale_bw: float = 0.25, wide_bw: float = 0.0, flight_zero: bool = False,
    flight_scale_bw: float = 0.0, tol_bw: float = 0.0,
) -> torch.Tensor:
    return H.mimic_grf_xy(
        *_ctx(env, command_name),
        scale_bw=scale_bw, wide_bw=wide_bw, flight_zero=flight_zero, flight_scale_bw=flight_scale_bw, tol_bw=tol_bw,
    )


@analytic(H.muscle_effort)
def muscle_effort(env: ManagerBasedRlEnv, command_name: str, w_exp: float = 2.0) -> torch.Tensor:
    return H.muscle_effort(*_ctx(env, command_name), w_exp=w_exp)


@analytic(H.metabolic_cost)
def metabolic_cost(
    env: ManagerBasedRlEnv,
    command_name: str,
    w_exp: float = 1.0,
    scale_w_kg: float = 20.0,
    compliant_tendons: bool = True,
    use_uchida_recruitment: bool = True,
    use_cot: bool = False,
    basal_w_kg: float = 1.2,
) -> torch.Tensor:
    return H.metabolic_cost(
        *_ctx(env, command_name),
        w_exp=w_exp,
        scale_w_kg=scale_w_kg,
        compliant_tendons=compliant_tendons,
        use_uchida_recruitment=use_uchida_recruitment,
        use_cot=use_cot,
        basal_w_kg=basal_w_kg,
    )

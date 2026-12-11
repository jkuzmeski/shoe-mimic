"""Environment configuration for the MS-Human-700 generative impedance runner."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
from muscle_supermimic.tasks.tracking.mdp import bad_passive_shoe_state, motion_end, time_out
from muscle_supermimic.tasks.tracking.mdp.rewards import (
    metabolic_cost,
    mimic_forward_speed,
    mimic_qpos,
    mimic_rpos,
)
from muscle_supermimic.tasks.tracking.tracking_env_cfg import CMD, DECIMATION, REWARD_SCALE, TIMESTEP

from .mdp import bad_fall, generative_goal, heading_alignment, hmp_corridor, upright_pelvis


def mshuman700_generative_impedance_env_cfg(
    *,
    play: bool = False,
    digital_shoes: bool = True,
    passive_mtp: bool = True,
    anchored_warmup: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Build the MS-Human-700 generative impedance env cfg.

    Combines Nigg's Habitual Motion Path (HMP) corridor, OpenSim Umberger (2010) + Uchida (2016)
    metabolic cost, forward speed, upright stability, and heading alignment — with no frame-locked
    world-space root-position or GRF mimicry. When ``anchored_warmup`` is True, includes fading
    ``mimic_qpos`` / ``mimic_rpos`` scaffold terms that anneal to 0 alongside impedance unanchoring.
    """
    cfg = mshuman700_flat_tracking_env_cfg(
        play=play,
        locomotion=True,
        muscle_obs=False,
        digital_shoes=digital_shoes,
        passive_mtp=passive_mtp,
    )

    # Replace 5-frame future mocap lookahead with phase + speed + HMP + unanchor_alpha goal.
    cfg.observations["goal"].terms = {
        "generative_goal": ObservationTermCfg(func=generative_goal, params=CMD),
    }

    scale = REWARD_SCALE / (TIMESTEP * DECIMATION)
    rewards: dict[str, RewardTermCfg] = {
        "hmp_corridor": RewardTermCfg(
            func=hmp_corridor,
            weight=0.35 * scale,
            params={**CMD, "w_exp": 10.0, "band_scale": 1.0, "min_band_rad": 0.035, "lower_limb_weight": 2.0},
        ),
        "metabolic_cost": RewardTermCfg(
            func=metabolic_cost,
            weight=0.25 * scale,
            params={**CMD, "w_exp": 1.0, "scale_w_kg": 20.0, "compliant_tendons": True, "use_uchida_recruitment": True},
        ),
        "mimic_forward_speed": RewardTermCfg(
            func=mimic_forward_speed,
            weight=0.25 * scale,
            params=CMD,
        ),
        "upright_pelvis": RewardTermCfg(
            func=upright_pelvis,
            weight=0.10 * scale,
            params={**CMD, "w_exp": 4.0, "height_band_m": 0.12},
        ),
        "heading_alignment": RewardTermCfg(
            func=heading_alignment,
            weight=0.05 * scale,
            params={**CMD, "w_exp": 2.0},
        ),
    }
    if anchored_warmup:
        # Faded to 0 by GenerativeImpedanceRunner's mimic_fade curriculum as unanchor_alpha -> 1.
        rewards["mimic_qpos"] = RewardTermCfg(func=mimic_qpos, weight=0.15 * scale, params={**CMD, "w_exp": 10.0})
        rewards["mimic_rpos"] = RewardTermCfg(func=mimic_rpos, weight=0.35 * scale, params={**CMD, "w_exp": 50.0})
    cfg.rewards = rewards

    # Replace frame-locked root/body deviation terminations with fall-only + passive shoe safety.
    terminations: dict[str, TerminationTermCfg] = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "motion_end": TerminationTermCfg(func=motion_end, params=CMD, time_out=True),
        "fall": TerminationTermCfg(
            func=bad_fall,
            params={**CMD, "min_height_frac": 0.55, "max_tilt_rad": 1.0, "soft_width": 0.05},
        ),
    }
    if passive_mtp and digital_shoes:
        terminations["passive_shoe_state"] = TerminationTermCfg(
            func=bad_passive_shoe_state,
            params={**CMD, "soft_width": 0.05},
        )
    cfg.terminations = terminations
    return cfg

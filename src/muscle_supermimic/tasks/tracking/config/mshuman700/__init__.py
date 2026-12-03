from copy import deepcopy

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task

from muscle_supermimic.rl.supermimic import SuperMimicRunner
from muscle_supermimic.tasks.tracking.mdp.rewards import (
    metabolic_cost,
    mimic_forward_speed,
    mimic_grf,
    mimic_grf_xy,
    muscle_effort,
)
from muscle_supermimic.tasks.tracking.tracking_env_cfg import CMD

from .env_cfgs import mshuman700_flat_tracking_env_cfg
from .rl_cfg import mshuman700_supermimic_runner_cfg

register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700",
    env_cfg=mshuman700_flat_tracking_env_cfg(),
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True),
    rl_cfg=mshuman700_supermimic_runner_cfg(),
    runner_cls=SuperMimicRunner,
)

register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locked-Hands",
    env_cfg=mshuman700_flat_tracking_env_cfg(lock_hands=True),
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, lock_hands=True),
    rl_cfg=mshuman700_supermimic_runner_cfg(),
    runner_cls=SuperMimicRunner,
)

# without the muscle length / velocity / force observations: no muscle geometry on either side (docs/mdp.md)
for _suffix, _lock in (("", False), ("-Locked-Hands", True)):
    register_mjlab_task(
        task_id=f"Mjlab-SuperMimic-Flat-MS-Human-700{_suffix}-No-Muscle-Obs",
        env_cfg=mshuman700_flat_tracking_env_cfg(lock_hands=_lock, muscle_obs=False),
        play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, lock_hands=_lock, muscle_obs=False),
        rl_cfg=mshuman700_supermimic_runner_cfg(),
        runner_cls=SuperMimicRunner,
    )

_locomotion_rl = mshuman700_supermimic_runner_cfg()
_locomotion_rl.experiment_name = "mshuman700_locomotion_tracking"
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion",
    env_cfg=mshuman700_flat_tracking_env_cfg(locomotion=True, muscle_obs=False),
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, locomotion=True, muscle_obs=False),
    rl_cfg=_locomotion_rl,
    runner_cls=SuperMimicRunner,
)

_shod_rl = mshuman700_supermimic_runner_cfg()
_shod_rl.experiment_name = "mshuman700_digital_shoe_tracking"
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe",
    env_cfg=mshuman700_flat_tracking_env_cfg(locomotion=True, muscle_obs=False, digital_shoes=True),
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, locomotion=True, muscle_obs=False, digital_shoes=True),
    rl_cfg=_shod_rl,
    runner_cls=SuperMimicRunner,
)

_shod_force_env = mshuman700_flat_tracking_env_cfg(locomotion=True, muscle_obs=False, digital_shoes=True)
_shod_force_env.rewards["mimic_grf"] = RewardTermCfg(func=mimic_grf, weight=0.5, params=CMD)
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF",
    env_cfg=_shod_force_env,
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, locomotion=True, muscle_obs=False, digital_shoes=True),
    rl_cfg=_shod_rl,
    runner_cls=SuperMimicRunner,
)

_shod_speed_env = deepcopy(_shod_force_env)
_shod_speed_env.rewards["mimic_forward_speed"] = RewardTermCfg(func=mimic_forward_speed, weight=1.0, params=CMD)
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-Forward-Speed",
    env_cfg=_shod_speed_env,
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, locomotion=True, muscle_obs=False, digital_shoes=True),
    rl_cfg=_shod_rl,
    runner_cls=SuperMimicRunner,
)

_shod_3d_speed_env = deepcopy(_shod_speed_env)
_shod_3d_speed_env.rewards["mimic_grf"] = RewardTermCfg(
    func=mimic_grf, weight=0.5, params={**CMD, "scale_bw": 0.5, "wide_bw": 0.0, "step_avg": False, "flight_zero": False}
)
_shod_3d_speed_env.rewards["mimic_grf_xy"] = RewardTermCfg(
    func=mimic_grf_xy, weight=0.5, params={**CMD, "scale_bw": 0.25, "wide_bw": 0.0, "flight_zero": False}
)
_shod_3d_speed_env.rewards["muscle_effort"] = RewardTermCfg(func=muscle_effort, weight=0.0, params={**CMD, "w_exp": 2.0})
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed",
    env_cfg=_shod_3d_speed_env,
    play_env_cfg=mshuman700_flat_tracking_env_cfg(play=True, locomotion=True, muscle_obs=False, digital_shoes=True),
    rl_cfg=_shod_rl,
    runner_cls=SuperMimicRunner,
)

_passive_mtp_env = mshuman700_flat_tracking_env_cfg(
    locomotion=True, muscle_obs=False, digital_shoes=True, passive_mtp=True,
)
_passive_mtp_env.rewards = deepcopy(_shod_3d_speed_env.rewards)
_passive_mtp_rl = deepcopy(_shod_rl)
_passive_mtp_rl.experiment_name = "mshuman700_passive_mtp_tracking"
_passive_mtp_rl.wm_contact_head = True
_passive_mtp_rl.wm_shoe_prior = False
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP",
    env_cfg=_passive_mtp_env,
    play_env_cfg=mshuman700_flat_tracking_env_cfg(
        play=True, locomotion=True, muscle_obs=False, digital_shoes=True, passive_mtp=True,
    ),
    rl_cfg=_passive_mtp_rl,
    runner_cls=SuperMimicRunner,
)

_passive_mtp_metab_env = deepcopy(_passive_mtp_env)
_passive_mtp_metab_env.rewards["metabolic_cost"] = RewardTermCfg(
    func=metabolic_cost,
    weight=1.0,
    params={**CMD, "w_exp": 1.0, "scale_w_kg": 20.0, "compliant_tendons": True, "use_uchida_recruitment": True},
)
register_mjlab_task(
    task_id="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP-Metabolic",
    env_cfg=_passive_mtp_metab_env,
    play_env_cfg=mshuman700_flat_tracking_env_cfg(
        play=True, locomotion=True, muscle_obs=False, digital_shoes=True, passive_mtp=True,
    ),
    rl_cfg=_passive_mtp_rl,
    runner_cls=SuperMimicRunner,
)

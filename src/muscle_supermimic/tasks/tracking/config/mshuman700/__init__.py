from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task

from muscle_supermimic.rl.supermimic import SuperMimicRunner
from muscle_supermimic.tasks.tracking.mdp.rewards import mimic_grf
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

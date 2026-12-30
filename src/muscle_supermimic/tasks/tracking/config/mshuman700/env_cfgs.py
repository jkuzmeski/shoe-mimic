"""MS-Human-700 flat-ground tracking environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from muscle_supermimic.assets.robots import get_mshuman700_cfg
from muscle_supermimic.tasks.tracking.mdp import MotionCommandCfg, mimic_foot_ori
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeContactCfg, passive_mtp_stop
from muscle_supermimic.tasks.tracking.mdp.terminations import bad_passive_shoe_state
from muscle_supermimic.tasks.tracking.tracking_env_cfg import CMD, make_tracking_env_cfg

# MuscleMimic's 17 mimic sites (pelvis first: the main site) as body frames, whose origins sit at the joints the sites
# mark: hips, knees, ankles, toes, the trunk above the lumbar/thoracic joints, head, shoulders, elbows, wrists.
TRACKED_BODIES: tuple[str, ...] = (
    "pelvis",
    "femur_r", "tibia_r", "calcn_r", "toes_r",
    "femur_l", "tibia_l", "calcn_l", "toes_l",
    "thoracic12", "head_neck",
    "humerus_r", "ulna_r", "hand_r",
    "humerus_l", "ulna_l", "hand_l",
)  # fmt: skip
FOOT_BODIES: tuple[str, ...] = ("calcn_r", "toes_r", "calcn_l", "toes_l")


def mshuman700_flat_tracking_env_cfg(
    play: bool = False, lock_hands: bool = False, muscle_obs: bool = True, locomotion: bool = False,
    digital_shoes: bool = False, passive_mtp: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Args:
      play: auto-reset, one env, every clip from its first frame (mjlab's ``play``).
      lock_hands: hands + wrists locked (33 joint DoF), muscles acting only on them removed (694 muscles).
      muscle_obs: observe muscle length, velocity and force (see ``make_tracking_env_cfg``).
      locomotion: track the pelvis and leg bodies of the upstream legs model.
      digital_shoes: weld the toes and use the two Digital Shoe artifacts for foot contact.
    """
    cfg = make_tracking_env_cfg(muscle_obs=muscle_obs)
    cfg.rewards["mimic_foot_ori"] = RewardTermCfg(func=mimic_foot_ori, weight=0.0, params={**CMD, "w_exp": 15.0})
    cfg.scene.entities = {
        "robot": get_mshuman700_cfg(
            lock_hands=lock_hands, locomotion=locomotion, digital_shoes=digital_shoes, passive_mtp=passive_mtp,
            prune_headless=locomotion and not play,
        )
    }
    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.body_names = TRACKED_BODIES[:9] if locomotion else TRACKED_BODIES
    if passive_mtp:
        motion_cmd.passive_joints = ("mtp_angle_r", "mtp_angle_l")
        motion_cmd.body_names = tuple(name for name in motion_cmd.body_names if not name.startswith("toes_"))
        cfg.metrics["mtp_stop"] = MetricsTermCfg(
            func=passive_mtp_stop, params={"command_name": "motion"}, per_substep=True, reduce="max",
        )
        cfg.terminations["bad_passive_shoe_state"] = TerminationTermCfg(
            func=bad_passive_shoe_state, params={"command_name": "motion", "soft_width": 0.05},
        )
    cfg.viewer.body_name = "pelvis"
    # MyoFullBody's four foot touch sensors: heel and toes per side, as the ground's net force on those bodies
    cfg.scene.sensors = (
        ContactSensorCfg(
            name=motion_cmd.touch_sensor_name,
            primary=ContactMatch(mode="body", pattern=FOOT_BODIES, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",),
            reduce="netforce",
        ),
    )
    cfg.scene.num_envs = 4096  # paper Table A.5
    if digital_shoes:
        motion_cmd.shoes = ShoeContactCfg()
        cfg.sim.mujoco.timestep = 0.0005
        cfg.decimation = 20
        cfg.scene.num_envs = 512
    if play:
        # mjlab's play loop expects auto-reset; play every clip from its first frame
        cfg.scene.num_envs = 1
        cfg.auto_reset = True
        cfg.episode_length_s = int(1e9)
        motion_cmd.sampling_mode = "start"
        cfg.terminations.pop("time_out")
    return cfg

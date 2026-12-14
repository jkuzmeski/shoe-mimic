"""Unit tests for passive MTP policy observation masking and split human+shoe MTP spring physics."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch


def test_policy_obs_invariant_to_passive_mtp_angle_and_vel(tmp_path):
    """Passive MTP angles/velocities must be zeroed in policy obs (preserving obs dim) without mutating internal state."""
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
    from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads, mimic_passive_mtp
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    passive = ("mtp_angle_r", "mtp_angle_l")
    tracked = tuple(b for b in TRACKED_BODIES[:9] if not b.startswith("toes_"))
    kin = SkeletonKinematics(tracked, "cpu", m)
    geo = MuscleGeometry(m, "cpu")

    T = 5
    root_p_np = np.zeros((T, 3), dtype=np.float64)
    root_p_np[:, 2] = 0.95
    root_q_np = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (T, 1))
    active_names = [n for n in kin.info.indep_names if n not in passive]
    clip = tmp_path / "tiny.npz"
    np.savez(
        clip,
        fps=np.array(100.0),
        root_pos=root_p_np,
        root_quat=root_q_np,
        joint_pos=np.zeros((T, len(active_names)), dtype=np.float64),
        joint_names=np.asarray(active_names),
    )
    motion = MotionLib.from_path(str(clip), kin, 0.01, "cpu", passive_joints=passive)
    root_p = motion.root_p
    root_R = motion.root_R

    heads = TrackingHeads(kin, motion, geo, lookahead=2, stride=1, passive_joints=passive)
    heads_unmasked = TrackingHeads(kin, motion, geo, lookahead=2, stride=1, passive_joints=())

    mtp_indep = [kin.info.indep_names.index(n) for n in passive]
    mtp_full = [kin.info.joint_names.index(n) for n in passive]
    active_full = [i for i in range(len(kin.info.joint_names)) if i not in mtp_full]

    B = 3
    q = torch.zeros((B, kin.num_q))
    qd = torch.zeros((B, kin.num_q))
    # Set nonzero active joint state so we verify active joints remain untouched.
    hip_idx = kin.info.indep_names.index("hip_flexion_r")
    knee_idx = kin.info.indep_names.index("knee_angle_r")
    q[:, hip_idx] = 0.25
    q[:, knee_idx] = 0.40
    qd[:, hip_idx] = -1.5
    qd[:, knee_idx] = 2.0

    # Batch rows: 0 = FR3 rest (-23.75 deg), 1 = Dev3 rest (-19.25 deg), 2 = stance push-off (-35 deg) + velocity.
    q[0, mtp_indep] = math.radians(-23.75)
    q[1, mtp_indep] = math.radians(-19.25)
    q[2, mtp_indep] = math.radians(-35.0)
    qd[0, mtp_indep] = 0.0
    qd[1, mtp_indep] = 5.0
    qd[2, mtp_indep] = -12.0

    p = root_p[:B].clone()
    R = root_R[:B].clone()
    v = torch.zeros((B, 3))
    w = torch.zeros((B, 3))
    act = torch.full((B, kin.info.num_muscles), 0.1)
    touch = torch.zeros((B, 4))
    f = torch.zeros(B, dtype=torch.long)

    ctx = StepCtx((p, R, v, w, q, qd, act, touch), f, act, act)
    jp = heads.joint_pos(ctx)
    jv = heads.joint_vel(ctx)

    # 1. Shape preserved (30D each), passive joints strictly zeroed, all rows identical (zero DC barcode).
    assert jp.shape == (B, len(kin.info.joint_names))
    assert jv.shape == (B, len(kin.info.joint_names))
    assert torch.all(jp[:, mtp_full] == 0.0)
    assert torch.all(jv[:, mtp_full] == 0.0)
    torch.testing.assert_close(jp[0], jp[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(jp[0], jp[2], atol=0.0, rtol=0.0)
    torch.testing.assert_close(jv[0], jv[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(jv[0], jv[2], atol=0.0, rtol=0.0)

    # 2. Active joints and site observations are preserved and invariant to MTP shifts.
    raw_q, raw_qd = heads.joints(ctx)
    torch.testing.assert_close(jp[:, active_full], raw_q[:, active_full], atol=0.0, rtol=0.0)
    torch.testing.assert_close(jv[:, active_full], raw_qd[:, active_full], atol=0.0, rtol=0.0)
    for fn in (heads.site_rpos, heads.site_rangles, heads.site_rvel, heads.critic_extras):
        val = fn(ctx)
        torch.testing.assert_close(val[0], val[1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(val[0], val[2], atol=0.0, rtol=0.0)

    # 3. Internal heads.joints(ctx) is unmutated so mimic_passive_mtp and physics still see true q_mtp.
    torch.testing.assert_close(
        raw_q[:, mtp_full[0]],
        torch.tensor([math.radians(-23.75), math.radians(-19.25), math.radians(-35.0)]),
        atol=1e-6, rtol=0.0,
    )
    mtp_rew = mimic_passive_mtp(heads, ctx, w_exp=10.0)
    assert mtp_rew[1] > mtp_rew[0] > mtp_rew[2]  # closer to ref=0 gets higher reward

    # 4. Non-passive heads remain untouched.
    ctx_u = StepCtx((p, R, v, w, q, qd, act, touch), f, act, act)
    torch.testing.assert_close(heads_unmasked.joint_pos(ctx_u), raw_q, atol=0.0, rtol=0.0)
    torch.testing.assert_close(heads_unmasked.joint_vel(ctx_u), raw_qd, atol=0.0, rtol=0.0)


def test_split_mtp_stiffness_resolution_and_torque_physics():
    """Split human (0 deg) + shoe (toe_rest_deg) spring yields realistic ~0.5-1.5 Nm FR3 vs Dev3 torque delta."""
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        ShoeContactCfg,
        apply_shoe_mount,
        passive_mtp_spring_torque,
        resolve_mtp_stiffness,
    )

    assert HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD == pytest.approx(15.0)

    # Explicit split resolution for FR3 and Dev3.
    k_h_fr3, k_s_fr3 = resolve_mtp_stiffness(
        human_stiffness=15.0, shoe_bending_stiffness=6.7, legacy_total_stiffness=81.7, default_joint_stiffness=30.0,
    )
    k_h_dev3, k_s_dev3 = resolve_mtp_stiffness(
        human_stiffness=15.0, shoe_bending_stiffness=10.3, legacy_total_stiffness=85.3, default_joint_stiffness=30.0,
    )
    assert (k_h_fr3, k_s_fr3) == pytest.approx((15.0, 6.7))
    assert (k_h_dev3, k_s_dev3) == pytest.approx((15.0, 10.3))

    # Legacy total fallback and default fallback.
    assert resolve_mtp_stiffness(
        human_stiffness=15.0, shoe_bending_stiffness=None, legacy_total_stiffness=25.3, default_joint_stiffness=30.0,
    ) == pytest.approx((15.0, 10.3))
    assert resolve_mtp_stiffness(
        human_stiffness=15.0, shoe_bending_stiffness=None, legacy_total_stiffness=None, default_joint_stiffness=30.0,
    ) == pytest.approx((15.0, 15.0))
    with pytest.raises(ValueError):
        resolve_mtp_stiffness(
            human_stiffness=-1.0, shoe_bending_stiffness=6.7, legacy_total_stiffness=None, default_joint_stiffness=30.0,
        )

    # apply_shoe_mount parses explicit split fields and falls back to measured_bending_stiffness_nm_rad.
    cfg = ShoeContactCfg()
    apply_shoe_mount(cfg, {
        "shoes": [
            {
                "name": "FR3", "right_artifact": "fr3_r.json", "left_artifact": "fr3_l.json",
                "right_toe_rest_deg": -23.75, "left_toe_rest_deg": -23.75,
                "measured_bending_stiffness_nm_rad": 6.7, "right_mtp_stiffness_nm_rad": 81.7,
            },
            {
                "name": "Dev3", "right_artifact": "dev3_r.json", "left_artifact": "dev3_l.json",
                "right_toe_rest_deg": -19.25, "left_toe_rest_deg": -19.25,
                "right_shoe_bending_stiffness_nm_rad": 10.3, "left_shoe_bending_stiffness_nm_rad": 10.3,
                "human_mtp_stiffness_nm_rad": 15.0,
            },
        ]
    })
    profs = cfg.profiles()
    assert profs[0].human_mtp_stiffness_nm_rad == pytest.approx(15.0)
    assert profs[0].right_shoe_bending_stiffness_nm_rad == pytest.approx(6.7)
    assert profs[1].right_shoe_bending_stiffness_nm_rad == pytest.approx(10.3)

    # First-principles stance push-off torque check (-30 deg to -35 deg).
    rest_fr3 = math.radians(-23.75)
    rest_dev3 = math.radians(-19.25)
    for deg in (-30.0, -32.0, -35.0):
        q = math.radians(deg)
        tau_fr3 = passive_mtp_spring_torque(q, rest_fr3, k_h_fr3, k_s_fr3)
        tau_dev3 = passive_mtp_spring_torque(q, rest_dev3, k_h_dev3, k_s_dev3)
        delta = tau_dev3 - tau_fr3
        assert 8.0 <= tau_fr3 <= 12.0
        assert 9.0 <= tau_dev3 <= 13.0
        assert 0.8 <= delta <= 1.6, f"Expected realistic FR3->Dev3 delta at {deg} deg, got {delta:.2f} Nm"

    # Pure toe_rest_deg ablation (-23.75 -> -19.25 deg with identical k_shoe=6.7): delta is ~0.53 Nm, not +6.4 Nm!
    q32 = math.radians(-32.0)
    delta_rest_only = (
        passive_mtp_spring_torque(q32, rest_dev3, 15.0, 6.7)
        - passive_mtp_spring_torque(q32, rest_fr3, 15.0, 6.7)
    )
    assert delta_rest_only == pytest.approx(6.7 * math.radians(4.5), abs=1e-6)
    assert delta_rest_only < 0.6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Digital Shoe passive MTP physics test")
def test_split_mtp_swing_cradle_stance_torque_and_policy_obs_in_sim(tmp_path):
    """End-to-end CUDA check: zero policy obs DC barcode, swing cradling at toe_rest_deg, and exact split stance torque."""
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeProfileCfg, passive_mtp_spring_torque
    from test_passive_mtp_reset import _make_pose_frames, _write_synthetic_plantar_mesh, _write_synthetic_shoe

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", model)

    root_pos, root_quat, joint_pos, joint_names = _make_pose_frames(model, shoe_r)
    # Pad with 12 extra upright swing frames so a 10-step (100 ms = 200 substep) mid-air swing test never terminates.
    pad = 12
    root_pos = np.concatenate((root_pos, np.repeat(root_pos[:1], pad, axis=0)), axis=0)
    root_quat = np.concatenate((root_quat, np.repeat(root_quat[:1], pad, axis=0)), axis=0)
    joint_pos = np.concatenate((joint_pos, np.repeat(joint_pos[:1], pad, axis=0)), axis=0)
    n_clip = len(root_pos)
    clip_fr3 = tmp_path / "FR3_run.npz"
    clip_dev3 = tmp_path / "Dev3_run.npz"
    for p in (clip_fr3, clip_dev3):
        np.savez(p, fps=np.array(100.0), root_pos=root_pos, root_quat=root_quat,
                 joint_pos=joint_pos, joint_names=joint_names)
    clip_list = tmp_path / "clips.txt"
    clip_list.write_text(f"{clip_fr3}\n{clip_dev3}\n", encoding="utf-8")

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    cfg.scene.num_envs = 2
    cfg.auto_reset = False
    cmd_cfg = cfg.commands["motion"]
    cmd_cfg.motion_file = str(clip_list)
    cmd_cfg.sampling_mode = "start"
    cmd_cfg.compile = False
    cmd_cfg.shoes.shoes = (
        ShoeProfileCfg(
            name="FR3", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-23.75, left_toe_rest_deg=-23.75,
            human_mtp_stiffness_nm_rad=15.0,
            right_shoe_bending_stiffness_nm_rad=6.7, left_shoe_bending_stiffness_nm_rad=6.7,
        ),
        ShoeProfileCfg(
            name="Dev3", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-19.25, left_toe_rest_deg=-19.25,
            human_mtp_stiffness_nm_rad=15.0,
            right_shoe_bending_stiffness_nm_rad=10.3, left_shoe_bending_stiffness_nm_rad=10.3,
        ),
    )

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    cmd = env.command_manager.get_term("motion")
    sc = cmd.shoe_contact
    mtp_qadr = [int(cmd.robot.indexing.joint_q_adr[cmd.robot.joint_names.index(n)]) for n in ("mtp_angle_r", "mtp_angle_l")]
    mtp_vadr = [int(cmd.robot.indexing.joint_v_adr[cmd.robot.joint_names.index(n)]) for n in ("mtp_angle_r", "mtp_angle_l")]
    mtp_jid = [int(cmd.robot.indexing.joint_ids[cmd.robot.joint_names.index(n)]) for n in ("mtp_angle_r", "mtp_angle_l")]

    # Verify MuJoCo model got ONLY shoe bending stiffness on jnt_stiffness, with human_spring on _ToeSurface.
    assert float(env.sim.model.jnt_stiffness[0, mtp_jid[0]]) == pytest.approx(6.7, abs=1e-5)
    assert float(env.sim.model.jnt_stiffness[1, mtp_jid[0]]) == pytest.approx(10.3, abs=1e-5)
    assert sc._groups[0].moving_toes[0].surface.human_spring == pytest.approx(15.0)
    assert sc._groups[1].moving_toes[0].surface.human_spring == pytest.approx(15.0)
    assert sc._groups[0].moving_toes[0].surface.human_springref == pytest.approx(0.0)

    env_ids = torch.tensor([0, 1], dtype=torch.long, device="cuda:0")
    swing_frames = torch.tensor([6, n_clip + 6], dtype=torch.long, device="cuda:0")
    zero_act = torch.zeros((2, cmd.info.num_muscles), device="cuda:0")

    # (a) Policy obs is 347D and strictly invariant to the 4.5 deg FR3 vs Dev3 toe_rest_deg difference at rest!
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, swing_frames)
    env.sim.forward()
    q_mtp = env.sim.data.qpos[:, mtp_qadr]
    expected_rest = torch.deg2rad(torch.tensor([[-23.75, -23.75], [-19.25, -19.25]], device="cuda:0"))
    torch.testing.assert_close(q_mtp, expected_rest, atol=1e-5, rtol=0)

    obs = env.observation_manager.compute()
    pol = obs["policy"]
    assert pol.shape == (2, 347)
    torch.testing.assert_close(pol[0], pol[1], atol=1e-6, rtol=0.0)

    # (b) Swing cradling: after 10 control steps (100 ms = 200 physics substeps) in mid-air, toes stay cradled cleanly
    #     at toe_rest_deg without drooping toward 0 deg or triggering stop_hit/invalid!
    for _ in range(10):
        env.step(zero_act)
    q_after_swing = env.sim.data.qpos[:, mtp_qadr]
    err_deg = torch.rad2deg((q_after_swing - expected_rest).abs()).max().item()
    assert err_deg < 0.5, f"Toes drooped/floated in swing by {err_deg:.2f} deg (got {torch.rad2deg(q_after_swing)})"
    assert not bool(sc.invalid.any())
    assert not bool(sc.force_limited.any())
    assert float(sc.stop_hit.max()) == 0.0

    # (c) Stance dorsiflexion split torque: at identical q_mtp = -32 deg in mid-air (zero external ground torque),
    #     total restoring spring torque (qfrc_applied + MuJoCo shoe spring) matches exact split human+shoe physics!
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, swing_frames)
    q_test_rad = math.radians(-32.0)
    env.sim.data.qpos[:, mtp_qadr] = q_test_rad
    env.sim.data.qvel[:, mtp_vadr] = 0.0
    env.sim.forward()
    sc.apply(sync_kinematics=True, record_end_of_step=False)
    qfrc_app = env.sim.data.qfrc_applied[:, mtp_vadr[0]].cpu().numpy()
    tau_shoe_fr3 = -6.7 * (q_test_rad - math.radians(-23.75))
    tau_shoe_dev3 = -10.3 * (q_test_rad - math.radians(-19.25))
    total_fr3 = float(qfrc_app[0]) + tau_shoe_fr3
    total_dev3 = float(qfrc_app[1]) + tau_shoe_dev3
    exp_fr3 = passive_mtp_spring_torque(q_test_rad, math.radians(-23.75), 15.0, 6.7)
    exp_dev3 = passive_mtp_spring_torque(q_test_rad, math.radians(-19.25), 15.0, 10.3)
    assert total_fr3 == pytest.approx(exp_fr3, abs=1e-4)
    assert total_dev3 == pytest.approx(exp_dev3, abs=1e-4)
    assert (total_dev3 - total_fr3) == pytest.approx(exp_dev3 - exp_fr3, abs=1e-4)
    assert 1.0 <= (total_dev3 - total_fr3) <= 1.6

    # (d) Steep push-off reset clears the floor cleanly with zero force_limited / invalid explosions.
    push_frames = torch.tensor([2, n_clip + 2], dtype=torch.long, device="cuda:0")
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, push_frames)
    env.sim.forward()
    env.step(zero_act)
    assert not bool(sc.force_limited.any()), f"Step 0 force_limited on push-off: touch={sc.touch}"
    assert not bool(sc.invalid.any())


def _write_periodic_treadmill_clip(path, n_frames: int, active_names: list[str], speed_mps: float = 3.5):
    """Write a smooth periodic steady-state treadmill clip (100 Hz) of length ``n_frames``."""
    t = np.arange(n_frames, dtype=np.float64) * 0.01
    root_pos = np.zeros((n_frames, 3), dtype=np.float64)
    root_pos[:, 0] = speed_mps * t
    root_pos[:, 2] = 0.92 + 0.03 * np.sin(2.0 * np.pi * t / 0.70)
    root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n_frames, 1))
    joint_pos = np.zeros((n_frames, len(active_names)), dtype=np.float64)
    if "hip_flexion_r" in active_names:
        joint_pos[:, active_names.index("hip_flexion_r")] = 0.35 * np.sin(2.0 * np.pi * t / 0.70)
    if "knee_angle_r" in active_names:
        joint_pos[:, active_names.index("knee_angle_r")] = 0.40 + 0.30 * np.cos(2.0 * np.pi * t / 0.70)
    np.savez(
        path,
        fps=np.array(100.0),
        root_pos=root_pos,
        root_quat=root_quat,
        joint_pos=joint_pos,
        joint_names=np.asarray(active_names),
    )


def test_goal_clip_phase_mask_invariant_to_clip_length(tmp_path):
    """Disabling clip phase preserves goal_dim=127 and makes goal bit-identical across 40 s vs 20 s clips."""
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
    from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    passive = ("mtp_angle_r", "mtp_angle_l")
    tracked = tuple(b for b in TRACKED_BODIES[:9] if not b.startswith("toes_"))
    kin = SkeletonKinematics(tracked, "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    active_names = [n for n in kin.info.indep_names if n not in passive]

    clip_40s = tmp_path / "run_40s.npz"
    clip_20s = tmp_path / "run_20s.npz"
    _write_periodic_treadmill_clip(clip_40s, 4001, active_names)
    _write_periodic_treadmill_clip(clip_20s, 2001, active_names)

    ml_40 = MotionLib.from_path(str(clip_40s), kin, 0.01, "cpu", bin_frames=100, passive_joints=passive)
    ml_20 = MotionLib.from_path(str(clip_20s), kin, 0.01, "cpu", bin_frames=100, passive_joints=passive)

    h40_off = TrackingHeads(kin, ml_40, geo, lookahead=5, stride=20, passive_joints=passive, include_phase=False)
    h20_off = TrackingHeads(kin, ml_20, geo, lookahead=5, stride=20, passive_joints=passive, include_phase=False)
    h40_on = TrackingHeads(kin, ml_40, geo, lookahead=5, stride=20, passive_joints=passive, include_phase=True)
    h20_on = TrackingHeads(kin, ml_20, geo, lookahead=5, stride=20, passive_joints=passive, include_phase=True)

    assert h40_off.goal_dim() == 127
    assert h20_off.goal_dim() == 127
    assert h40_on.goal_dim() == 127

    # Matching interior frames where 4*stride=80 lookahead stays before clip_end of the 20 s clip.
    frames = torch.tensor([0, 50, 500, 1200, 1900], dtype=torch.long)
    g40_off = h40_off.goal(StepCtx((), frames))
    g20_off = h20_off.goal(StepCtx((), frames))
    assert g40_off.shape == (5, 127)
    assert torch.all(g40_off[:, -1] == 0.0)
    assert torch.all(g20_off[:, -1] == 0.0)
    torch.testing.assert_close(g40_off, g20_off, atol=0.0, rtol=0.0)

    # Also verify arbitrary 2D batch/history frame shapes.
    f2d = torch.tensor([[10, 100, 500], [700, 1100, 1850]], dtype=torch.long)
    g40_2d = h40_off.goal(StepCtx((), f2d))
    g20_2d = h20_off.goal(StepCtx((), f2d))
    assert g40_2d.shape == (2, 3, 127)
    torch.testing.assert_close(g40_2d, g20_2d, atol=0.0, rtol=0.0)

    # With include_phase=True, the trailing phase diverges by 2x (t/40 vs t/20) while lookahead stays identical.
    g40_on = h40_on.goal(StepCtx((), frames))
    g20_on = h20_on.goal(StepCtx((), frames))
    torch.testing.assert_close(g40_on[:, :-1], g20_on[:, :-1], atol=0.0, rtol=0.0)
    assert float(g20_on[3, -1] / g40_on[3, -1]) == pytest.approx(4001.0 / 2001.0, rel=1e-5)


def test_motion_command_long_clip_bin_sampling_and_resets(tmp_path):
    """MotionCommand handles 40 s multi-shoe clips, 15 s episodes, include_phase=False, and shoe-strict bin sampling."""
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg

    model = get_spec(locomotion=True).compile()
    from muscle_supermimic.assets.robots.model_info import ModelInfo

    active_names = list(ModelInfo(model).indep_names)
    fr3_dir = tmp_path / "FR3"
    dev3_dir = tmp_path / "Dev3"
    fr3_dir.mkdir()
    dev3_dir.mkdir()
    clip_fr3 = fr3_dir / "FR3_1.npz"
    clip_dev3 = dev3_dir / "Dev3_1.npz"
    _write_periodic_treadmill_clip(clip_fr3, 4001, active_names, speed_mps=3.5)
    _write_periodic_treadmill_clip(clip_dev3, 4001, active_names, speed_mps=3.5)
    clip_list = tmp_path / "long_clips.txt"
    clip_list.write_text(f"{clip_fr3}\n{clip_dev3}\n", encoding="utf-8")

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    cfg.scene.num_envs = 8
    cfg.episode_length_s = 15.0
    cmd_cfg = cfg.commands["motion"]
    cmd_cfg.motion_file = str(clip_list)
    cmd_cfg.bin_seconds = 1.0
    cmd_cfg.bin_fix = True
    cmd_cfg.include_phase = False
    cmd_cfg.compile = False

    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    cmd = env.command_manager.get_term("motion")
    m = cmd.motion

    # 1. Plumb-through of include_phase=False and 40 s clip metadata (41 bins/clip, exact belt speed).
    assert cmd.heads.include_phase is False
    assert cmd.command.shape == (8, cmd.heads.goal_dim())
    assert torch.all(cmd.command[:, -1] == 0.0)
    assert m.num_bins == 82
    torch.testing.assert_close(m.clip_velocity_xy[:, 0], torch.tensor([3.5, 3.5]), atol=1e-4, rtol=0.0)

    # 2. Both eager and masked reset sampling stay strictly within [clip_start, clip_end) for 40 s clips.
    env_ids = torch.arange(8, dtype=torch.long)
    for _ in range(20):
        f_e, b_e = cmd.sample_frames(8, env_ids=env_ids)
        c_e = m.clip_id[f_e]
        assert bool(((f_e >= m.clip_start[c_e]) & (f_e < m.clip_end[c_e])).all())
        assert bool(((b_e >= 0) & (b_e < m.num_bins)).all())

        f_m, b_m = cmd.sample_frames_masked(torch.tensor(True))
        c_m = m.clip_id[f_m]
        assert bool(((f_m >= m.clip_start[c_m]) & (f_m < m.clip_end[c_m])).all())
        assert bool(((b_m >= 0) & (b_m < m.num_bins)).all())

    # 3. Multi-shoe bin-mask sampling never crosses shoe boundaries even under extreme probability skew.
    cmd.clip_shoe_id = torch.tensor([0, 1], dtype=torch.long)
    cmd.env_shoe_id = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    bin_shoe = cmd.clip_shoe_id[m.bin_clip]
    shoe_match = bin_shoe[None, :] == torch.arange(2)[:, None]
    cmd._shoe_bin_mask = shoe_match.float()
    cmd._shoe_max_bin = torch.where(shoe_match, torch.arange(m.num_bins)[None, :], -1).amax(dim=1)
    assert cmd._shoe_max_bin.tolist() == [40, 81]

    skew_probs = torch.full((m.num_bins,), 1e-9)
    skew_probs[40] = 0.5  # Concentrate nearly all shoe-0 probability on its last bin before the flat tail.
    skew_probs[41] = 0.5  # Concentrate nearly all shoe-1 probability on its first bin after the leading zeros.
    for _ in range(50):
        bins = cmd._sample_bins_from_probs(skew_probs, None, 8, use_multinomial=False)
        assert torch.equal(bin_shoe[bins], cmd.env_shoe_id)

    # 4. Unbiased return bootstrap on both 15 s (1500-step) and 1-step tail episodes.
    g = cmd.cfg.gamma
    r_const = 0.5 * cmd.max_step_reward
    T = torch.tensor([1500, 1, 1500, 1, 1500, 1, 1500, 1], dtype=torch.long)
    cmd.start_bin = torch.tensor([0, 40, 1, 81, 2, 40, 3, 81], dtype=torch.long)
    cmd.ep_ret = r_const * T.float()
    cmd.ep_disc_ret = r_const * (1.0 - g ** T.float()) / (1.0 - g)
    cmd.bin_G.zero_()
    done = torch.ones(8, dtype=torch.bool)
    terminated = torch.zeros(8, dtype=torch.bool)
    cmd.finish_episodes_masked(done, terminated, T)
    expected_G = 0.2 * (r_const / (1.0 - g))
    assert torch.isfinite(cmd.bin_G).all()
    for b in (0, 40, 1, 81):
        assert float(cmd.bin_G[b]) == pytest.approx(expected_G, rel=1e-4)


def test_evaluate_restores_include_phase_from_env_yaml(tmp_path):
    """evaluate._apply_env_yaml_rewards must restore include_phase from params/env.yaml."""
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.scripts.evaluate import _apply_env_yaml_rewards

    env_yaml = tmp_path / "env.yaml"
    env_yaml.write_text("commands:\n  motion:\n    include_phase: false\n    compliant_tendons: true\n", encoding="utf-8")

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    assert cfg.commands["motion"].include_phase is True
    assert cfg.commands["motion"].compliant_tendons is False
    _apply_env_yaml_rewards(cfg, env_yaml)
    assert cfg.commands["motion"].include_phase is False
    assert cfg.commands["motion"].compliant_tendons is True


def test_root_pos_dev_z_only_and_evaluate_build(tmp_path, monkeypatch):
    """z_only=False kills on >1.0 m XY drift; z_only=True ignores 2.0 m XY drift while killing real falls (|dz| > 0.35 m)."""
    from types import SimpleNamespace

    import mjlab.envs
    import mjlab.rl
    import mjlab.tasks.registry

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
    from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads, bad_root_pos_dev
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry
    from muscle_supermimic.tasks.tracking.mdp.terminations import bad_root_pos_dev as term_bad_root_pos_dev
    from muscle_supermimic.tasks.tracking.scripts import evaluate as eval_script

    m = get_spec(locomotion=True).compile()
    kin = SkeletonKinematics(TRACKED_BODIES[:9], "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m).indep_names))
    ml = MotionLib.from_path(str(clip), kin, 0.01, "cpu")
    h = TrackingHeads(kin, ml, geo)

    f = torch.tensor([5, 5, 5], dtype=torch.long)
    p_ref, R, v, w, q, qd = ml.ref_state(f)
    act = torch.zeros((3, kin.info.num_muscles))
    touch = torch.zeros((3, 4))

    # Row 0: upright reference; Row 1: 2.0 m sideways XY drift, upright (dz = -0.03 m); Row 2: real fall (dz = -0.40 m).
    p = p_ref.clone()
    p[1, 0] += 1.5
    p[1, 1] -= 1.4
    p[1, 2] -= 0.03
    p[2, 2] -= 0.40
    ctx = StepCtx((p, R, v, w, q, qd, act, touch), f)
    fake_cmd = SimpleNamespace(heads=h, transition_ctx=lambda: ctx)
    fake_env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _name: fake_cmd))

    # (a) Default training behavior (z_only=False, threshold=1.0): kills row 1 (>1.0 m XY drift), passes row 0 & row 2 (<1.0 m).
    assert bad_root_pos_dev(h, ctx, threshold=1.0, z_only=False).tolist() == [False, True, False]
    assert term_bad_root_pos_dev(fake_env, "motion", threshold=1.0, soft_width=0.1).tolist() == [False, True, False]

    # (b) Eval fall-only behavior (z_only=True, threshold=0.35): survives 2.0 m upright XY drift, kills real fall!
    assert bad_root_pos_dev(h, ctx, threshold=0.35, z_only=True).tolist() == [False, False, True]
    assert term_bad_root_pos_dev(fake_env, "motion", threshold=0.35, soft_width=0.1, z_only=True).tolist() == [
        False,
        False,
        True,
    ]

    # Soft mode also stays finite and smooth with gradients.
    pg = p.clone().requires_grad_()
    soft = bad_root_pos_dev(h, StepCtx((pg, R, v, w, q, qd, act, touch), f), threshold=0.35, soft_width=0.05, z_only=True)
    soft.sum().backward()
    assert torch.isfinite(soft).all() and torch.isfinite(pg.grad).all()
    assert float(pg.grad[2, 2].abs()) > 0.0 and float(pg.grad[1, :2].abs().max()) == 0.0

    # (c) evaluate.py:build enables z_only=True, threshold=0.35 on root_pos_dev while leaving training cfg untouched.
    task = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP-Metabolic"
    captured: dict[str, object] = {}

    def _fake_env(*, cfg, device):
        captured["cfg"] = cfg
        captured["device"] = device
        return SimpleNamespace(cfg=cfg)

    monkeypatch.setattr(mjlab.envs, "ManagerBasedRlEnv", _fake_env)
    monkeypatch.setattr(mjlab.rl, "RslRlVecEnvWrapper", lambda env: env)
    monkeypatch.setattr(mjlab.tasks.registry, "load_runner_cls", lambda _t: lambda env, rl_cfg, device: SimpleNamespace(cmd=None))
    monkeypatch.setattr(eval_script, "_attach_grf_targets", lambda cmd, path: None)

    eval_script.build(task, str(clip), device="cpu")
    eval_rp = captured["cfg"].terminations["root_pos_dev"]
    assert eval_rp.params["z_only"] is True
    assert eval_rp.params["threshold"] == pytest.approx(0.35)
    assert eval_rp.func(fake_env, **eval_rp.params).tolist() == [False, False, True]
    analytic_params = {k: v for k, v in eval_rp.params.items() if k not in ("command_name", "soft_width")}
    assert eval_rp.func.analytic(h, ctx, **analytic_params).tolist() == [False, False, True]

    # Training task config remains unchanged (z_only absent/False, threshold=1.0).
    train_rp = mjlab.tasks.registry.load_env_cfg(task).terminations["root_pos_dev"]
    assert not train_rp.params.get("z_only", False)
    assert train_rp.params["threshold"] == pytest.approx(1.0)

    # (d) evaluate.py:build also configures motion_end tail_frames=2*stride (max 3%) without mutating shared obs params or training cfg.
    eval_me = captured["cfg"].terminations["motion_end"]
    assert eval_me.params["tail_frames"] == 40
    assert eval_me.params["max_tail_frac"] == pytest.approx(0.03)
    assert "tail_frames" not in captured["cfg"].observations["policy"].terms["root_pos"].params
    train_me = mjlab.tasks.registry.load_env_cfg(task).terminations["motion_end"]
    assert train_me.params.get("tail_frames", 0) == 0


def test_motion_end_tail_frames_caps_at_max_tail_frac():
    """motion_end(tail_frames=40, max_tail_frac=0.03) trims 40 frames on long clips, 18 on 6s, 0 on tiny clips; default=0 unchanged."""
    from types import SimpleNamespace

    from muscle_supermimic.tasks.tracking.mdp.terminations import motion_end

    # 3 clips: 3934 frames (40s), 600 frames (6s), 30 frames (unit test).
    clip_len = torch.tensor([3934, 600, 30], dtype=torch.long)
    clip_start = torch.tensor([0, 3934, 4534], dtype=torch.long)
    clip_end = clip_start + clip_len - 1
    clip_id = torch.cat([torch.full((int(n),), i, dtype=torch.long) for i, n in enumerate(clip_len)])
    motion = SimpleNamespace(clip_len=clip_len, clip_start=clip_start, clip_end=clip_end, clip_id=clip_id)

    def _run(f_vals, **kw):
        cmd = SimpleNamespace(motion=motion, f=torch.tensor(f_vals, dtype=torch.long))
        env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _n: cmd))
        return motion_end(env, "motion", **kw).tolist()

    # Exact trimmed ends: clip 0 -> end-40 (3893), clip 1 -> end-18 (4515), clip 2 -> end-0 (4563).
    ends = clip_end.tolist()
    assert _run([ends[0] - 42, ends[1] - 20, ends[2] - 2], tail_frames=40, max_tail_frac=0.03) == [False, False, False]
    assert _run([ends[0] - 41, ends[1] - 19, ends[2] - 1], tail_frames=40, max_tail_frac=0.03) == [True, True, True]
    # Training default (tail_frames=0) does NOT trigger at end-41 or end-19.
    assert _run([ends[0] - 41, ends[1] - 19, ends[2] - 1]) == [False, False, True]


def test_v34_foot_pitch_and_controlled_qpos_rewards_and_env_yaml_restore(tmp_path):
    """v34 controlled_only mimic_qpos + calcn_forefoot_offset_m mimic_rpos + foot_weight mimic_rquat sharply penalize +23 deg ankle error while preserving defaults & passive MTP invariance."""
    import math
    from types import SimpleNamespace

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import (
        TRACKED_BODIES,
        mshuman700_flat_tracking_env_cfg,
    )
    from muscle_supermimic.tasks.tracking.mdp import heads as H
    from muscle_supermimic.tasks.tracking.mdp import rewards as R
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry
    from muscle_supermimic.tasks.tracking.scripts.evaluate import _apply_env_yaml_rewards

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    tracked = tuple(n for n in TRACKED_BODIES[:9] if not n.startswith("toes_"))
    kin = SkeletonKinematics(tracked, "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    passive = ("mtp_angle_r", "mtp_angle_l")
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m).indep_names))
    ml = MotionLib.from_path(str(clip), kin, 0.01, "cpu")
    h = H.TrackingHeads(kin, ml, geo, passive_joints=passive)
    assert len(h.controlled_indep_idx) == 12

    f = torch.tensor([5], dtype=torch.long)
    p_ref, R_ref, v_ref, w_ref, q_ref, qd_ref = ml.ref_state(f)
    act = torch.zeros((1, kin.info.num_muscles))
    touch = torch.zeros((1, 4))
    ai = kin.info.indep_names.index("ankle_angle_r")
    mi = kin.info.indep_names.index("mtp_angle_r")

    ctx_ref = H.StepCtx((p_ref, R_ref, v_ref, w_ref, q_ref, qd_ref, act, touch), f)
    q_ank = q_ref.clone()
    q_ank[:, ai] += math.radians(23.0)
    ctx_ank = H.StepCtx((p_ref, R_ref, v_ref, w_ref, q_ank, qd_ref, act, touch), f)

    q_mtp = q_ref.clone()
    q_mtp[:, mi] += math.radians(15.0)
    ctx_mtp = H.StepCtx((p_ref, R_ref, v_ref, w_ref, q_mtp, qd_ref, act, touch), f)

    # 1. Exact 1.0 at reference AND exact invariance to passive MTP angle (zero shoe toe_rest leakage!).
    assert float(H.mimic_qpos(h, ctx_ref, w_exp=10.0, controlled_only=True)) == pytest.approx(1.0, abs=1e-6)
    assert float(H.mimic_qpos(h, ctx_mtp, w_exp=10.0, controlled_only=True)) == pytest.approx(1.0, abs=1e-6)
    assert float(H.mimic_rpos(h, ctx_ref, w_exp=100.0, calcn_forefoot_offset_m=0.18)) == pytest.approx(1.0, abs=1e-6)
    assert float(H.mimic_rpos(h, ctx_mtp, w_exp=100.0, calcn_forefoot_offset_m=0.18)) == pytest.approx(1.0, abs=1e-6)

    # 2. Backward-compatible defaults match explicit False / 0.0 bit-for-bit.
    torch.testing.assert_close(
        H.mimic_qpos(h, ctx_ank, w_exp=5.0), H.mimic_qpos(h, ctx_ank, w_exp=5.0, controlled_only=False), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        H.mimic_rpos(h, ctx_ank, w_exp=100.0), H.mimic_rpos(h, ctx_ank, w_exp=100.0, calcn_forefoot_offset_m=0.0), atol=0.0, rtol=0.0
    )

    # 3. Sharp foot-strike sensitivity at +23 deg ankle error: v34 weighted loss > 5x v33 (~2.2 vs ~0.40).
    loss_qpos_v33 = 3.0 * (1.0 - float(H.mimic_qpos(h, ctx_ank, w_exp=5.0, controlled_only=False)))
    loss_qpos_v34 = 3.0 * (1.0 - float(H.mimic_qpos(h, ctx_ank, w_exp=10.0, controlled_only=True)))
    loss_rpos_v33 = 4.0 * (1.0 - float(H.mimic_rpos(h, ctx_ank, w_exp=100.0, calcn_forefoot_offset_m=0.0)))
    loss_rpos_v34 = 4.0 * (1.0 - float(H.mimic_rpos(h, ctx_ank, w_exp=100.0, calcn_forefoot_offset_m=0.18)))
    loss_rquat_v33 = 1.5 * (1.0 - float(H.mimic_rquat(h, ctx_ank, w_exp=15.0, foot_weight=1.75)))
    loss_rquat_v34 = 3.0 * (1.0 - float(H.mimic_rquat(h, ctx_ank, w_exp=15.0, foot_weight=6.0)))
    assert loss_qpos_v34 > 3.5 * loss_qpos_v33
    assert loss_rpos_v34 > 4.0 * loss_rpos_v33
    assert loss_rquat_v34 > 5.0 * loss_rquat_v33
    assert (loss_qpos_v34 + loss_rpos_v34 + loss_rquat_v34) > 2.0

    # 4. Rewards wrappers + gradients through ankle angle are finite and nonzero.
    qg = q_ank.clone().requires_grad_()
    ctx_g = H.StepCtx((p_ref, R_ref, v_ref, w_ref, qg, qd_ref, act, touch), f)
    fake_cmd = SimpleNamespace(heads=h, transition_ctx=lambda: ctx_g)
    fake_env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _n: fake_cmd))
    val = R.mimic_qpos(fake_env, "motion", w_exp=10.0, controlled_only=True) + R.mimic_rpos(
        fake_env, "motion", w_exp=100.0, calcn_forefoot_offset_m=0.18
    )
    val.sum().backward()
    assert torch.isfinite(qg.grad).all() and float(qg.grad[0, ai].abs()) > 0.1

    # 5. evaluate.py:_apply_env_yaml_rewards restores all v34 reward params cleanly.
    env_yaml = tmp_path / "env_v34.yaml"
    env_yaml.write_text(
        "rewards:\n"
        "  mimic_qpos:\n"
        "    weight: 3.0\n"
        "    params:\n"
        "      command_name: motion\n"
        "      w_exp: 10.0\n"
        "      controlled_only: true\n"
        "  mimic_rpos:\n"
        "    weight: 4.0\n"
        "    params:\n"
        "      command_name: motion\n"
        "      w_exp: 100.0\n"
        "      calcn_forefoot_offset_m: 0.18\n"
        "  mimic_rquat:\n"
        "    weight: 3.0\n"
        "    params:\n"
        "      command_name: motion\n"
        "      w_exp: 15.0\n"
        "      foot_weight: 6.0\n",
        encoding="utf-8",
    )
    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    _apply_env_yaml_rewards(cfg, env_yaml)
    assert cfg.rewards["mimic_qpos"].params["controlled_only"] is True
    assert cfg.rewards["mimic_qpos"].params["w_exp"] == pytest.approx(10.0)
    assert cfg.rewards["mimic_rpos"].params["calcn_forefoot_offset_m"] == pytest.approx(0.18)
    assert cfg.rewards["mimic_rquat"].weight == pytest.approx(3.0)
    assert cfg.rewards["mimic_rquat"].params["foot_weight"] == pytest.approx(6.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Digital Shoe v37 wiring test")
def test_v37_outsole_stiffness_and_two_body_toe_hinge_wired_in_shoe_contact(tmp_path):
    """Verify ShoeContact wires outsole_shear_stiffness_pa_per_m, 2-body toe hinge, and carried==normal on CUDA."""
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeContactCfg, apply_shoe_mount
    from test_passive_mtp_reset import _make_pose_frames, _write_synthetic_plantar_mesh, _write_synthetic_shoe

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", model)

    root_pos, root_quat, joint_pos, joint_names = _make_pose_frames(model, shoe_r)
    clip = tmp_path / "run.npz"
    np.savez(clip, fps=np.array(100.0), root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos, joint_names=joint_names)

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cmd_cfg = cfg.commands["motion"]
    cmd_cfg.motion_file = str(clip)
    cmd_cfg.sampling_mode = "start"
    cmd_cfg.compile = False
    apply_shoe_mount(cmd_cfg.shoes, {
        "right_artifact": str(shoe_r), "left_artifact": str(shoe_l),
        "right_plantar_mesh": str(mesh_r), "left_plantar_mesh": str(mesh_l),
        "right_offset_m": (0.0, 0.0, 0.0), "left_offset_m": (0.0, 0.0, 0.0),
        "right_pitch_deg": 0.0, "left_pitch_deg": 0.0,
        "right_toe_rest_deg": -20.0, "left_toe_rest_deg": -20.0,
        "human_mtp_stiffness_nm_rad": 15.0,
        "right_shoe_bending_stiffness_nm_rad": 0.0, "left_shoe_bending_stiffness_nm_rad": 0.0,
        "outsole_shear_stiffness_pa_per_m": 6.0e7,
    })

    # Verify multi-shoe apply_shoe_mount propagates outsole_shear_stiffness_pa_per_m cleanly too.
    ms_cfg = ShoeContactCfg()
    apply_shoe_mount(ms_cfg, {
        "shoes": [
            {"name": "A", "right_artifact": str(shoe_r), "left_artifact": str(shoe_l), "outsole_shear_stiffness_pa_per_m": 6.0e7},
            {"name": "B", "right_artifact": str(shoe_r), "left_artifact": str(shoe_l)},
        ],
        "outsole_shear_stiffness_pa_per_m": 5.0e7,
    })
    assert [p.outsole_shear_stiffness_pa_per_m for p in ms_cfg.profiles()] == pytest.approx([6.0e7, 5.0e7])

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    cmd = env.command_manager.get_term("motion")
    sc = cmd.shoe_contact
    assert sc.mat_props.shape == (1, 2, 14)
    assert float(sc.mat_props[0, 0, -1]) == pytest.approx(0.6)

    expected_limit = 16.0 * float(env.sim.mj_model.body_mass.sum() * abs(env.sim.mj_model.opt.gravity[2]))
    for _, bed, _, _ in sc._groups[0].feet:
        assert bed.bed.has_toe_hinge == 0
        assert bed.bed.outsole_shear_stiffness == pytest.approx(6.0e7)
        assert bed.bed.bristle_time == pytest.approx(env.physics_dt)
        assert bed.bed.ground_force_limit == pytest.approx(expected_limit, rel=1e-4)

    # Verify rigid bed + plantar LUT updates on_toe and applies negative (dorsiflexing) MTP effort under push-off.
    env_ids = torch.tensor([0], dtype=torch.long, device="cuda:0")
    mtp_qadr = int(cmd.robot.indexing.joint_q_adr[cmd.robot.joint_names.index("mtp_angle_r")])
    mtp_vadr = int(cmd.robot.indexing.joint_v_adr[cmd.robot.joint_names.index("mtp_angle_r")])
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, torch.tensor([2], dtype=torch.long, device="cuda:0"))
    env.sim.data.qpos[:, mtp_qadr] = math.radians(-10.0)
    env.sim.data.qvel[:, mtp_vadr] = 0.0
    env.sim.forward()
    sc.apply(sync_kinematics=True, record_end_of_step=False)
    bed_r = sc._groups[0].feet[0][1].bed
    toe_r = sc._groups[0].moving_toes[0]
    assert int(toe_r.on_toe.numpy().sum()) > 0
    assert float(bed_r.normal_force.numpy()[0]) > 0.0
    assert float(bed_r.carried_force.numpy()[0]) == pytest.approx(float(bed_r.normal_force.numpy()[0]), rel=2e-2)
    assert float(sc.applied_effort[0, mtp_vadr]) < 0.0


def test_v38_flight_root_z_and_mimic_foot_ori_rewards(tmp_path):
    """v38 flight-weighted mimic_root_pos + world-frame mimic_foot_ori: parity, gradients, pelvis-tilt invariance, 2D imagination shapes, and env_yaml restore."""
    import math
    from types import SimpleNamespace

    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import (
        TRACKED_BODIES,
        mshuman700_flat_tracking_env_cfg,
    )
    from muscle_supermimic.tasks.tracking.mdp import heads as H
    from muscle_supermimic.tasks.tracking.mdp import rewards as R
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry
    from muscle_supermimic.tasks.tracking.scripts.evaluate import _apply_env_yaml_rewards
    from muscle_supermimic.utils.rotations import quat_to_mat

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    tracked = tuple(n for n in TRACKED_BODIES[:9] if not n.startswith("toes_"))
    kin = SkeletonKinematics(tracked, "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    indep_names = list(ModelInfo(m).indep_names)

    # Synthetic 40-frame clip with explicit stance [0..14], double-flight [15..24], stance [25..39].
    clip = tmp_path / "run_grf.npz"
    _write_periodic_treadmill_clip(clip, 40, indep_names)
    with np.load(clip, allow_pickle=False) as base:
        payload = {k: base[k] for k in base.files}
    grf_z = np.zeros((40, 2), dtype=np.float32)
    grf_valid = np.zeros((40, 2), dtype=bool)
    grf_z[:15, 0] = 1200.0
    grf_valid[:15, 0] = True
    grf_z[25:, 1] = 1200.0
    grf_valid[25:, 1] = True
    payload["grf_z_n"] = grf_z
    payload["grf_z_valid"] = grf_valid
    np.savez(clip, **payload)

    ml = MotionLib.from_path(str(clip), kin, 0.01, "cpu", force_targets=True, passive_joints=("mtp_angle_r", "mtp_angle_l"))
    h = H.TrackingHeads(kin, ml, geo, passive_joints=("mtp_angle_r", "mtp_angle_l"))

    # Un-eroded ref_both_flight covers the full double-flight window [15..24] including TD-1 (frame 24) and excludes stance.
    assert h.ref_both_flight is not None
    assert not bool(h.ref_both_flight[:15].any())
    assert bool(h.ref_both_flight[15:25].all())
    assert not bool(h.ref_both_flight[25:].any())

    # 1. mimic_root_pos: flight_z_weight=0.0 exact parity vs flight_z_weight=180.0 (stronger in flight, unchanged in stance).
    # Frames: 5 (stance), 19 (mid-flight), 24 (TD-10ms flight), 30 (stance).
    f = torch.tensor([5, 19, 24, 30], dtype=torch.long)
    p_ref, R_ref, v_ref, w_ref, q_ref, qd_ref = ml.ref_state(f)
    act = torch.zeros((4, kin.info.num_muscles))
    touch = torch.zeros((4, 4))

    dz = -0.025  # -25 mm pelvis sag
    p_sag = p_ref.clone()
    p_sag[:, 2] += dz
    p_sag.requires_grad_(True)
    ctx_sag = H.StepCtx((p_sag, R_ref, v_ref, w_ref, q_ref, qd_ref, act, touch), f)

    r_base = H.mimic_root_pos(h, ctx_sag, w_exp=10.0, z_weight=30.0)
    r_zero = H.mimic_root_pos(h, ctx_sag, w_exp=10.0, z_weight=30.0, flight_z_weight=0.0)
    torch.testing.assert_close(r_base, r_zero, atol=0.0, rtol=0.0)

    r_flt = H.mimic_root_pos(h, ctx_sag, w_exp=10.0, z_weight=30.0, flight_z_weight=180.0)
    expected_stance = math.exp(-10.0 * (30.0 * dz * dz) / 3.0)
    expected_flight = math.exp(-10.0 * (180.0 * dz * dz) / 3.0)
    torch.testing.assert_close(r_flt[[0, 3]], r_base[[0, 3]], atol=0.0, rtol=0.0)
    assert float(r_flt[0]) == pytest.approx(expected_stance, abs=1e-6)
    assert float(r_flt[1]) == pytest.approx(expected_flight, abs=1e-6)
    assert float(r_flt[2]) == pytest.approx(expected_flight, abs=1e-6)
    assert float(r_flt[1]) < float(r_base[1])

    r_flt.sum().backward()
    assert torch.isfinite(p_sag.grad).all()
    assert float(p_sag.grad[1, 2].abs()) > 3.0 * float(p_sag.grad[0, 2].abs())

    # Also verify exact fallback when clip has no GRF targets.
    ml_nogrf = MotionLib.from_path(str(clip), kin, 0.01, "cpu", force_targets=False, passive_joints=("mtp_angle_r", "mtp_angle_l"))
    h_nogrf = H.TrackingHeads(kin, ml_nogrf, geo, passive_joints=("mtp_angle_r", "mtp_angle_l"))
    assert h_nogrf.ref_both_flight is None
    torch.testing.assert_close(
        H.mimic_root_pos(h_nogrf, H.StepCtx((p_sag.detach(), R_ref, v_ref, w_ref, q_ref, qd_ref, act, touch), f), w_exp=10.0, z_weight=30.0, flight_z_weight=180.0),
        r_base.detach(),
        atol=1e-6,
        rtol=0.0,
    )

    # 2. mimic_foot_ori: 1.0 at zero error, ~0.60 at +15 deg pitch error on one foot, invariant to pelvis-only tilt.
    f1 = torch.tensor([5], dtype=torch.long)
    p1, R1, v1, w1, q1, qd1 = ml.ref_state(f1)
    act1, touch1 = torch.zeros((1, kin.info.num_muscles)), torch.zeros((1, 4))

    q_zero = q1.clone().requires_grad_(True)
    r_ori0 = H.mimic_foot_ori(h, H.StepCtx((p1, R1, v1, w1, q_zero, qd1, act1, touch1), f1), w_exp=15.0)
    assert float(r_ori0[0]) == pytest.approx(1.0, abs=1e-6)
    r_ori0.sum().backward()
    assert torch.isfinite(q_zero.grad).all()

    ank_r = indep_names.index("ankle_angle_r")
    q_err = q1.clone()
    q_err[0, ank_r] += math.radians(15.0)
    q_err.requires_grad_(True)
    r_ori15 = H.mimic_foot_ori(h, H.StepCtx((p1, R1, v1, w1, q_err, qd1, act1, touch1), f1), w_exp=15.0)
    expected_15 = math.exp(-15.0 * (math.radians(15.0) ** 2) / 2.0)
    assert float(r_ori15[0]) == pytest.approx(expected_15, abs=1e-3)
    assert 0.59 <= float(r_ori15[0]) <= 0.61
    r_ori15.sum().backward()
    assert torch.isfinite(q_err.grad).all() and float(q_err.grad[0, ank_r].abs()) > 0.1

    # Pelvis-only +20 deg sagittal pitch tilt compensated at hips keeps both feet's world body_R unchanged -> reward == 1.0.
    tilt_rad = math.radians(20.0)
    q_tilt_quat = torch.tensor([[math.cos(0.5 * tilt_rad), 0.0, math.sin(0.5 * tilt_rad), 0.0]], dtype=R1.dtype)
    R_tilt = quat_to_mat(q_tilt_quat) @ R1
    q_comp = q1.clone()
    # Match OpenSim hip_flexion sign so world thigh/shank/foot orientation stays identical under pelvis pitch.
    hip_r, hip_l = indep_names.index("hip_flexion_r"), indep_names.index("hip_flexion_l")
    # Check both +tilt and -tilt signs (exact hip flexion sign depends on sagittal axis) and assert one yields exact 1.0.
    r_plus = H.mimic_foot_ori(h, H.StepCtx((p1, R_tilt, v1, w1, q_comp.index_put((torch.tensor([0, 0]), torch.tensor([hip_r, hip_l])), q_comp[0, [hip_r, hip_l]] + tilt_rad), qd1, act1, touch1), f1), w_exp=15.0)
    r_minus = H.mimic_foot_ori(h, H.StepCtx((p1, R_tilt, v1, w1, q_comp.index_put((torch.tensor([0, 0]), torch.tensor([hip_r, hip_l])), q_comp[0, [hip_r, hip_l]] - tilt_rad), qd1, act1, touch1), f1), w_exp=15.0)
    assert max(float(r_plus[0]), float(r_minus[0])) == pytest.approx(1.0, abs=1e-4)

    # No-calcn fallback returns ones.
    kin_nofoot = SkeletonKinematics(("pelvis", "femur_r"), "cpu", m)
    ml_nofoot = MotionLib.from_path(str(clip), kin_nofoot, 0.01, "cpu")
    h_nofoot = H.TrackingHeads(kin_nofoot, ml_nofoot, geo)
    assert float(H.mimic_foot_ori(h_nofoot, H.StepCtx((p1, R1, v1, w1, q1, qd1, act1, touch1), f1), w_exp=15.0)[0]) == pytest.approx(1.0)

    # 3. 2D (H, B) imagination batch shape + @analytic wrappers + compiled execution.
    f_2d = torch.tensor([[5, 19, 24], [10, 20, 30]], dtype=torch.long)
    p2, R2, v2, w2, q2, qd2 = ml.ref_state(f_2d)
    p2 = p2.clone()
    p2[..., 2] -= 0.02
    q2 = q2.clone()
    q2[..., ank_r] += math.radians(15.0)
    ctx_2d = H.StepCtx((p2, R2, v2, w2, q2, qd2, torch.zeros((2, 3, kin.info.num_muscles)), torch.zeros((2, 3, 4))), f_2d)

    def _imag_step(p_in, q_in):
        c = H.StepCtx((p_in, R2, v2, w2, q_in, qd2, torch.zeros((2, 3, kin.info.num_muscles)), torch.zeros((2, 3, 4))), f_2d)
        return (
            R.mimic_root_pos.analytic(h, c, w_exp=10.0, z_weight=30.0, flight_z_weight=180.0)
            + R.mimic_foot_ori.analytic(h, c, w_exp=15.0)
        )

    out_eager = _imag_step(p2, q2)
    out_compiled = torch.compile(_imag_step, backend="eager")(p2, q2)
    assert out_eager.shape == (2, 3)
    torch.testing.assert_close(out_compiled, out_eager, atol=1e-6, rtol=0.0)

    # Also verify reward manager wrappers invoke the analytic functions cleanly.
    fake_cmd = SimpleNamespace(heads=h, transition_ctx=lambda: ctx_2d)
    fake_env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _n: fake_cmd))
    torch.testing.assert_close(
        R.mimic_root_pos(fake_env, "motion", w_exp=10.0, z_weight=30.0, flight_z_weight=180.0),
        H.mimic_root_pos(h, ctx_2d, w_exp=10.0, z_weight=30.0, flight_z_weight=180.0),
    )
    torch.testing.assert_close(
        R.mimic_foot_ori(fake_env, "motion", w_exp=15.0),
        H.mimic_foot_ori(h, ctx_2d, w_exp=15.0),
    )

    # 4. env_cfgs + registered task cfg + env.yaml restore (v37 backward compat & v38 active).
    cfg_base = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    assert "mimic_foot_ori" in cfg_base.rewards
    assert cfg_base.rewards["mimic_foot_ori"].weight == 0.0
    assert cfg_base.rewards["mimic_foot_ori"].params["w_exp"] == pytest.approx(15.0)
    assert getattr(cfg_base.rewards["mimic_foot_ori"].func, "analytic", None) is H.mimic_foot_ori

    task_id = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP-Metabolic"
    cfg_v37 = load_env_cfg(task_id)
    assert "mimic_foot_ori" in cfg_v37.rewards and cfg_v37.rewards["mimic_foot_ori"].weight == 0.0

    v37_yaml = tmp_path / "v37_env.yaml"
    v37_yaml.write_text("rewards:\n  mimic_root_pos:\n    weight: 1.5\n    params:\n      command_name: motion\n      w_exp: 10.0\n      z_weight: 30.0\n", encoding="utf-8")
    _apply_env_yaml_rewards(cfg_v37, v37_yaml)
    assert cfg_v37.rewards["mimic_foot_ori"].weight == 0.0
    assert cfg_v37.rewards["mimic_root_pos"].params.get("flight_z_weight", 0.0) == 0.0

    cfg_v38 = load_env_cfg(task_id)
    v38_yaml = tmp_path / "v38_env.yaml"
    v38_yaml.write_text(
        "rewards:\n"
        "  mimic_root_pos:\n"
        "    weight: 2.0\n"
        "    params:\n"
        "      command_name: motion\n"
        "      w_exp: 10.0\n"
        "      z_weight: 30.0\n"
        "      flight_z_weight: 180.0\n"
        "  mimic_foot_ori:\n"
        "    weight: 2.0\n"
        "    params:\n"
        "      command_name: motion\n"
        "      w_exp: 15.0\n",
        encoding="utf-8",
    )
    _apply_env_yaml_rewards(cfg_v38, v38_yaml)
    assert cfg_v38.rewards["mimic_root_pos"].weight == pytest.approx(2.0)
    assert cfg_v38.rewards["mimic_root_pos"].params["flight_z_weight"] == pytest.approx(180.0)
    assert cfg_v38.rewards["mimic_foot_ori"].weight == pytest.approx(2.0)
    assert cfg_v38.rewards["mimic_foot_ori"].params["w_exp"] == pytest.approx(15.0)


def test_v39_physiological_joints_piri_vmax_and_cuda_stability(tmp_path):
    """v39 C3 fixes joint damping/armature, piriformis F_max, Hill vmax, and stays NaN-free on CUDA at dt=0.5 ms."""
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import (
        LOCOMOTION_COUPLED_ARMATURE,
        LOCOMOTION_JOINT_ARMATURE,
        LOCOMOTION_JOINT_DAMPING,
        SubjectScale,
        get_spec,
    )
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        VMAX_OPENSIM_LOPT_S,
        extract_muscle_params,
        strip_side,
    )

    m_shod = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    scale = SubjectScale(mass_kg=66.5, pelvis_width_scale=1.10, femur_scale=(0.95, 0.95), tibia_scale=(0.96, 0.96))
    m_scaled = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=scale).compile()
    m_bare = get_spec(locomotion=True, digital_shoes=False).compile()

    # 1. Physiological joint damping & armature on shod locomotion (unscaled and scaled), legacy bare untouched.
    for model in (m_shod, m_scaled):
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            dof = int(model.jnt_dofadr[j])
            base = strip_side(name)
            if base in LOCOMOTION_JOINT_DAMPING:
                assert float(model.dof_damping[dof]) == pytest.approx(LOCOMOTION_JOINT_DAMPING[base], abs=1e-9)
            elif base == "mtp_angle":
                assert float(model.dof_damping[dof]) == pytest.approx(0.5, abs=1e-9)
            expected_arm = LOCOMOTION_JOINT_ARMATURE.get(base, LOCOMOTION_COUPLED_ARMATURE)
            assert float(model.dof_armature[dof]) == pytest.approx(expected_arm, abs=1e-9)
        # Coupled knee/patella mjEQ_JOINT DoFs must preserve stiff dof_invweight0 (no 90x-100x compliance blowup).
        for side in ("r", "l"):
            pat_dof = int(model.jnt_dofadr[model.joint(f"knee_angle_{side}_beta_rotation1").id])
            tr2_dof = int(model.jnt_dofadr[model.joint(f"knee_angle_{side}_translation2").id])
            tr3_dof = int(model.jnt_dofadr[model.joint(f"knee_angle_{side}_translation3").id])
            assert float(model.dof_invweight0[pat_dof]) < 200.0
            assert float(model.dof_invweight0[tr2_dof]) < 100.0
            assert float(model.dof_invweight0[tr3_dof]) < 100.0
    assert float(m_bare.dof_damping[m_bare.jnt_dofadr[m_bare.joint("hip_flexion_r").id]]) == pytest.approx(1.0)
    assert float(m_bare.dof_armature[m_bare.jnt_dofadr[m_bare.joint("ankle_angle_r").id]]) == pytest.approx(0.01)

    # 2. Piriformis F_max fixed from 1030 N -> 514 N (Rajagopal 2016) and scaled cleanly.
    for side in ("r", "l"):
        pid = mujoco.mj_name2id(m_shod, mujoco.mjtObj.mjOBJ_ACTUATOR, f"piri_{side}")
        assert float(m_shod.actuator_gainprm[pid, 2]) == pytest.approx(514.0, abs=2.0)
        assert float(m_shod.actuator_biasprm[pid, 2]) == pytest.approx(514.0, abs=2.0)
        pid_bare = mujoco.mj_name2id(m_bare, mujoco.mjtObj.mjOBJ_ACTUATOR, f"piri_{side}")
        assert float(m_bare.actuator_gainprm[pid_bare, 2]) > 1000.0

    # 3. Physiological Hill vmax: L0_mj * mj_vmax == 10.0 * l_opt across all 100 muscles (unscaled & scaled).
    for model in (m_shod, m_scaled):
        params = extract_muscle_params(model)
        l0_mj = (params.lr1 - params.lr0) / np.maximum(params.range1 - params.range0, 1e-12)
        np.testing.assert_allclose(l0_mj * params.mj_vmax, VMAX_OPENSIM_LOPT_S * params.l_opt, rtol=1e-4)

    # 4. Live CUDA stability check at dt=0.5 ms with reduced damping/armature + compliant tendons + k_shoe=0.0.
    if not torch.cuda.is_available():
        return
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import apply_shoe_mount
    from test_passive_mtp_reset import _write_synthetic_plantar_mesh, _write_synthetic_shoe

    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", m_shod)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", m_shod)
    clip = tmp_path / "f01_v39_stab.npz"
    _write_periodic_treadmill_clip(clip, 80, list(ModelInfo(m_shod).indep_names))
    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, muscle_obs=False, digital_shoes=True, passive_mtp=True)
    cfg.scene.num_envs = 16
    cfg.auto_reset = True
    cfg.commands["motion"].motion_file = str(clip)
    cfg.commands["motion"].compliant_tendons = True
    cfg.commands["motion"].compile = False
    apply_shoe_mount(cfg.commands["motion"].shoes, {
        "right_artifact": str(shoe_r), "left_artifact": str(shoe_l),
        "right_plantar_mesh": str(mesh_r), "left_plantar_mesh": str(mesh_l),
        "right_offset_m": (0.0, 0.0, 0.0), "left_offset_m": (0.0, 0.0, 0.0),
        "right_pitch_deg": 0.0, "left_pitch_deg": 0.0,
        "right_toe_rest_deg": -20.0, "left_toe_rest_deg": -20.0,
        "human_mtp_stiffness_nm_rad": 15.0,
        "right_shoe_bending_stiffness_nm_rad": 0.0, "left_shoe_bending_stiffness_nm_rad": 0.0,
        "outsole_shear_stiffness_pa_per_m": 2.0e7,
        "bristle_damping_time_s": 0.001,
    })

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        gen = torch.Generator(device="cuda:0").manual_seed(39)
        for _ in range(40):
            act = torch.rand((16, m_shod.nu), generator=gen, device="cuda:0") * 0.4
            obs, _, _, _, _ = env.step(act)
            assert torch.isfinite(obs["policy"]).all()
        d = env.sim.data
        assert torch.isfinite(d.qpos).all()
        assert torch.isfinite(d.qvel).all()
        ct = env.command_manager.get_term("motion").compliant_tendons
        assert ct is not None and torch.isfinite(ct.l_m_norm).all() and torch.isfinite(ct.step_f_tendon).all()
    finally:
        env.close()


def test_coupled_knee_equality_solref_prevents_tibia_telescoping():
    """Tightened knee/patella eq_solref=(0.004, 1.0) keeps tibia telescoping <0.5 mm under 8000 N quad load."""
    import mujoco

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import LOCOMOTION_COUPLED_EQ_SOLREF, get_spec

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    m.opt.timestep = 0.002
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            np.testing.assert_allclose(m.eq_solref[e], LOCOMOTION_COUPLED_EQ_SOLREF, atol=1e-6)

    info = ModelInfo(m)
    d = mujoco.MjData(m)
    q0_ind = m.qpos0[m.jnt_qposadr[info.indep_ids]].copy()
    q0_ind[list(info.indep_names).index("knee_angle_r")] = 0.726
    d.qpos[:] = m.qpos0
    d.qpos[7:] = info.full_joint_pos(q0_ind[None, :])[0][0]
    mujoco.mj_forward(m, d)

    vas_i = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)].index("vaslat_r")
    t_vas = int(m.actuator_trnid[vas_i, 0])
    adr, nnz = int(m.ten_J_rowadr[t_vas]), int(m.ten_J_rownnz[t_vas])
    for _ in range(25):
        d.qfrc_applied[:] = 0.0
        for z in range(nnz):
            d.qfrc_applied[int(m.ten_J_colind[adr + z])] = -8000.0 * d.ten_J[adr + z]
        mujoco.mj_step(m, d)
    # Right knee translation2/translation3/beta_translation1 must stay < 0.5 mm (vs 6-9 mm at 20 ms default).
    assert abs(float(d.efc_pos[0])) < 5e-4
    assert abs(float(d.efc_pos[1])) < 5e-4
    assert abs(float(d.efc_pos[6])) < 6e-4


def test_transverse_foam_compliance_config_forwarding():
    """Verify opt-in transverse_foam_compliance defaults False and forwards through ShoeContactCfg/apply_shoe_mount."""
    from digital_shoe.runtime import FoundationConfig

    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeContactCfg, apply_shoe_mount

    cfg_default = ShoeContactCfg(right_artifact="r.json", left_artifact="l.json")
    assert cfg_default.transverse_foam_compliance is False
    assert cfg_default.profiles()[0].transverse_foam_compliance is False

    cfg_single = ShoeContactCfg()
    apply_shoe_mount(
        cfg_single,
        {
            "right_artifact": "r.json",
            "left_artifact": "l.json",
            "right_pitch_deg": 0.0,
            "left_pitch_deg": 0.0,
            "right_offset_m": [0.0, 0.0, 0.0],
            "left_offset_m": [0.0, 0.0, 0.0],
            "outsole_shear_stiffness_pa_per_m": 2.0e7,
            "transverse_foam_compliance": True,
        },
    )
    assert cfg_single.transverse_foam_compliance is True
    assert cfg_single.profiles()[0].transverse_foam_compliance is True

    cfg_multi = ShoeContactCfg()
    apply_shoe_mount(
        cfg_multi,
        {
            "transverse_foam_compliance": True,
            "outsole_shear_stiffness_pa_per_m": 2.0e7,
            "shoes": [
                {"name": "FR3", "right_artifact": "fr_r.json", "left_artifact": "fr_l.json"},
                {"name": "Dev3", "right_artifact": "dv_r.json", "left_artifact": "dv_l.json", "transverse_foam_compliance": False},
            ],
        },
    )
    profs = cfg_multi.profiles()
    assert profs[0].transverse_foam_compliance is True
    assert profs[1].transverse_foam_compliance is False
    fcfg_on = FoundationConfig(outsole_shear_stiffness_pa_per_m=2.0e7, transverse_foam_compliance=True)
    fcfg_off = FoundationConfig(outsole_shear_stiffness_pa_per_m=0.0, transverse_foam_compliance=False)
    assert fcfg_on.transverse_foam_compliance is True
    assert fcfg_off.transverse_foam_compliance is False


def test_world_model_shoe_contact_uses_combined_com_and_inertia():
    """Verify WorldModelShoeContact binds combined foot+shoe COM and inertia updates rather than bare MjModel."""
    from types import SimpleNamespace

    import warp as wp
    from digital_shoe.column_bed import TOP_BONDED, ColumnBed
    from digital_shoe.runtime import FoundationConfig, ShoeMaterial

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        WorldModelShoeContact,
        _combine_body_with_shoe_mass,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for WorldModelShoeContact test")

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    kin = SkeletonKinematics(TRACKED_BODIES, "cuda:0", m)

    anchors = np.array([[0.05, 0.0, -0.04], [0.12, 0.02, -0.04]], dtype=np.float32)
    rest = np.full(2, 0.032, dtype=np.float32)
    mat = ShoeMaterial(
        instantaneous_shear_modulus_pa=2.5e5,
        hyperfoam_exponent=16.0,
        equilibrium_fraction=0.7,
        maxwell_relaxation_time_s=0.01,
        pasternak_n_per_m=0.0,
    )
    fcfg = FoundationConfig(ground_height_m=0.0)
    feet, coms, updates = [], [], []
    for side in ("r", "l"):
        bid = m.body(f"calcn_{side}").id
        up_local = d.xmat[bid].reshape(3, 3)[2, :]
        m_tot, c_tot, i_tot, q_tot = _combine_body_with_shoe_mass(m, bid, anchors, rest, up_local, 0.204)
        coms.append(c_tot.astype(np.float32))
        updates.append((bid, m_tot, c_tot, i_tot, q_tot))
        bed = ColumnBed(
            anchors,
            rest,
            np.full(2, 1.0e-3, dtype=np.float32),
            np.full((2, 4), -1, dtype=np.int32),
            0.01,
            np.full(2, TOP_BONDED, dtype=np.int32),
            mat,
            fcfg,
            np.array([0], dtype=np.int32),
            wp.array(c_tot.astype(np.float32)[None, :], dtype=wp.vec3, device="cuda:0"),
            device="cuda:0",
        )
        feet.append((bid, bed, None, None))

    stub_contact = SimpleNamespace(
        feet=feet,
        _com=np.stack(coms).astype(np.float32),
        _groups=[SimpleNamespace(body_inertia_updates=updates)],
        touch=torch.zeros((1, 4), device="cuda:0"),
        nworld=1,
        sim=SimpleNamespace(mj_model=m),
    )
    wm_shoe = WorldModelShoeContact(stub_contact, kin, step_dt=0.01, impulse_substeps=2)
    for i, (bid, _, _, _) in enumerate(feet):
        np.testing.assert_allclose(wm_shoe.com[i], coms[i], atol=1e-6)
        assert float(np.linalg.norm(wm_shoe.com[i] - m.body_ipos[bid])) > 0.005
    r_idx, l_idx = wm_shoe.dynamics.feet
    np.testing.assert_allclose(wm_shoe.dynamics.com[r_idx].cpu().numpy(), coms[0], atol=1e-6)
    np.testing.assert_allclose(wm_shoe.dynamics.com[l_idx].cpu().numpy(), coms[1], atol=1e-6)
    np.testing.assert_allclose(wm_shoe.dynamics.mass[r_idx].item() ** 2, updates[0][1], atol=1e-5)
    np.testing.assert_allclose(wm_shoe.dynamics.mass[l_idx].item() ** 2, updates[1][1], atol=1e-5)


def test_mount_shoe_points_anatomical_yaw_and_mirror_symmetry():
    """Verify mount_shoe_points aligns shoe yaw to calcn_skin_1->toes_skin_2 with exact R/L mirror symmetry."""
    from pathlib import Path

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors

    fr3_r = Path(r"D:\Biomotions\shoemimic\data\canonical_shoes\FR3_right.json")
    fr3_l = Path(r"D:\Biomotions\shoemimic\data\canonical_shoes\FR3_left.json")
    if not (fr3_r.is_file() and fr3_l.is_file()):
        pytest.skip("Canonical FR3 shoe artifacts required")

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    out = {}
    for side, path, sgn in (("r", fr3_r, +1.0), ("l", fr3_l, -1.0)):
        shoe = load_foot_shoe(str(path), side)
        anc_local = mounted_anchors(shoe, side, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, model=m)
        foot = m.body(f"calcn_{side}").id
        heel = m.geom(f"calcn_skin_1_{side}").id
        toe = m.geom(f"toes_skin_2_{side}").id
        anc_w = anc_local @ d.xmat[foot].reshape(3, 3).T + d.xpos[foot]
        bonded = shoe.column_bed.top_bonded
        fore = anc_w[:, 0] > np.quantile(anc_w[:, 0], 0.67)
        heel_rel = d.geom_xpos[heel] - d.xpos[foot]
        toe_rel = d.geom_xpos[toe] - d.xpos[foot]
        anat_yaw_deg = math.degrees(math.atan2(toe_rel[1] - heel_rel[1], toe_rel[0] - heel_rel[0]))
        fore_ml_med_mm = float(sgn * (anc_w[fore, 1].mean() - d.xpos[foot, 1]) * 1000.0)
        toe_ml_med_mm = float(sgn * toe_rel[1] * 1000.0)
        out[side] = {
            "anat_yaw_deg": anat_yaw_deg,
            "fore_ml_med_mm": fore_ml_med_mm,
            "toe_ml_med_mm": toe_ml_med_mm,
            "bonded_ml_med_mm": float(sgn * (anc_w[bonded, 1].mean() - d.xpos[foot, 1]) * 1000.0),
            "bonded_x_mm": float((anc_w[bonded, 0].mean() - d.xpos[foot, 0]) * 1000.0),
            "bonded_z_mm": float((anc_w[bonded, 2].mean() - d.xpos[foot, 2]) * 1000.0),
        }

    # Exact R/L mirror symmetry: yaw_r == -yaw_l (~-5.82 deg / +5.82 deg), medial ML and X/Z match closely.
    np.testing.assert_allclose(out["r"]["anat_yaw_deg"], -out["l"]["anat_yaw_deg"], atol=1e-3)
    assert out["r"]["anat_yaw_deg"] < -4.0 and out["l"]["anat_yaw_deg"] > 4.0
    np.testing.assert_allclose(out["r"]["bonded_ml_med_mm"], out["l"]["bonded_ml_med_mm"], atol=0.5)
    np.testing.assert_allclose(out["r"]["fore_ml_med_mm"], out["l"]["fore_ml_med_mm"], atol=0.5)
    np.testing.assert_allclose(out["r"]["bonded_x_mm"], out["l"]["bonded_x_mm"], atol=0.5)
    np.testing.assert_allclose(out["r"]["bonded_z_mm"], out["l"]["bonded_z_mm"], atol=0.5)
    # Forefoot ML must align within 3 mm of anatomical toes_skin_2 (vs +24 mm medial bias before fix).
    assert abs(out["r"]["fore_ml_med_mm"] - out["r"]["toe_ml_med_mm"]) < 3.0
    assert abs(out["l"]["fore_ml_med_mm"] - out["l"]["toe_ml_med_mm"]) < 3.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Digital Shoe critic shoe-info test")
def test_critic_shoe_info_distinct_mirror_compat_and_grad(tmp_path):
    """Verify critic shoe features distinguish shoes, respect R/L mirror symmetry, keep legacy ckpt compat, and flow grads."""
    from dataclasses import asdict
    import json

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        CRITIC_SHOE_DIM,
        CRITIC_SHOE_FOOT_DIM,
        ShoeProfileCfg,
        mirror_critic_shoe_features,
    )
    from test_passive_mtp_reset import _make_pose_frames, _write_synthetic_plantar_mesh, _write_synthetic_shoe

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_a_r = _write_synthetic_shoe(tmp_path / "shoeA_r.json", "r")
    shoe_a_l = _write_synthetic_shoe(tmp_path / "shoeA_l.json", "l")
    shoe_b_r = _write_synthetic_shoe(tmp_path / "shoeB_r.json", "r", rest_length_m=0.040)
    shoe_b_l = _write_synthetic_shoe(tmp_path / "shoeB_l.json", "l", rest_length_m=0.040)
    # Differentiate ShoeB material modulus symmetrically on R and L.
    for p in (shoe_b_r, shoe_b_l):
        data = json.loads(p.read_text(encoding="utf-8"))
        data["constitutive_model"]["parameters"]["instantaneous_shear_modulus_pa"] = 4.2e5
        p.write_text(json.dumps(data), encoding="utf-8")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_a_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_a_l, "l", model)

    root_pos, root_quat, joint_pos, joint_names = _make_pose_frames(model, shoe_a_r)
    # Build clean 12-frame valid clips (repeating the safe level frame 0) so collect + policy_update stay valid.
    rp12 = np.repeat(root_pos[:1], 12, axis=0)
    rq12 = np.repeat(root_quat[:1], 12, axis=0)
    jp12 = np.repeat(joint_pos[:1], 12, axis=0)
    clip_a = tmp_path / "shoeA_run.npz"
    clip_b = tmp_path / "shoeB_run.npz"
    for p in (clip_a, clip_b):
        np.savez(p, fps=np.array(100.0), root_pos=rp12, root_quat=rq12, joint_pos=jp12, joint_names=joint_names)
    clip_list = tmp_path / "clips.txt"
    clip_list.write_text(f"{clip_a}\n{clip_b}\n", encoding="utf-8")

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    cfg.scene.num_envs = 2
    cfg.auto_reset = False
    cmd_cfg = cfg.commands["motion"]
    cmd_cfg.motion_file = str(clip_list)
    cmd_cfg.sampling_mode = "start"
    cmd_cfg.compile = False
    cmd_cfg.shoes.shoes = (
        ShoeProfileCfg(
            name="shoeA", right_artifact=str(shoe_a_r), left_artifact=str(shoe_a_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_mass_kg=0.22, left_mass_kg=0.22,
            right_toe_rest_deg=-14.0, left_toe_rest_deg=-14.0,
            right_offset_m=(0.0, 0.0, 0.0), left_offset_m=(0.0, 0.0, 0.0),
        ),
        ShoeProfileCfg(
            name="shoeB", right_artifact=str(shoe_b_r), left_artifact=str(shoe_b_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_mass_kg=0.31, left_mass_kg=0.31,
            right_toe_rest_deg=-22.0, left_toe_rest_deg=-22.0,
            right_offset_m=(0.005, 0.0, -0.004), left_offset_m=(0.005, 0.0, -0.004),
        ),
    )

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
    try:
        cmd = env.unwrapped.command_manager.get_term("motion")
        sc = cmd.shoe_contact
        feats = sc.critic_shoe_features
        assert feats.shape == (2, CRITIC_SHOE_DIM)
        assert CRITIC_SHOE_DIM == 2 * CRITIC_SHOE_FOOT_DIM == 80

        # 1. Distinct shoe descriptor across all 4 physical sub-blocks (mat_props, sole_probes, mass, toe_rest).
        f_pair = feats.view(2, 2, CRITIC_SHOE_FOOT_DIM)
        diff = (f_pair[0] - f_pair[1]).abs()
        assert float(diff[:, 0:14].max()) > 0.05, "Expected distinct mat_props between ShoeA and ShoeB"
        assert float(diff[:, 14:38].max()) > 0.01, "Expected distinct sole_probes between ShoeA and ShoeB"
        assert float(diff[:, 38:39].min()) > 0.05, "Expected distinct mass between ShoeA and ShoeB"
        assert float(diff[:, 39:40].min()) > 0.05, "Expected distinct toe_rest between ShoeA and ShoeB"

        # 2. Exact R/L mirror symmetry (involution + symmetric pair invariance + asymmetric swap & Y-flip).
        rand_f = torch.randn(4, CRITIC_SHOE_DIM, device="cuda:0")
        torch.testing.assert_close(mirror_critic_shoe_features(mirror_critic_shoe_features(rand_f)), rand_f, atol=0, rtol=0)
        torch.testing.assert_close(mirror_critic_shoe_features(feats), feats, atol=1e-4, rtol=1e-4)
        asym = torch.zeros((1, 2, CRITIC_SHOE_FOOT_DIM), device="cuda:0")
        asym[0, 0, 0] = 1.5
        asym[0, 0, 14:17] = torch.tensor([0.2, 0.3, -0.4], device="cuda:0")
        asym[0, 0, 38] = 0.25
        asym[0, 1, 39] = -0.35
        mir = mirror_critic_shoe_features(asym.view(1, CRITIC_SHOE_DIM)).view(1, 2, CRITIC_SHOE_FOOT_DIM)
        assert float(mir[0, 1, 0]) == pytest.approx(1.5)
        torch.testing.assert_close(mir[0, 1, 14:17], torch.tensor([0.2, -0.3, -0.4], device="cuda:0"))
        assert float(mir[0, 1, 38]) == pytest.approx(0.25)
        assert float(mir[0, 0, 39]) == pytest.approx(-0.35)

        base_kw = dict(
            wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,),
            wm_contact_head=True, wm_shoe_prior=True, wm_shoe_material=True, wm_contact_residual=True,
            wm_contact_drift=False, compile=False, amp="none", cuda_graph=False, collect_graph=False,
            horizon=2, pi_batch=2, wm_batch=2, wm_window=2, wm_batches=1, warmup_steps=4,
            critic_epochs=1, critic_minibatches=1,
        )

        # 3. Runner with critic_shoe_info=True vs False: dim, distinct critic values on identical state, & _imag_step parity.
        r_off = SuperMimicRunner(env, asdict(SuperMimicRunnerCfg(**base_kw, critic_shoe_info=False)), device="cuda:0")
        r_on = SuperMimicRunner(env, asdict(SuperMimicRunnerCfg(**base_kw, critic_shoe_info=True)), device="cuda:0")
        base_dim = int(r_off.critic.norm.mean.shape[0])
        assert int(r_on.critic.norm.mean.shape[0]) == base_dim + CRITIC_SHOE_DIM

        env.reset()
        S = cmd.read_state()
        S_same = tuple(x[:1].expand(2, *x.shape[1:]).clone() for x in S)
        f_ab = torch.tensor([int(cmd.motion.clip_start[0]), int(cmd.motion.clip_start[1])], dtype=torch.long, device="cuda:0")
        a0 = torch.zeros((2, cmd.info.num_muscles), device="cuda:0")
        x_ab = r_on._critic_input(S_same, f_ab, a0)
        assert float((x_ab[0, :base_dim] - x_ab[1, :base_dim]).abs().max()) < 1e-6
        assert float((x_ab[0, base_dim:] - x_ab[1, base_dim:]).abs().max()) > 0.05
        v_ab = r_on.critic(x_ab).detach()
        assert abs(float(v_ab[0] - v_ab[1])) > 1e-5, f"Expected distinct critic values for ShoeA vs ShoeB, got {v_ab}"

        hist = r_on.obs_policy.init_history(StepCtx(S_same, f_ab, a0))
        S1, a1, _, f1, _, x_step, _ = r_on._imag_step(S_same, hist, f_ab, a0)
        torch.testing.assert_close(x_step, x_ab, atol=1e-6, rtol=1e-6)

        # 4. End-to-end imagination forward+backward gradient flow through V(s_H) into policy parameters.
        x_next = r_on._critic_input(S1, f1, a1)
        v_next = r_on.value(x_next).mean()
        r_on.opt_pi.zero_grad(set_to_none=True)
        v_next.backward()
        pi_grad_norm = sum(float(p.grad.abs().sum()) for p in r_on.pi.parameters() if p.grad is not None)
        assert math.isfinite(pi_grad_norm) and pi_grad_norm > 0.0

        # 5. Full policy_update + critic update + save/load round-trip (including legacy v41/v42 checkpoint without critic_shoe_info).
        r_on.init_collection()
        stats = {k: [] for k in r_on.stats_keys}
        r_on.collect(6, stats)
        pl, vl, *_ = r_on.policy_update()
        assert torch.isfinite(pl) and torch.isfinite(vl)

        ck_on = str(tmp_path / "ckpt_shoe_info.pt")
        r_on.save(ck_on)
        r_reload = SuperMimicRunner(env, asdict(SuperMimicRunnerCfg(**base_kw, critic_shoe_info=False)), device="cuda:0")
        r_reload.load(ck_on, strict=True)
        assert r_reload.cfg.critic_shoe_info is True
        assert int(r_reload.critic.norm.mean.shape[0]) == base_dim + CRITIC_SHOE_DIM

        ck_legacy = str(tmp_path / "ckpt_legacy_v42.pt")
        r_off.save(ck_legacy)
        ck = torch.load(ck_legacy, map_location="cpu", weights_only=False)
        ck["cfg"].pop("critic_shoe_info", None)
        torch.save(ck, ck_legacy)
        r_from_legacy = SuperMimicRunner(env, asdict(SuperMimicRunnerCfg(**base_kw, critic_shoe_info=True)), device="cuda:0")
        r_from_legacy.load(ck_legacy, strict=True)
        assert r_from_legacy.cfg.critic_shoe_info is False
        assert int(r_from_legacy.critic.norm.mean.shape[0]) == base_dim

        # 6. Filtered impedance state (impedance_tau_act > 0) passed as bounded, detached tanh(imp_state).
        r_imp = SuperMimicRunner(
            env,
            asdict(SuperMimicRunnerCfg(**base_kw, critic_shoe_info=True, impedance_action=True, impedance_tau_act=0.05)),
            device="cuda:0",
        )
        assert r_imp.imp_state_dim > 0
        assert int(r_imp.critic.norm.mean.shape[0]) == base_dim + CRITIC_SHOE_DIM + r_imp.imp_state_dim
        imp0 = (5.0 * torch.randn((2, r_imp.imp_state_dim), device="cuda:0")).requires_grad_(True)
        x_imp_step = r_imp._imag_step(S_same, hist, f_ab, a0, imp0)[5]
        x_imp_direct = r_imp._critic_input(S_same, f_ab, a0, imp0)
        torch.testing.assert_close(x_imp_step, x_imp_direct, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            x_imp_direct[:, -r_imp.imp_state_dim :], torch.tanh(imp0.detach()), atol=1e-6, rtol=1e-6
        )
        v_imp = r_imp.value(x_imp_direct).sum()
        assert torch.autograd.grad(v_imp, imp0, allow_unused=True)[0] is None
    finally:
        env.close()


def test_evaluate_restores_all_15_training_rewards_and_logs_component_sums(tmp_path):
    """Bug A regression: _apply_env_yaml_rewards restores all 15 training reward terms (0.292 max) and logs component sums."""
    from pathlib import Path

    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.scripts.evaluate import (
        _apply_env_yaml_rewards,
        _reward_component_summary,
    )

    full_yaml = tmp_path / "env_full_15.yaml"
    full_yaml.write_text(
        "rewards:\n"
        "  mimic_qpos:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_qpos ''\n"
        "    params: {command_name: motion, w_exp: 10.0, controlled_only: true}\n"
        "    weight: 3.0\n"
        "  mimic_qvel:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_qvel ''\n"
        "    params: {command_name: motion, w_exp: 0.1}\n"
        "    weight: 1.0\n"
        "  mimic_root_pos:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_root_pos ''\n"
        "    params: {command_name: motion, w_exp: 50.0, z_weight: 2.0, flight_z_weight: 10.0}\n"
        "    weight: 2.0\n"
        "  mimic_root_vel:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_root_vel ''\n"
        "    params: {command_name: motion, w_exp: 1.0}\n"
        "    weight: 1.0\n"
        "  mimic_rpos:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_rpos ''\n"
        "    params: {command_name: motion, w_exp: 100.0, calcn_forefoot_offset_m: 0.18}\n"
        "    weight: 4.0\n"
        "  mimic_rquat:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_rquat ''\n"
        "    params: {command_name: motion, w_exp: 15.0, foot_weight: 4.0}\n"
        "    weight: 3.0\n"
        "  mimic_rvel_rot:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_rvel_rot ''\n"
        "    params: {command_name: motion, w_exp: 0.1}\n"
        "    weight: 1.0\n"
        "  mimic_rvel_lin:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_rvel_lin ''\n"
        "    params: {command_name: motion, w_exp: 0.1}\n"
        "    weight: 1.0\n"
        "  mimic_foot_ori:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_foot_ori ''\n"
        "    params: {command_name: motion, w_exp: 15.0}\n"
        "    weight: 2.0\n"
        "  mimic_grf:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_grf ''\n"
        "    params: {command_name: motion, scale_bw: 0.3, wide_bw: 1.0, step_avg: true, flight_zero: true, flight_scale_bw: 0.08}\n"
        "    weight: 2.5\n"
        "  mimic_forward_speed:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_forward_speed ''\n"
        "    params: {command_name: motion, scale_mps: 0.2}\n"
        "    weight: 2.0\n"
        "  mimic_grf_xy:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_grf_xy ''\n"
        "    params: {command_name: motion, scale_bw: 0.2, wide_bw: 0.75, flight_zero: true, flight_scale_bw: 0.06}\n"
        "    weight: 2.0\n"
        "  muscle_effort:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.muscle_effort ''\n"
        "    params: {command_name: motion, w_exp: 3.0}\n"
        "    weight: 1.0\n"
        "  metabolic_cost:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.metabolic_cost ''\n"
        "    params: {command_name: motion, w_exp: 1.0, scale_w_kg: 4.5, compliant_tendons: true, use_uchida_recruitment: true, use_cot: true}\n"
        "    weight: 2.2\n"
        "  mimic_passive_mtp:\n"
        "    func: !!python/name:muscle_supermimic.tasks.tracking.mdp.rewards.mimic_passive_mtp ''\n"
        "    params: {command_name: motion, w_exp: 10.0}\n"
        "    weight: 1.5\n",
        encoding="utf-8",
    )

    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    assert len(cfg.rewards) < 15 and "metabolic_cost" not in cfg.rewards and "mimic_passive_mtp" not in cfg.rewards
    _apply_env_yaml_rewards(cfg, full_yaml)
    assert len(cfg.rewards) == 15
    assert "metabolic_cost" in cfg.rewards and "mimic_passive_mtp" in cfg.rewards
    assert cfg.rewards["metabolic_cost"].weight == pytest.approx(2.2)
    assert cfg.rewards["metabolic_cost"].params["use_cot"] is True
    assert cfg.rewards["metabolic_cost"].params["scale_w_kg"] == pytest.approx(4.5)
    assert cfg.rewards["mimic_passive_mtp"].weight == pytest.approx(1.5)
    assert sum(r.weight for r in cfg.rewards.values()) * 0.01 == pytest.approx(0.292)

    # Also verify against a real saved v42 params/env.yaml if present on disk.
    v42_yaml = Path(__file__).resolve().parents[1] / "logs" / "subjects" / "F06" / "v42-anat-dynz-tfc-8k" / "params" / "env.yaml"
    if v42_yaml.is_file():
        cfg_v42 = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
        _apply_env_yaml_rewards(cfg_v42, v42_yaml)
        assert len(cfg_v42.rewards) == 15
        assert sum(r.weight for r in cfg_v42.rewards.values()) * 0.01 == pytest.approx(0.292)

    # Verify component bucket summary sums exactly to normalized return across motion/grf/effort/metabolism.
    names = list(cfg.rewards)
    term_ret = torch.tensor([[0.10 * (i + 1) for i in range(len(names))]])
    eff_steps = torch.tensor([100])
    max_sr = 0.292
    summary = _reward_component_summary(term_ret, names, eff_steps, max_sr)
    expected_norm = float(term_ret.sum() / (100 * max_sr))
    assert set(summary["reward_components"]) == {"motion", "grf", "effort", "metabolism"}
    assert sum(summary["reward_components"].values()) == pytest.approx(expected_norm, abs=1e-5)
    assert sum(summary["reward_terms"].values()) == pytest.approx(expected_norm, abs=1e-5)
    assert summary["reward_components"]["metabolism"] > 0.0
    assert summary["reward_components"]["effort"] > 0.0
    assert summary["reward_components"]["grf"] > 0.0
    assert summary["reward_components"]["motion"] > 0.0


def test_ingest_dynamic_timing_window_flags_and_no_heldout_fallback(tmp_path):
    """Bug B regression: 20-substep reference window gives 0.00 ms ramp timing error, in-loop flags, and no held-out fallback."""
    from pathlib import Path
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import ingest_subject as ing

    # 1. Identical synthetic trapezoidal GRF ramp at 200 Hz (stride=2 -> 100 Hz ctrl, n_sub=20 -> 2 kHz):
    #    comparing 20-substep mean sim_fz against _window_mean_reference_fz must give 0.00 ms TD & TO error!
    fps_raw, stride, n_sub = 200.0, 2, 20
    fps_ctrl = fps_raw / stride
    T_ctrl = 200
    n_raw = T_ctrl * stride
    t_raw = np.arange(n_raw, dtype=np.float64) / fps_raw

    def _ramp(t_s: np.ndarray) -> np.ndarray:
        # Stance from 0.750 s to 1.090 s with 100 ms linear ramps (100 N crossings at 0.765 s & 1.075 s,
        # >15 ms inside the linear region so old instantaneous sampling exhibits exact -4.75 ms bias).
        rise = np.clip((t_s - 0.750) / 0.10, 0.0, 1.0)
        fall = np.clip((1.090 - t_s) / 0.10, 0.0, 1.0)
        return 800.0 * np.minimum(rise, fall)

    ref_raw = _ramp(t_raw)
    ref_v_raw = np.ones(n_raw, dtype=bool)

    # Simulate exact 20-substep evaluation on alpha = sub / n_sub (matching _precompute_clip_2khz + _replay_fz).
    t_idx = np.arange(T_ctrl, dtype=np.float64)
    sub_frac = np.arange(n_sub, dtype=np.float64) / float(n_sub)
    step_span = np.where(t_idx < T_ctrl - 1, 1.0, 0.0)
    t_sub = (t_idx[:, None] + step_span[:, None] * sub_frac[None, :]) / fps_ctrl
    sim_fz = _ramp(t_sub).mean(axis=1)

    # Old instantaneous sampling had the -4.75 ms bias; new _window_mean_reference_fz eliminates it completely.
    td_old, to_old, _, _, n_old = ing._detect_100n_timing_errors(sim_fz, ref_raw[::stride], fps_ctrl, warmup_s=0.2)
    assert n_old == 1 and abs(td_old - (-4.75)) < 0.05 and abs(to_old - (-4.75)) < 0.05

    ref_win, ref_v_win = ing._window_mean_reference_fz(ref_raw, ref_v_raw, 0, T_ctrl, stride, n_sub)
    assert bool(ref_v_win.all())
    td_new, to_new, ct_s, ct_m, n_new = ing._detect_100n_timing_errors(sim_fz, ref_win, fps_ctrl, warmup_s=0.2)
    assert n_new == 1
    assert abs(td_new) < 1e-6, f"Expected 0.00 ms TD error, got {td_new}"
    assert abs(to_new) < 1e-6, f"Expected 0.00 ms TO error, got {to_new}"
    assert abs(ct_s - ct_m) < 1e-6

    # 2. In-loop force_invalid / force_limited accumulation via _store_fz_dyn (mid-rollout flags preserved).
    if torch.cuda.is_available():
        import warp as wp

        wp.init()
        wp_dev = wp.get_device("cuda:0")
        N_sub = 5
        out_fn = wp.empty(N_sub, dtype=wp.float32, device=wp_dev)
        out_inv = wp.empty(N_sub, dtype=wp.int32, device=wp_dev)
        out_lim = wp.empty(N_sub, dtype=wp.int32, device=wp_dev)
        for k, (fn_v, inv_v, lim_v) in enumerate(
            [(100.0, False, False), (5000.0, True, True), (3000.0, False, True), (200.0, False, False), (0.0, False, False)]
        ):
            wp.launch(
                ing._store_fz_dyn,
                1,
                inputs=[
                    k,
                    wp.array([fn_v], dtype=wp.float32, device=wp_dev),
                    wp.array([inv_v], dtype=wp.bool, device=wp_dev),
                    wp.array([lim_v], dtype=wp.bool, device=wp_dev),
                    out_fn,
                    out_inv,
                    out_lim,
                ],
                device=wp_dev,
            )
        assert int(out_inv.numpy().sum()) == 1
        assert int(out_lim.numpy().sum()) == 2
        np.testing.assert_allclose(out_fn.numpy(), [100.0, 5000.0, 3000.0, 200.0, 0.0], atol=1e-5)

    # 3. No silent fallback to held-out clips when train_clips is missing a trial.
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale

    scale_dict = SubjectScale().to_dict()
    cal_path = Path(__file__).resolve().parents[1] / "data" / "subjects" / "F06" / "shoe_calibrations_v42" / "FR3_summary.json"
    if cal_path.is_file():
        import json

        mount = json.loads(cal_path.read_text(encoding="utf-8"))["shoe_mount"]
        fake_ho = tmp_path / "held_out_trial.npz"
        fake_ho.write_bytes(b"")
        with pytest.raises(ValueError, match="refusing silent fallback to held-out clips"):
            ing.align_canonical_shoe_motion(
                scale_dict, mount, "FR3", [], [fake_ho], tmp_path / "summary.json", dynamic_column_bed=False
            )
        if torch.cuda.is_available():
            with pytest.raises(ValueError, match="refusing silent fallback to held-out clips"):
                ing.align_canonical_shoe_motion(
                    scale_dict, mount, "FR3", [], [fake_ho], tmp_path / "summary.json", dynamic_column_bed=True
                )


def test_corridor_tracking_rewards_c1_and_tight_guardrails():
    """Corridor tracking rewards have zero gradient inside tolerance, C^1 walls, and keep root/flight_zero tight."""
    from types import SimpleNamespace

    from muscle_supermimic.tasks.tracking.mdp import heads as H

    B, NQ, NS = 3, 4, 2
    I3 = torch.eye(3).expand(B, 3, 3)
    I3_s = torch.eye(3).expand(1, NS, 3, 3)

    # Lightweight stub for TrackingHeads to test exact analytic reward math + gradients.
    h = SimpleNamespace(
        controlled_indep_idx=torch.arange(NQ),
        tracked_joints=slice(None),
        passive_joint_idx=torch.tensor([0, 1]),
        body_weight_n=700.0,
        rquat_foot_mask=torch.tensor([[[1.0], [0.0]]]),
        calcn_tracked_slots=torch.tensor([0, 1]),
        ref_q=torch.zeros((2, NQ)),
        ref_rpos=torch.zeros((2, NS, 3)),
        ref_rangles=torch.zeros((2, NS, 3)),
        ref_calcn_rpos=None,
        ref_calcn_fwd=None,
        ref_calcn_R=I3_s.expand(2, NS, 3, 3),
        motion=SimpleNamespace(
            q=torch.zeros((2, NQ)),
            root_p=torch.zeros((2, 3)),
            root_R=torch.eye(3).expand(2, 3, 3),
            grf_z_n=torch.tensor([[1000.0, 0.0], [1000.0, 0.0]]),
            grf_xy_n=torch.tensor([[[100.0, -50.0], [0.0, 0.0]], [[100.0, -50.0], [0.0, 0.0]]]),
            grf_z_valid=torch.tensor([[True, False], [True, False]]),
            grf_z_flight=torch.tensor([[False, True], [False, True]]),
        ),
    )

    f = torch.zeros(B, dtype=torch.long)

    # 1. mimic_qpos: joint errors within 0.05 rad -> reward 1.0 & zero grad; > 0.05 rad -> < 1.0 & nonzero grad;
    #    root_p error stays tight (no deadzone on root).
    q_err = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.03, -0.04, 0.02, 0.0], [0.10, 0.0, 0.0, 0.0]], requires_grad=True)
    root_p = torch.zeros((B, 3), requires_grad=True)
    ctx = H.StepCtx((root_p, I3, torch.zeros((B, 3)), torch.zeros((B, 3)), q_err, torch.zeros((B, NQ))), f)
    r_qp = H.mimic_qpos(h, ctx, w_exp=10.0, controlled_only=True, q_tol_rad=0.05)
    assert float(r_qp[0]) == pytest.approx(1.0)
    assert float(r_qp[1]) == pytest.approx(1.0)
    assert float(r_qp[2]) < 1.0
    g_q = torch.autograd.grad(r_qp.sum(), q_err, retain_graph=True)[0]
    assert float(g_q[1].abs().max()) == 0.0
    assert float(g_q[2, 0]) < 0.0
    # Root position remains tight even when q_tol_rad > 0.
    root_p2 = torch.tensor([[0.0, 0.0, 0.03], [0.0, 0.0, 0.03], [0.0, 0.0, 0.03]], requires_grad=True)
    ctx_rp = H.StepCtx((root_p2, I3, torch.zeros((B, 3)), torch.zeros((B, 3)), torch.zeros((B, NQ)), torch.zeros((B, NQ))), f)
    assert float(H.mimic_qpos(h, ctx_rp, w_exp=10.0, controlled_only=True, q_tol_rad=0.05)[0]) < 1.0

    # 2. mimic_rpos & mimic_rquat: isotropic site spheres / rotation balls with zero grad inside tol.
    site_p = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.01, 0.01, 0.0], [0.0, 0.0, 0.015]], [[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    site_a = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.03, 0.02, 0.0], [0.0, 0.0, 0.04]], [[0.15, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    h.sites = lambda _ctx: (site_p, site_a, torch.zeros((B, NS, 6)))
    h.joints = lambda _ctx: (q_err, torch.zeros((B, NQ)))
    r_rp = H.mimic_rpos(h, ctx, w_exp=100.0, tol_m=0.02)
    assert float(r_rp[1]) == pytest.approx(1.0)
    assert float(r_rp[2]) < 1.0
    g_rp = torch.autograd.grad(r_rp.sum(), site_p)[0]
    assert float(g_rp[1].abs().max()) == 0.0 and float(g_rp[2, 0, 0]) < 0.0

    r_rq = H.mimic_rquat(h, ctx, w_exp=15.0, foot_weight=4.0, tol_rad=0.06)
    assert float(r_rq[1]) == pytest.approx(1.0)
    assert float(r_rq[2]) < 1.0
    g_rq = torch.autograd.grad(r_rq.sum(), site_a)[0]
    assert float(g_rq[1].abs().max()) == 0.0 and float(g_rq[2, 0, 0]) < 0.0

    # 3. mimic_passive_mtp: deadzone inside 0.08 rad.
    r_mtp = H.mimic_passive_mtp(h, ctx, w_exp=10.0, tol_rad=0.08)
    assert float(r_mtp[1]) == pytest.approx(1.0) and float(r_mtp[2]) < 1.0

    # 4. mimic_foot_ori: small rotation inside 0.08 rad -> 1.0; larger rotation -> < 1.0.
    th = torch.tensor([0.0, 0.05, 0.20])
    R_foot = torch.eye(3).expand(B, NS, 3, 3).clone()
    R_foot[:, 0, 0, 0] = torch.cos(th)
    R_foot[:, 0, 0, 1] = -torch.sin(th)
    R_foot[:, 0, 1, 0] = torch.sin(th)
    R_foot[:, 0, 1, 1] = torch.cos(th)
    h.fk = lambda _ctx: (torch.zeros((B, NS, 3)), R_foot, torch.zeros((B, NS, 3)), torch.zeros((B, NS, 3)))
    r_fo = H.mimic_foot_ori(h, ctx, w_exp=15.0, tol_rad=0.08)
    assert float(r_fo[1]) == pytest.approx(1.0) and float(r_fo[2]) < 1.0

    # 5. mimic_grf & mimic_grf_xy: stance deadzone applies ONLY to stance; flight_zero stays tight!
    grf_xyz = torch.tensor(
        [
            [[100.0, -50.0, 1000.0], [0.0, 0.0, 0.0]],      # exact
            [[130.0, -50.0, 1080.0], [0.0, 0.0, 0.0]],      # within stance tol (0.18*700=126 N Fz, 0.08*700=56 N XY)
            [[130.0, -50.0, 1080.0], [40.0, 0.0, 80.0]],    # within stance tol, but scuffing in flight!
        ],
        requires_grad=True,
    )
    ctx_g = H.StepCtx(ctx.S, f)
    ctx_g.cache["grf_xyz"] = grf_xyz
    h.grf_z = lambda c, step_avg=False: c.cache["grf_xyz"][..., 2]
    h.grf_xy = lambda c: c.cache["grf_xyz"][..., :2]
    r_fz = H.mimic_grf(h, ctx_g, scale_bw=0.3, wide_bw=1.0, step_avg=True, flight_zero=True, flight_scale_bw=0.08, tol_bw=0.18)
    r_xy = H.mimic_grf_xy(h, ctx_g, scale_bw=0.2, wide_bw=0.75, flight_zero=True, flight_scale_bw=0.06, tol_bw=0.08)
    assert float(r_fz[0]) == pytest.approx(1.0) and float(r_fz[1]) == pytest.approx(1.0)
    assert float(r_fz[2]) < 0.7, f"flight_zero must stay tight under stance deadzone, got {r_fz[2]}"
    assert float(r_xy[0]) == pytest.approx(1.0) and float(r_xy[1]) == pytest.approx(1.0)
    # Exact stance + same flight scuff with tol_bw=0 must produce the exact same flight_zero penalty.
    grf_scuff_only = grf_xyz.detach().clone()
    grf_scuff_only[2, 0] = grf_scuff_only[0, 0]
    ctx_g0 = H.StepCtx(ctx.S, f)
    ctx_g0.cache["grf_xyz"] = grf_scuff_only
    r_xy_ref = H.mimic_grf_xy(h, ctx_g0, scale_bw=0.2, wide_bw=0.75, flight_zero=True, flight_scale_bw=0.06, tol_bw=0.0)
    assert float(r_xy[2].detach()) == pytest.approx(float(r_xy_ref[2]), abs=1e-6)
    assert float(r_xy[2].detach()) < 0.9


def test_v43_corridor_preset_and_critic_default_off():
    """Default critic reverts to baseline (critic_shoe_info=False) and v43_corridor wires corridor + OU noise."""
    from pathlib import Path
    import sys

    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg

    assert SuperMimicRunnerCfg().critic_shoe_info is False
    assert SuperMimicRunnerCfg().action_noise_tau == 0.0
    assert SuperMimicRunnerCfg().action_noise_min_frac == 1.0

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_multi_shoe as tms

    args_base = tms.parse_args(["--out", "tmp_out", "--preset", "v39"])
    assert args_base.critic_shoe_info is False
    assert args_base.qpos_tol_deg == 0.0 and args_base.grf_tol_bw == 0.0
    assert args_base.action_noise_tau is None and args_base.action_noise_min_frac is None

    args_c = tms.parse_args(["--out", "tmp_out", "--preset", "v43_corridor"])
    assert args_c.critic_shoe_info is False
    assert args_c.qpos_tol_deg == pytest.approx(4.0)
    assert args_c.rpos_tol_cm == pytest.approx(2.0)
    assert args_c.rquat_tol_deg == pytest.approx(5.0)
    assert args_c.foot_ori_tol_deg == pytest.approx(5.0)
    assert args_c.mtp_tol_deg == pytest.approx(6.0)
    assert args_c.grf_tol_bw == pytest.approx(0.18)
    assert args_c.grf_xy_tol_bw == pytest.approx(0.08)
    assert args_c.action_noise == pytest.approx(0.15)
    assert args_c.action_noise_tau == pytest.approx(0.15)
    assert args_c.action_noise_min_frac == pytest.approx(0.2)

    # Explicit CLI override beats preset (both --critic-shoe-info and --no-critic-shoe-info work).
    args_opt = tms.parse_args(["--out", "tmp_out", "--preset", "v43_corridor", "--critic-shoe-info", "--qpos-tol-deg", "2.5"])
    assert args_opt.critic_shoe_info is True
    assert args_opt.qpos_tol_deg == pytest.approx(2.5)


def test_correlated_stratified_impedance_noise_balanced_per_shoe():
    """OU AR(1) exploration preserves stationary variance, lag-1 autocorrelation, and identical per-shoe stratification."""
    from types import SimpleNamespace

    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner

    N = 16
    r = SuperMimicRunner.__new__(SuperMimicRunner)
    r.device = "cpu"
    r.uenv = SimpleNamespace(num_envs=N, step_dt=0.01)
    r.cfg = SuperMimicRunnerCfg(impedance_action=True, action_noise=0.2, action_noise_tau=0.15, action_noise_min_frac=0.25)
    # Contiguous 50/50 two-shoe layout (0..7 = shoe 0, 8..15 = shoe 1).
    r._env_shoe_id = torch.tensor([0] * (N // 2) + [1] * (N // 2), dtype=torch.long)
    r.action_dim = 64
    r._noise_rho = math.exp(-0.01 / 0.15)
    r._noise_innov = math.sqrt(1.0 - r._noise_rho**2)
    r._env_noise_scale = r._build_env_noise_scale()

    # Exact identical scale distribution for shoe 0 and shoe 1!
    torch.testing.assert_close(r._env_noise_scale[: N // 2], r._env_noise_scale[N // 2 :])
    assert float(r._env_noise_scale[0]) == pytest.approx(0.25)
    assert float(r._env_noise_scale[N // 2 - 1]) == pytest.approx(1.0)

    # Run stationary AR(1) chain and verify empirical std + lag-1 autocorrelation match theory.
    torch.manual_seed(0)
    state = torch.zeros((N, r.action_dim))
    samples = []
    for t in range(400):
        state = r.step_explore_noise(state)
        if t >= 100:
            samples.append(state.clone())
    X = torch.stack(samples, dim=0)  # (T, N, D)
    # Check max-noise env (index 7 and 15: scale 1.0 -> std = 0.2) and min-noise env (index 0: scale 0.25 -> std = 0.05).
    emp_std_hi = float(X[:, 7].std())
    emp_std_lo = float(X[:, 0].std())
    assert 0.16 < emp_std_hi < 0.24
    assert 0.04 < emp_std_lo < 0.06
    lag1 = float((X[:-1, 7] * X[1:, 7]).mean() / (X[:-1, 7].square().mean()))
    assert abs(lag1 - r._noise_rho) < 0.04, f"Expected lag-1 autocorr ~{r._noise_rho:.3f}, got {lag1:.3f}"













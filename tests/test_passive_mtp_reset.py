"""Unit tests for ground-conforming passive MTP reset initialization."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch


def _write_synthetic_shoe(path: Path, side: str, *, rest_length_m: float = 0.032) -> Path:
    xs = np.linspace(-0.14, 0.14, 29)
    ys = np.linspace(-0.04, 0.04, 9)
    nx, ny = len(xs), len(ys)
    anchors, neighbors = [], []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            anchors.append([float(x), float(y), 0.0])
            idx = lambda a, b: a * ny + b if (0 <= a < nx and 0 <= b < ny) else -1
            neighbors.append([idx(ix - 1, iy), idx(ix + 1, iy), idx(ix, iy - 1), idx(ix, iy + 1)])
    n = len(anchors)
    artifact = {
        "schema_version": "digital_shoe_2",
        "shoe": {"id": f"synthetic_test_{'right' if side == 'r' else 'left'}", "mass_kg": 0.2},
        "coordinate_system": {
            "length_unit": "m",
            "force_unit": "N",
            "up_axis": "+Z",
            "x_axis": "heel_to_toe_verified_for_this_asset",
            "handedness": "right",
        },
        "constitutive_model": {
            "type": "effective_hyperfoam_maxwell_pasternak_foundation",
            "parameters": {
                "instantaneous_shear_modulus_pa": 2.5e5,
                "hyperfoam_exponent": 16.0,
                "equilibrium_fraction": 0.65,
                "maxwell_relaxation_time_s": 0.005,
                "pasternak_n_per_m": 400.0,
                "shear_layer_fraction": 0.1,
            },
        },
        "column_bed": {
            "anchor_bottom_m": anchors,
            "rest_length_m": [float(rest_length_m)] * n,
            "area_m2": [0.0001] * n,
            "neighbors": neighbors,
            "spacing_m": 0.01,
            "top_bonded": [True] * n,
        },
        "validation": {},
        "provenance": {},
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _write_synthetic_plantar_mesh(path: Path, shoe_path: Path, side: str, model: mujoco.MjModel) -> Path:
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors

    shoe = load_foot_shoe(shoe_path, side)
    anchors = mounted_anchors(shoe, side, (0.0, 0.0, 0.0), model=model)
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    heel_id = model.body(f"calcn_{side}").id
    # In calcn local frame, up_local is world +Z expressed in calcn frame.
    up_local = d.xmat[heel_id].reshape(3, 3)[2, :]
    top_pts = anchors + shoe.column_bed.rest_length_m[:, None] * up_local[None, :]
    # Build a flat 2-triangle quad covering the column tops with outward normal pointing -up_local.
    t1 = np.array([1.0, 0.0, 0.0])
    t1 = t1 - np.dot(t1, up_local) * up_local
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(up_local, t1)
    # Choose winding so (v1 - v0) x (v2 - v0) points along -up_local (hit.normal . ray < 0).
    u = top_pts @ t1
    v = top_pts @ t2
    h = float(np.median(top_pts @ up_local))
    u0, u1 = float(u.min()) - 0.02, float(u.max()) + 0.02
    v0, v1 = float(v.min()) - 0.02, float(v.max()) + 0.02
    corners = np.stack([
        u0 * t1 + v0 * t2 + h * up_local,
        u0 * t1 + v1 * t2 + h * up_local,
        u1 * t1 + v1 * t2 + h * up_local,
        u1 * t1 + v0 * t2 + h * up_local,
    ]).astype(np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    assert float(np.dot(normal, up_local)) < 0.0
    np.savez(path, vertices_m=corners, triangles=tris, axis_local=up_local.astype(np.float64), side=np.array(side))
    return path


def _make_pose_frames(model: mujoco.MjModel, right_shoe_path: Path):
    """Build 8 synthetic frames: swing, flat stance, +45 deg steep push-off, +58 deg extreme push-off, + pad."""
    from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors
    from muscle_supermimic.utils.rotations import mat_to_quat, quat_to_mat

    info = ModelInfo(model)
    r_off = root_offset(model)
    shoe_r = load_foot_shoe(right_shoe_path, "r")
    anc_r = mounted_anchors(shoe_r, "r", (0.0, 0.0, 0.0), model=model)
    calcn_r = model.body("calcn_r").id
    mtp_r = model.joint("mtp_angle_r").id
    d = mujoco.MjData(model)

    def eval_pose(pitch_deg: float, z_pelvis: float):
        d.qpos[:] = model.qpos0
        # Canonical root rotation: pitch forward (+Y in canonical x-fwd, y-left, z-up tilts nose down).
        ang = math.radians(pitch_deg)
        c, s = math.cos(ang), math.sin(ang)
        R_canon = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        R_body = R_canon @ r_off.T
        q_body = mat_to_quat(torch.from_numpy(R_body)).numpy()
        q_canon = mat_to_quat(torch.from_numpy(R_canon)).numpy()
        d.qpos[:3] = [0.0, 0.0, z_pelvis]
        d.qpos[3:7] = q_body
        mujoco.mj_kinematics(model, d)
        pf = d.xpos[calcn_r]
        Rf = d.xmat[calcn_r].reshape(3, 3)
        piv_z = float(d.xanchor[mtp_r][2])
        min_sole_z = float((pf[2] + (Rf[2, :] @ anc_r.T)).min())
        return q_canon, piv_z, min_sole_z

    # Neutral standing z where flat sole sits ~4 mm into midsole.
    _, _, min_z0 = eval_pose(0.0, float(model.qpos0[2]))
    z_flat = float(model.qpos0[2]) - min_z0 - 0.004
    z_swing = z_flat + 0.35

    # Steep +45 deg nose-down push-off: place MTP hinge ~30 mm above floor so distal toe plunges ~45-55 mm underground!
    q_push45, piv45, _ = eval_pose(45.0, float(model.qpos0[2]))
    z_push45 = float(model.qpos0[2]) - piv45 + 0.030

    # Extreme +58 deg nose-down push-off: exceeds -55 deg MTP limit to verify lower-bound clamp.
    q_push58, piv58, _ = eval_pose(58.0, float(model.qpos0[2]))
    z_push58 = float(model.qpos0[2]) - piv58 + 0.025

    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    root_pos = np.array([
        [0.0, 0.0, z_swing],   # 0: swing
        [0.0, 0.0, z_flat],    # 1: flat midstance
        [0.0, 0.0, z_push45],  # 2: +45 deg nose-down push-off
        [0.0, 0.0, z_push58],  # 3: +58 deg extreme push-off
        [0.0, 0.0, z_swing],
        [0.0, 0.0, z_swing],
        [0.0, 0.0, z_swing],
        [0.0, 0.0, z_swing],
    ], dtype=np.float64)
    root_quat = np.stack([q_id, q_id, q_push45, q_push58, q_id, q_id, q_id, q_id])
    # Active (non-passive) independent joints only — matches MotionLib passive_joints fill.
    active_names = [n for n in info.indep_names if not n.startswith("mtp_angle_")]
    joint_pos = np.zeros((len(root_pos), len(active_names)), dtype=np.float64)
    return root_pos, root_quat, joint_pos, np.asarray(active_names)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Digital Shoe passive MTP test")
def test_passive_mtp_reset_ground_conforming_and_masked_parity(tmp_path):
    from mjlab.envs import ManagerBasedRlEnv

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeProfileCfg

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", model)

    root_pos, root_quat, joint_pos, joint_names = _make_pose_frames(model, shoe_r)
    clip_a = tmp_path / "shoeA_run.npz"
    clip_b = tmp_path / "shoeB_run.npz"
    for p in (clip_a, clip_b):
        np.savez(p, fps=np.array(100.0), root_pos=root_pos, root_quat=root_quat,
                 joint_pos=joint_pos, joint_names=joint_names)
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
            name="shoeA", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-3.0, left_toe_rest_deg=-5.0,
        ),
        ShoeProfileCfg(
            name="shoeB", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-9.0, left_toe_rest_deg=-2.0,
        ),
    )

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    cmd = env.command_manager.get_term("motion")
    sc = cmd.shoe_contact
    assert sc.num_shoes == 2 and cmd.env_shoe_id.tolist() == [0, 1]

    mtp_indep = [cmd.info.indep_names.index(n) for n in ("mtp_angle_r", "mtp_angle_l")]
    mtp_qadr = [int(cmd.robot.indexing.joint_q_adr[cmd.robot.joint_names.index(n)]) for n in ("mtp_angle_r", "mtp_angle_l")]
    mtp_vadr = [int(cmd.robot.indexing.joint_v_adr[cmd.robot.joint_names.index(n)]) for n in ("mtp_angle_r", "mtp_angle_l")]

    # MotionLib stays untouched (passive MTP coordinates remain at qpos0 = 0.0).
    ref_q_before = cmd.motion.q.clone()
    ref_qd_before = cmd.motion.qd.clone()
    assert torch.all(cmd.motion.q[:, mtp_indep] == 0.0)

    # Determinism of init_mtp_angles.
    tracked = [cmd.kin.body_names[i] for i in cmd.kin.tracked_idx]
    ri, li = tracked.index("calcn_r"), tracked.index("calcn_l")
    fp = torch.stack((cmd.motion.body_p[:, ri], cmd.motion.body_p[:, li]), dim=1)
    fr = torch.stack((cmd.motion.body_R[:, ri], cmd.motion.body_R[:, li]), dim=1)
    assert torch.equal(sc.init_mtp_angles(fp, fr), sc.init_mtp_angles(fp, fr))

    env_ids = torch.tensor([0, 1], dtype=torch.long, device="cuda:0")
    zero_act = torch.zeros((2, cmd.info.num_muscles), device="cuda:0")

    # 1. Swing frame (frame 0 of each clip): initializes exactly to each shoe's per-foot toe_rest_deg, qd == 0.
    swing_frames = torch.tensor([0, 8], dtype=torch.long, device="cuda:0")
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, swing_frames)
    env.sim.forward()
    q_swing = env.sim.data.qpos[:, mtp_qadr]
    qd_swing = env.sim.data.qvel[:, mtp_vadr]
    expected_rest = torch.deg2rad(torch.tensor([[-3.0, -5.0], [-9.0, -2.0]], device="cuda:0"))
    torch.testing.assert_close(q_swing, expected_rest, atol=1e-5, rtol=0)
    torch.testing.assert_close(qd_swing, torch.zeros_like(qd_swing), atol=0, rtol=0)

    # 2. Steep +45 deg nose-down push-off (frame 2 of each clip):
    #    (a) Verify uninitialized MTP=0 causes a violent multi-BW substep-0 force spike (>3 BW)
    #        compared to the ground-conforming passive MTP reset.
    push_frames = torch.tensor([2, 10], dtype=torch.long, device="cuda:0")
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, push_frames)
    env.sim.data.qpos[:, mtp_qadr] = 0.0
    env.sim.data.qvel[:, mtp_vadr] = 0.0
    env.sim.forward()
    sc.apply(sync_kinematics=True, record_end_of_step=False)
    bw_n = float(env.sim.mj_model.body_mass.sum() * abs(env.sim.mj_model.opt.gravity[2]))
    fz_uninit = torch.tensor([float(g.feet[0][1].bed.normal_force.numpy()[0]) for g in sc._groups])
    assert bool((fz_uninit > 3.0 * bw_n).all()), f"Expected >3 BW straight-toe spike at MTP=0, got {fz_uninit}"

    #    (b) Verify ground-conforming passive MTP reset produces q_mtp_init < toe_rest_deg in [-55 deg, toe_rest_deg]
    #        and clears the floor cleanly with much lower substep-0 force and zero force_limited / invalid!
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, push_frames)
    env.sim.forward()
    q_push = env.sim.data.qpos[:, mtp_qadr].clone()
    qd_push = env.sim.data.qvel[:, mtp_vadr].clone()
    assert bool((q_push >= math.radians(-55.0) - 1e-5).all())
    assert bool((q_push < expected_rest - math.radians(5.0)).all()), f"Expected strong dorsiflexion, got {torch.rad2deg(q_push)}"
    assert bool((q_push < math.radians(-14.0)).all()), f"Expected >=14 deg dorsiflexion, got {torch.rad2deg(q_push)}"
    torch.testing.assert_close(qd_push, torch.zeros_like(qd_push), atol=0, rtol=0)
    sc.apply(sync_kinematics=True, record_end_of_step=False)
    fz_init = torch.tensor([float(g.feet[0][1].bed.normal_force.numpy()[0]) for g in sc._groups])
    assert bool((fz_init < 0.35 * fz_uninit).all()), f"Expected init_mtp_angles to cut step-0 Fz sharply: {fz_init} vs {fz_uninit}"
    env.step(zero_act)
    assert not bool(sc.force_limited.any()), f"Step 0 force_limited triggered after MTP init: touch={sc.touch}"
    assert not bool(sc.invalid.any()), "Step 0 invalid triggered after MTP init"

    # 3. Extreme +58 deg push-off stays within [-55 deg, toe_rest_deg].
    extreme_frames = torch.tensor([3, 11], dtype=torch.long, device="cuda:0")
    cmd.write_reference_state(env_ids, extreme_frames)
    q_ext = env.sim.data.qpos[:, mtp_qadr]
    assert bool((q_ext >= math.radians(-55.0) - 1e-5).all() and (q_ext <= expected_rest + 1e-5).all())

    # 4. Eager vs masked reset parity (and CUDA graph capture compatibility).
    qpos = env.sim.data.qpos._tensor
    qvel = env.sim.data.qvel._tensor
    act = env.sim.data.act._tensor
    env.reset(env_ids=env_ids)
    cmd.write_reference_state(env_ids, push_frames)
    eager_q, eager_v = qpos.clone(), qvel.clone()

    # Start from swing on both envs, then masked-reset only env 1 onto push_frames[1].
    cmd.write_reference_state(env_ids, swing_frames)
    swing_q0 = qpos[0].clone()
    done = torch.tensor([False, True], dtype=torch.bool, device="cuda:0")
    bins = cmd.motion.frame_bin[push_frames]
    cmd.write_reference_state_masked(done, push_frames, bins, qpos, qvel, act)
    torch.testing.assert_close(qpos[0], swing_q0, atol=0, rtol=0)
    torch.testing.assert_close(qpos[1], eager_q[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(qvel[1], eager_v[1], atol=1e-6, rtol=0)

    # Capture write_reference_state_masked in a CUDA graph (matching Collector's capture pattern).
    import warp as wp

    done_g = torch.tensor([True, True], dtype=torch.bool, device="cuda:0")
    ws = wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedDevice(env.sim.wp_device), wp.ScopedStream(ws):
        cmd.write_reference_state_masked(done_g, push_frames, bins, qpos, qvel, act)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"), wp.ScopedDevice(env.sim.wp_device):
        ws = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
            wp.capture_begin(stream=ws, external=True)
            try:
                cmd.write_reference_state_masked(done_g, push_frames, bins, qpos, qvel, act)
            finally:
                _wp_g = wp.capture_end(stream=ws)
    cmd.write_reference_state(env_ids, swing_frames)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(qpos, eager_q, atol=1e-6, rtol=0)
    torch.testing.assert_close(qvel, eager_v, atol=1e-6, rtol=0)

    # MotionLib remained completely unmodified.
    assert torch.equal(cmd.motion.q, ref_q_before)
    assert torch.equal(cmd.motion.qd, ref_qd_before)

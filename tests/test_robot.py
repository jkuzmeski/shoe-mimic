"""The muscle-to-joint map behind ``lock_hands``, and the locked model it produces."""

from types import SimpleNamespace

import mujoco
import numpy as np

from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700 import compiled_model
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec, muscle_spans

WRIST = {"deviation_r", "flexion_r", "deviation_l", "flexion_l"}


def _moment_arms(m, info, q, delta=1e-4):
    """|dL/dq| of every tendon w.r.t. every independent joint (coupled joints follow), (ntendon, 37)."""
    d = mujoco.MjData(m)

    def lengths(x):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[7:] = info.full_joint_pos(x[None])[0][0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        return d.ten_length.copy()

    out = np.zeros((m.ntendon, len(q)))
    for i in range(len(q)):
        qp, qm = q.copy(), q.copy()
        qp[i] += delta
        qm[i] -= delta
        out[:, i] = np.abs(lengths(qp) - lengths(qm)) / (2 * delta)
    return out


def test_muscle_spans_match_moment_arms():
    m = compiled_model()
    info = ModelInfo(m)
    spans = muscle_spans(m, info)
    rng = np.random.default_rng(0)
    arms = np.max([_moment_arms(m, info, rng.uniform(info.q_lo, info.q_hi)) for _ in range(3)], 0)
    for a, name in enumerate(info.muscle_names):
        acts = {info.indep_names[i] for i in np.nonzero(arms[m.actuator_trnid[a, 0]] > 1e-6)[0]}
        assert acts == spans[name], (name, acts ^ spans[name])


def test_lock_hands_model():
    m0, m1 = compiled_model(), compiled_model(lock_hands=True)
    i0, i1 = ModelInfo(m0), ModelInfo(m1)
    spans = muscle_spans(m0, i0)
    assert set(i0.indep_names) - set(i1.indep_names) == WRIST
    assert not any(n.startswith("wrist_hand") for n in i1.joint_names)
    assert len(i1.coupled) == len(i0.coupled) - 4
    # exactly the muscles acting on nothing but the wrist are gone; the others keep their tendons
    removed = set(i0.muscle_names) - set(i1.muscle_names)
    assert removed == {a for a, s in spans.items() if s and s <= WRIST}
    assert dict(zip(i1.muscle_names, i1.muscle_tendon_names)) == {
        a: t for a, t in zip(i0.muscle_names, i0.muscle_tendon_names) if a not in removed
    }
    assert np.isclose(m0.body_mass.sum(), m1.body_mass.sum())
    # the kept wrist-crossing muscles now act only on the remaining joints
    spans1 = muscle_spans(m1, i1)
    for a, s in spans.items():
        if a not in removed:
            assert spans1[a] == s - WRIST, a


def test_locomotion_model_tracks_legs_with_rigid_upper_body():
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg

    model = compiled_model(locomotion=True)
    info = ModelInfo(model)
    assert len(info.indep_names) == 14
    assert info.num_muscles == 100
    assert model.body_weldid[model.body("head_neck").id] == info.root_id
    assert model.body_weldid[model.body("humerus_r").id] == info.root_id
    bodies = mshuman700_flat_tracking_env_cfg(locomotion=True, muscle_obs=False).commands["motion"].body_names
    assert bodies == (
        "pelvis",
        "femur_r", "tibia_r", "calcn_r", "toes_r",
        "femur_l", "tibia_l", "calcn_l", "toes_l",
    )  # fmt: skip


def test_digital_shoe_model_welds_toes_and_removes_native_foot_contact():
    bare = ModelInfo(compiled_model(locomotion=True))
    model = compiled_model(locomotion=True, digital_shoes=True)
    shod = ModelInfo(model)
    assert set(bare.indep_names) - set(shod.indep_names) == {"mtp_angle_r", "mtp_angle_l"}
    assert bare.muscle_names == shod.muscle_names
    for side in ("r", "l"):
        heel = model.body(f"calcn_{side}").id
        toes = model.body(f"toes_{side}").id
        assert model.body_weldid[toes] == heel
        geoms = np.isin(model.geom_bodyid, (heel, toes))
        assert geoms.any()
        assert not model.geom_contype[geoms].any()
        assert not model.geom_conaffinity[geoms].any()


def test_passive_mtp_preserves_neutral_tendon_lengths_without_toe_actuation():
    locked = compiled_model(locomotion=True, digital_shoes=True)
    passive = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    passive_info = ModelInfo(passive)
    assert passive_info.muscle_names == ModelInfo(locked).muscle_names
    passive_joints = {"mtp_angle_r", "mtp_angle_l"}
    assert set(passive_info.indep_names) - set(ModelInfo(locked).indep_names) == passive_joints
    assert not any(passive_joints & span for span in muscle_spans(passive, passive_info).values())
    for name in passive_joints:
        joint = passive.joint(name).id
        assert passive.jnt_stiffness[joint] == 30
        assert passive.dof_damping[passive.jnt_dofadr[joint]] == 0.5
    original, trial = mujoco.MjData(locked), mujoco.MjData(passive)
    mujoco.mj_forward(locked, original)
    mujoco.mj_forward(passive, trial)
    np.testing.assert_allclose(trial.ten_length, original.ten_length, atol=1e-12, rtol=0)


def test_shoe_mount_pitches_about_heel_before_translation():
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import mounted_anchors

    shoe = SimpleNamespace(
        column_bed=SimpleNamespace(
            anchor_bottom_m=np.array([[-0.11, 0.02, 0.0], [0.12, -0.01, 0.01]]),
            rest_length_m=np.array([0.04, 0.03]),
            top_bonded=np.array([True, True]),
        )
    )
    for side in ("r", "l"):
        unpitched = mounted_anchors(shoe, side, (0.0, 0.0, 0.0))
        pitched = mounted_anchors(shoe, side, (0.015, 0.0, 0.0), pitch_deg=90.0)
        # In the neutral calcaneus frame +Y points up and +X forward.
        expected = np.column_stack((-unpitched[:, 1] + 0.015, unpitched[:, 0], unpitched[:, 2]))
        np.testing.assert_allclose(pitched, expected, atol=1e-12)


def test_shoe_mount_rotates_about_all_three_neutral_axes():
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import mounted_anchors

    shoe = SimpleNamespace(column_bed=SimpleNamespace(
        anchor_bottom_m=np.array([[-0.11, 0.02, 0.0], [0.12, -0.01, 0.01], [0.05, 0.04, -0.02]]),
        rest_length_m=np.array([0.04, 0.03, 0.03]),
        top_bonded=np.ones(3, dtype=bool),
    ))
    model = compiled_model(locomotion=True, digital_shoes=True)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    offset = (0.003, -0.002, 0.005)
    angles = (8.0, -5.0, 11.0)
    rotation = Rotation.from_euler("xyz", [angles[1], -angles[0], angles[2]], degrees=True)
    for side in ("r", "l"):
        neutral = data.body(f"calcn_{side}").xmat.reshape(3, 3)
        anchors = mounted_anchors(shoe, side, (0.0, 0.0, 0.0), model=model)
        rotated = mounted_anchors(shoe, side, offset, *angles, model=model)
        np.testing.assert_allclose(rotated @ neutral.T, rotation.apply(anchors @ neutral.T) + offset, atol=1e-12)


def test_shoe_impulse_mobility_matches_reduced_mujoco_dynamics():
    import torch

    from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics
    from muscle_supermimic.utils.rotations import mat_to_quat, so3_exp

    m = compiled_model(locomotion=True, digital_shoes=True)
    dyn = ShoeImpulseDynamics(m, "cpu", torch.float64)
    info = dyn.kin.info
    q = torch.tensor((info.q_lo + info.q_hi) / 2, requires_grad=True)
    R = so3_exp(torch.tensor([0.10, -0.20, 0.35], dtype=torch.float64)).unsqueeze(0)
    R_body = R @ dyn.kin.R_off.T
    joint_q, joint_basis = info.full_joint_pos(np.broadcast_to(q.detach().numpy(), (len(q), len(q))), np.eye(len(q)))
    d = mujoco.MjData(m)
    d.qpos[3:7] = mat_to_quat(R_body)[0].numpy()
    d.qpos[m.jnt_qposadr[info.joint_ids]] = joint_q[0]
    mujoco.mj_fwdPosition(m, d)

    projection = np.zeros((m.nv, 6 + len(q)))
    projection[:3, :3] = np.eye(3)
    projection[3:6, 3:6] = R_body[0].numpy().T
    projection[m.jnt_dofadr[info.joint_ids], 6:] = joint_basis.T
    mass = np.empty((m.nv, m.nv))
    mujoco.mj_fullM(m, d, mass)
    jacobians = []
    for name in ("calcn_r", "calcn_l"):
        linear, angular = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBodyCom(m, d, linear, angular, m.body(name).id)
        jacobians.extend((linear, angular))
    reduced_mass = projection.T @ mass @ projection
    reduced_jt = (np.concatenate(jacobians) @ projection).T

    inertia, jt = dyn.matrices(R, q[None])
    np.testing.assert_allclose(inertia[0].detach().numpy(), reduced_mass, atol=2e-9, rtol=1e-8)
    np.testing.assert_allclose(jt[0].detach().numpy(), reduced_jt, atol=2e-9, rtol=1e-8)
    mobility = dyn.mobility(R, q[None])
    np.testing.assert_allclose(mobility[0].detach().numpy(), np.linalg.solve(reduced_mass, reduced_jt), atol=1e-7, rtol=1e-8)
    (grad,) = torch.autograd.grad(mobility.square().sum(), q)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


def test_shoe_contact_cfg_exposes_contact_calibration_fields():
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeContactCfg

    cfg = ShoeContactCfg(normal_damping=0.5, bristle_shear_fraction=0.15, bristle_damping_time_s=0.002)
    assert cfg.normal_damping == 0.5
    assert cfg.bristle_shear_fraction == 0.15
    assert cfg.bristle_damping_time_s == 0.002


def test_zero_slip_reference_removes_stance_slide():
    from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import zero_slip_reference

    m = compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(m)
    shoe = SimpleNamespace(
        column_bed=SimpleNamespace(
            anchor_bottom_m=np.array([[-0.08, 0.0, 0.0], [0.08, 0.0, 0.0]]),
            rest_length_m=np.array([0.03, 0.03]),
            top_bonded=np.array([True, True]),
        )
    )
    n = 40
    root_pos = np.zeros((n, 3), dtype=np.float64)
    root_pos[:, 0] = np.linspace(0.0, 0.04, n)  # artificial +0.2 m/s forward stance slide
    root_pos[:, 2] = 0.85  # lowers feet slightly into z <= 0 contact
    root_quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    joint_pos = np.zeros((n, len(info.indep_names)), dtype=np.float64)
    motion = {
        "fps": np.array(200.0),
        "root_pos": root_pos,
        "root_quat": root_quat,
        "joint_pos": joint_pos,
        "joint_names": np.asarray(info.indep_names),
        "grf_z_valid": np.column_stack((np.ones(n, dtype=bool), np.zeros(n, dtype=bool))),
    }
    mounts = {"r": ((0.0, 0.0, -0.05), 0.0), "l": ((0.0, 0.0, -0.05), 0.0)}
    fixed, rep = zero_slip_reference(motion, {"r": shoe, "l": shoe}, mounts, contact_band_m=0.1, model=m)
    np.testing.assert_allclose(fixed["joint_pos"], joint_pos)
    assert rep["before_stance_slip_rms_mps"]["r"][0] > 0.15
    assert rep["after_stance_slip_rms_mps"]["r"][0] < 0.01
    shoes = {"r": shoe, "l": shoe}
    held_out, _ = zero_slip_reference(motion, shoes, mounts, model=m, use_force_stance=False)
    without_labels = {k: v for k, v in motion.items() if k != "grf_z_valid"}
    geometry_only, _ = zero_slip_reference(without_labels, shoes, mounts, model=m)
    np.testing.assert_array_equal(held_out["root_pos"], geometry_only["root_pos"])


def test_subject_scale_matches_mass_geometry_and_muscle_geometry():
    import torch

    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    scale = SubjectScale(
        mass_kg=66.5,
        pelvis_width_scale=1.24,
        femur_scale=(0.94, 0.95),
        tibia_scale=(0.96, 0.93),
    )
    m = compiled_model(locomotion=True, digital_shoes=True, subject_scale=scale)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    assert abs(float(m.body_mass.sum()) - 66.5) < 1e-4

    orig = compiled_model(locomotion=True, digital_shoes=True)
    assert not np.allclose(m.actuator_lengthrange, orig.actuator_lengthrange)
    assert np.all(m.actuator_lengthrange[:, 0] < m.actuator_lengthrange[:, 1])
    span_ratio = (m.actuator_lengthrange[:, 1] - m.actuator_lengthrange[:, 0]) / (
        orig.actuator_lengthrange[:, 1] - orig.actuator_lengthrange[:, 0]
    )
    expected_f_scale = (66.5 / 75.337) / span_ratio
    np.testing.assert_allclose(m.actuator_gainprm[:, 2] / orig.actuator_gainprm[:, 2], expected_f_scale, rtol=1e-4)
    np.testing.assert_allclose(m.actuator_biasprm[:, 2] / orig.actuator_biasprm[:, 2], expected_f_scale, rtol=1e-4)
    d_orig = mujoco.MjData(orig)
    mujoco.mj_kinematics(orig, d_orig)
    w_orig = np.linalg.norm(d_orig.xpos[orig.body("femur_l").id] - d_orig.xpos[orig.body("femur_r").id])
    w_sc = np.linalg.norm(d.xpos[m.body("femur_l").id] - d.xpos[m.body("femur_r").id])
    np.testing.assert_allclose(w_sc / w_orig, 1.24, atol=1e-4)
    for i, s in enumerate(("r", "l")):
        th0 = np.linalg.norm(d_orig.xpos[orig.body(f"femur_{s}").id] - d_orig.xpos[orig.body(f"tibia_{s}").id])
        th1 = np.linalg.norm(d.xpos[m.body(f"femur_{s}").id] - d.xpos[m.body(f"tibia_{s}").id])
        np.testing.assert_allclose(th1 / th0, scale.femur_scale[i], atol=1e-3)
        sh0 = np.linalg.norm(d_orig.xpos[orig.body(f"tibia_{s}").id] - d_orig.xpos[orig.body(f"talus_{s}").id])
        sh1 = np.linalg.norm(d.xpos[m.body(f"tibia_{s}").id] - d.xpos[m.body(f"talus_{s}").id])
        np.testing.assert_allclose(sh1 / sh0, scale.tibia_scale[i], atol=1e-3)

    info = ModelInfo(m)
    geo = MuscleGeometry(m, "cpu", torch.float64)
    q = torch.tensor(m.qpos0[m.jnt_qposadr[info.indep_ids]], dtype=torch.float64)[None]
    qd = torch.zeros_like(q)
    act = torch.full((1, m.nu), 0.25, dtype=torch.float64)
    L, Ld = geo.length_velocity(q, qd)
    F = geo.force(L, Ld, act)
    d.qpos[:] = m.qpos0
    d.qpos[7:] = info.full_joint_pos(q[0].numpy())[0]
    d.act[:] = act[0].numpy()
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(L[0].numpy(), d.actuator_length, atol=1e-10, rtol=0)
    np.testing.assert_allclose(F[0].numpy(), d.actuator_force, atol=1e-8, rtol=0)


def test_scaled_shod_projection_recovers_coupled_knee_and_foot_poses():
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.scripts.import_visual3d import project_shod

    scale = SubjectScale(mass_kg=66.5, femur_scale=(0.94, 0.95), tibia_scale=(0.96, 0.93))
    m = compiled_model(locomotion=True, digital_shoes=True, subject_scale=scale)
    info, d = ModelInfo(m), mujoco.MjData(m)
    feet = [m.body(f"calcn_{side}").id for side in ("r", "l")]
    roots = np.tile(m.qpos0[:3], (3, 1))
    rotations = np.tile(m.qpos0[3:7], (3, 1))
    angles = np.tile(m.qpos0[m.jnt_qposadr[info.indep_ids]], (3, 1))
    for side, fractions in (("r", [0.2, 0.4, 0.6]), ("l", [0.65, 0.5, 0.3])):
        i = info.indep_names.index(f"knee_angle_{side}")
        angles[:, i] = info.q_lo[i] + np.array(fractions) * (info.q_hi[i] - info.q_lo[i])
    pos, rot = [], []
    for q in angles:
        d.qpos[7:] = info.full_joint_pos(q)[0]
        mujoco.mj_kinematics(m, d)
        pos.append(d.xpos[feet].copy())
        rot.append(d.xmat[feet].reshape(2, 3, 3).copy())
    reference = angles.copy()
    reference[0] = 0.0  # the uninformative neutral seed that pinned the first frames of FR3_2
    _, projected, names, qc = project_shod(
        roots, rotations, reference, np.array(pos), np.array(rot), subject_scale=scale
    )
    assert names == info.indep_names
    assert np.max(qc["position_max_absolute_error_mm"]) < 1.0
    assert np.max(qc["rotation_p95_error_deg"]) < 0.5
    np.testing.assert_allclose(projected[1:], angles[1:], atol=0.003, rtol=0)


def test_impedance_muscle_mapper_differentiable_and_directional():
    import torch

    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    scale = SubjectScale(mass_kg=66.5, pelvis_width_scale=1.24, femur_scale=(0.94, 0.95), tibia_scale=(0.96, 0.93))
    m = compiled_model(locomotion=True, digital_shoes=True, subject_scale=scale)
    info = ModelInfo(m)
    kin = SkeletonKinematics(("pelvis",), "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    ref_q = torch.zeros(4, kin.num_q)
    mapper = ImpedanceMuscleMapper(m, kin, geo, ref_q, step_dt=0.01, device="cpu")

    q = torch.zeros(2, kin.num_q, requires_grad=True)
    qd = torch.zeros_like(q)
    theta = torch.zeros(2, 3 * kin.num_q, requires_grad=True)
    # Row 0 asks +0.15 rad equilibrium shift on right ankle (dorsiflexion), row 1 asks -0.15 rad (plantarflexion).
    ankle_r = info.indep_names.index("ankle_angle_r")
    with torch.no_grad():
        theta_val = torch.zeros(2, 3 * kin.num_q)
        theta_val[0, ankle_r] = 0.4
        theta_val[1, ankle_r] = -0.4
    theta = theta_val.clone().requires_grad_()
    S = (None, None, None, None, q, qd)
    f1 = torch.zeros(2, dtype=torch.long)

    u = mapper(S, f1, theta)
    assert u.shape == (2, m.nu)
    assert bool((u >= 0.0).all() and (u <= 1.0).all()) and bool(torch.isfinite(u).all())

    # Check resulting active muscle torque matches requested sign at right ankle.
    L, Ld, J_L = geo.length_moment_arms(q.detach(), qd.detach())
    f_act, f_pass = geo.hill_gains(L, Ld)
    tau_act = torch.matmul(-J_L.transpose(-1, -2), (f_act * u).unsqueeze(-1)).squeeze(-1)
    assert float(tau_act[0, ankle_r].detach()) > 10.0 and float(tau_act[1, ankle_r].detach()) < -10.0
    d = mujoco.MjData(m)
    d.qpos[7:] = info.full_joint_pos(q[0].detach().numpy())[0]
    d.act[:] = u[0].detach().numpy()
    mujoco.mj_forward(m, d)
    basis = np.eye(kin.num_q)
    _, rates = info.full_joint_pos(np.broadcast_to(q[0].detach().numpy(), basis.shape), basis)
    tau_mujoco = rates @ d.qfrc_actuator[m.jnt_dofadr[info.joint_ids]]
    tau_total = -J_L[0].T @ (f_act[0] * u[0] + f_pass[0])
    np.testing.assert_allclose(tau_mujoco, tau_total.detach().numpy(), atol=1e-3, rtol=0)

    # Gradients flow back cleanly to both policy parameters theta and joint state q.
    (u.square().sum()).backward()
    assert bool(torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0)


def test_impedance_muscle_mapper_act_aware_and_smoothed():
    import torch

    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    scale = SubjectScale(mass_kg=66.5, pelvis_width_scale=1.24, femur_scale=(0.94, 0.95), tibia_scale=(0.96, 0.93))
    m = compiled_model(locomotion=True, digital_shoes=True, subject_scale=scale)
    info = ModelInfo(m)
    kin = SkeletonKinematics(("pelvis",), "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    muscle = MuscleActivation(m, substeps=20, dt=0.0005, device="cpu")
    ref_q = torch.zeros(4, kin.num_q)
    ref_qd = torch.zeros(4, kin.num_q)
    mapper_raw = ImpedanceMuscleMapper(m, kin, geo, ref_q, step_dt=0.01, device="cpu", ref_qd=ref_qd, tau_act=0.05)
    mapper_act = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, step_dt=0.01, device="cpu", ref_qd=ref_qd, muscle=muscle, tau_act=0.05
    )

    ankle_r = info.indep_names.index("ankle_angle_r")
    q = torch.zeros(1, kin.num_q)
    qd = torch.zeros_like(q)
    L, Ld, J_L = geo.length_moment_arms(q, qd)
    f_act, f_pass = geo.hill_gains(L, Ld)
    R = -J_L.transpose(-1, -2)
    # Pre-activate right ankle dorsiflexors so deactivation lag leaves residual +tau unless plantarflexors compensate.
    act0 = torch.zeros(1, m.nu)
    act0[0, R[0, ankle_r] > 1e-2] = 0.8

    theta = torch.zeros(1, 3 * kin.num_q, requires_grad=True)
    prev_theta = torch.zeros_like(theta)
    q = q.clone().requires_grad_(True)
    S = (None, None, None, None, q, qd, act0)
    f1 = torch.zeros(1, dtype=torch.long)

    filt = mapper_act.filter_theta(theta, prev_theta)
    torch.testing.assert_close(filt, theta * (0.01 / 0.06))

    u_raw = mapper_raw(S, f1, theta)
    u_act = mapper_act(S, f1, theta)
    _, mean_raw = muscle.step(act0, u_raw)
    _, mean_act = muscle.step(act0, u_act)
    tau_raw = torch.matmul(R, (f_act * mean_raw + f_pass).unsqueeze(-1)).squeeze(-1).detach()
    tau_act = torch.matmul(R, (f_act * mean_act + f_pass).unsqueeze(-1)).squeeze(-1).detach()
    # At neutral theta=0, q=0, qd=0, tau_des=0: activation-aware mapping counters residual antagonist torque better.
    assert abs(float(tau_act[0, ankle_r])) < abs(float(tau_raw[0, ankle_r])) * 0.5
    u_act.square().sum().backward()
    assert bool(torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0)
    assert bool(torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0)


def test_subject_scale_keeps_coupled_knee_slide_limits_unblocked():
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale

    qs = np.linspace(0.0, np.deg2rad(120.0), 121)
    for sf_val in (0.85, 1.0, 1.28):
        m_k = compiled_model(
            locomotion=True,
            digital_shoes=True,
            subject_scale=SubjectScale(mass_kg=80.0, femur_scale=(sf_val, sf_val)),
        )
        for side in ("r", "l"):
            k_id = m_k.joint(f"knee_angle_{side}").id
            for e in range(m_k.neq):
                if m_k.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and int(m_k.eq_obj2id[e]) == k_id:
                    j1 = int(m_k.eq_obj1id[e])
                    if m_k.jnt_type[j1] == mujoco.mjtJoint.mjJNT_SLIDE and m_k.jnt_limited[j1]:
                        p = m_k.eq_data[e, :5]
                        vals = p[0] + qs * (p[1] + qs * (p[2] + qs * (p[3] + qs * p[4])))
                        lo, hi = m_k.jnt_range[j1]
                        assert vals.min() >= lo - 1e-4 and vals.max() <= hi + 1e-4, (
                            sf_val, m_k.joint(j1).name, vals.min(), vals.max(), lo, hi
                        )

"""The muscle-to-joint map behind ``lock_hands``, and the locked model it produces."""

from types import SimpleNamespace

import mujoco
import numpy as np

from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700 import compiled_model
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import muscle_spans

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

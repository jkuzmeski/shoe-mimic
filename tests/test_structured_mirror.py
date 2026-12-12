"""BlinkMimic's structured (semi-implicit) world model and the left-right mirror maps of the muscle models."""

import copy

import pytest
import torch

from muscle_supermimic.rl.supermimic.networks import WorldModel
from muscle_supermimic.utils.rotations import quat_to_mat


def _state(B: int, nq: int, gen: torch.Generator):
    rn = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    return (rn(B, 3), quat_to_mat(rn(B, 4)), rn(B, 3), rn(B, 3), 0.5 * rn(B, nq), rn(B, nq))


@pytest.mark.parametrize("structured", [False, True])
def test_integrate_inverts_targets(structured):
    gen = torch.Generator().manual_seed(0)
    nq = 7
    wm = WorldModel(nq, 5, 4, hidden=(16,), structured=structured, dt=0.01, substeps=5)
    S, S1 = _state(8, nq, gen), _state(8, nq, gen)
    t = wm.targets(S, S1)
    S1_hat = wm.integrate(S, t)
    for a, b in zip(S1_hat, S1, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    assert WorldModel.state_error(S1_hat, S1).abs().max() < 1e-5
    inc = WorldModel.increments(S, S1)
    if structured:  # the velocity entries are the increments; the position entries are corrections on the drift
        torch.testing.assert_close(t[:, 6:12], inc[:, 6:12], atol=0, rtol=0)
        torch.testing.assert_close(t[:, 12 + nq :], inc[:, 12 + nq :], atol=0, rtol=0)
        assert not torch.allclose(t[:, :3], inc[:, :3]) and not torch.allclose(t[:, 12 : 12 + nq], inc[:, 12 : 12 + nq])
    else:
        torch.testing.assert_close(t, inc, atol=0, rtol=0)


def test_world_model_conditions_body_transition_on_shoe_wrench():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        baseline = WorldModel(2, 1, 4, hidden=(8,))
        torch.manual_seed(0)
        shod = WorldModel(2, 1, 4, hidden=(8,), shoe_contact=True)
    torch.testing.assert_close(shod.net[0].weight[:, :-12], baseline.net[0].weight)
    assert shod.net[0].weight[:, -12:].count_nonzero() == 0

    S = _state(4, 2, torch.Generator().manual_seed(1))
    act = torch.zeros(4, 1)
    wrench = torch.ones(4, 12, requires_grad=True)
    with torch.no_grad():
        shod.net[0].weight[0, -12] = 1
        shod.net[-1].weight[0, 0] = 1
    body, _ = shod.step(S, act, act, wrench)
    (grad,) = torch.autograd.grad(body[0].square().sum(), wrench)
    assert torch.isfinite(grad).all()
    assert grad[:, 0].abs().max() > 0


def test_world_model_contact_head_conditions_and_mirror_equivalence(mirror):
    mr, kin, geo = mirror
    tracked = [kin.body_names[i] for i in kin.tracked_idx]
    all_b = not all(n in tracked for n in ("calcn_r", "calcn_l"))
    names = kin.body_names if all_b else tracked
    foot_idx = tuple(names.index(n) for n in ("calcn_r", "calcn_l"))
    probe_r = torch.tensor([[[0.0, -0.02, 0.0], [0.02, -0.02, 0.01], [-0.02, -0.02, -0.01], [0.0, -0.01, 0.01]],
                            [[0.18, -0.02, 0.0], [0.20, -0.02, 0.01], [0.16, -0.02, -0.01], [0.19, -0.01, 0.01]]])
    probe_l = probe_r * torch.tensor([1.0, 1.0, -1.0])
    probes = torch.stack((probe_r, probe_l))
    foot_kin = (kin, foot_idx, probes, all_b)

    nq, nm = kin.num_q, geo.num_muscles
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        baseline = WorldModel(nq, nm, 4, hidden=(8,))
        torch.manual_seed(0)
        head = WorldModel(nq, nm, 4, hidden=(8,), contact_head=True, contact_hidden=(16,), foot_kin=foot_kin)

    torch.testing.assert_close(head.net[0].weight[:, :-10], baseline.net[0].weight)
    assert head.net[0].weight[:, -10:].count_nonzero() == 0
    assert head.contact_net[-1].weight.count_nonzero() == 0
    assert head.contact_net[-1].bias.count_nonzero() == 0

    gen = torch.Generator().manual_seed(2)
    body_s = _state(4, nq, gen)
    act = torch.rand(4, nm, generator=gen)
    touch = torch.rand(4, 4, generator=gen) * 200.0
    S = body_s + (act, touch)
    with torch.no_grad():
        head.net[0].weight[0, -10:] = 1.0
        head.net[-1].weight[0, 0] = 1.0
        head.contact_net[-1].weight[:, 0] = 1.0
    body1, t1, c1 = head.step(S, act, act, return_contact=True)
    body2, t2 = head.step(S, act, act)
    for a, b in zip(body1, body2, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(t1, t2, atol=0, rtol=0)
    assert c1.shape == (4, 10) and head.contact(c1).shape == (4, 10)
    fxyz = head.contact_force_xyz(S, c1)
    assert fxyz.shape == (4, 2, 3)

    grads = torch.autograd.grad(body1[0].square().sum() + fxyz.square().sum(), list(head.contact_net.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)

    # Mirror symmetry: swapping body, muscles, and touch swaps R/L features in contact_inputs and flips lateral vel
    if mr.residuals["positions"] < 1e-4:
        Sm = mr.body(body_s) + (mr.muscles(act), mr.touch(touch))
        ci = head.contact_inputs(S, act, act)
        cim = head.contact_inputs(Sm, mr.muscles(act), mr.muscles(act))
        # clearances (0:2 vs 2:4), vel (4:10 vs 10:16 with y flipped), pitch (16 vs 17), recent touch (18 vs 19)
        torch.testing.assert_close(cim[:, 0:2], ci[:, 2:4], atol=1e-4, rtol=1e-4)
        expected_vel = (ci[:, 10:16].view(-1, 2, 3) * torch.tensor([1.0, -1.0, 1.0])).flatten(1)
        torch.testing.assert_close(cim[:, 4:10], expected_vel, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(cim[:, 16], ci[:, 17], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(cim[:, 18], ci[:, 19], atol=1e-4, rtol=1e-4)


def test_world_model_contact_head_shoe_prior_physics_grads_and_mirror(mirror):
    from digital_shoe.material import hyperfoam_pressure_numpy

    mr, kin, geo = mirror
    tracked = [kin.body_names[i] for i in kin.tracked_idx]
    all_b = not all(n in tracked for n in ("calcn_r", "calcn_l"))
    names = kin.body_names if all_b else tracked
    foot_idx = tuple(names.index(n) for n in ("calcn_r", "calcn_l"))
    probe_r = torch.tensor([[[0.0, -0.02, 0.0], [0.02, -0.02, 0.01], [-0.02, -0.02, -0.01], [0.0, -0.01, 0.01]],
                            [[0.18, -0.02, 0.0], [0.20, -0.02, 0.01], [0.16, -0.02, -0.01], [0.19, -0.01, 0.01]]])
    probe_l = probe_r * torch.tensor([1.0, 1.0, -1.0])
    probes = torch.stack((probe_r, probe_l))
    foot_kin = (kin, foot_idx, probes, all_b)

    # Synthetic symmetric L/R 2-column shoe beds (mirrored in calcn local Z axis)
    anc_r = torch.tensor([[-0.05, -0.05, -0.10], [0.15, -0.05, -0.10], [0.0, 0.0, 0.0]])
    anc_l = anc_r * torch.tensor([1.0, 1.0, -1.0])
    anchors = torch.stack((anc_r, anc_l))
    rest = torch.full((2, 3), 0.02)
    area = torch.tensor([[1e-3, 1e-3, 0.0], [1e-3, 1e-3, 0.0]])  # 3rd slot padded with area=0
    fore = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    com = torch.tensor([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0]])
    ground_h = torch.zeros(2)
    # (g_eq, alpha, g_eq2, alpha2, beta, 1-2nu, stretch_floor, onset_stretch, onset_pressure)
    params = torch.tensor([[1.5e5, 8.0, 2.0e4, -0.5, 0.0, 1.0, 0.05, -1.0, 0.0]]).expand(2, 9).clone()
    shoe_prior = (anchors, rest, area, fore, com, ground_h, params)

    nq, nm = kin.num_q, geo.num_muscles
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        baseline = WorldModel(nq, nm, 4, hidden=(8,))
        torch.manual_seed(0)
        head = WorldModel(
            nq, nm, 4, hidden=(8,), contact_head=True, contact_hidden=(16,), foot_kin=foot_kin, shoe_prior=shoe_prior
        )

    assert head.contact_dim == 16
    torch.testing.assert_close(head.net[0].weight[:, :-16], baseline.net[0].weight)
    assert head.net[0].weight[:, -16:].count_nonzero() == 0

    # Analytic Hyperfoam prior matches digital_shoe.material.hyperfoam_pressure_numpy
    Pf = torch.tensor([[[0.0, 0.0, 0.095], [0.0, 0.0, 0.12]]])  # only R penetrates by 5 mm -> strain=0.25
    Rf = torch.eye(3).expand(1, 2, 3, 3).clone()
    Vf = torch.zeros(1, 2, 3)
    Wf = torch.zeros(1, 2, 3)
    H_t = torch.eye(3).unsqueeze(0)
    prior = head._shoe_prior_features(Pf, Rf, Vf, Wf, H_t)
    assert prior.shape == (1, 28)
    expected_p = float(hyperfoam_pressure_numpy(0.25, 1.5e5, 8.0, 2.0e4, -0.5, 0.0, 1.0, 0.05))
    expected_fn = expected_p * 1e-3
    torch.testing.assert_close(prior[0, 0], torch.tensor(2.0 * expected_fn / 1000.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(prior[0, 1], torch.tensor(expected_fn / 1000.0), atol=1e-5, rtol=1e-5)  # heel
    torch.testing.assert_close(prior[0, 2], torch.tensor(expected_fn / 1000.0), atol=1e-5, rtol=1e-5)  # fore
    torch.testing.assert_close(prior[0, 5], torch.tensor(1.0), atol=1e-5, rtol=1e-5)  # padded slot ignored in area_frac
    torch.testing.assert_close(prior[0, 7:14], torch.zeros(7), atol=1e-6, rtol=1e-6)  # L is airborne

    # Gradients flow back through body state (via shoe_prior) and contact_net
    gen = torch.Generator().manual_seed(3)
    body_s = _state(4, nq, gen)
    # Place pelvis low enough that some feet hit ground
    body_s = (body_s[0] * torch.tensor([1.0, 1.0, 0.1]), *body_s[1:])
    act = torch.rand(4, nm, generator=gen)
    touch = torch.rand(4, 4, generator=gen) * 200.0
    S = body_s + (act, touch)
    with torch.no_grad():
        head.net[0].weight[0, -16:] = 1.0
        head.net[-1].weight[0, 0] = 1.0
        head.contact_net[-1].weight[:, 0] = 1.0
        head.contact_net[0].weight[:, :20 + 28] = 0.1
    S_req = (S[0].detach().requires_grad_(True), *S[1:])
    body1, _, c1 = head.step(S_req, act, act, return_contact=True)
    assert c1.shape == (4, 16)
    fxyz = head.contact_force_xyz(S_req, c1)
    assert fxyz.shape == (4, 2, 3)
    grads = torch.autograd.grad(
        body1[0].square().sum() + fxyz.square().sum(), [S_req[0], *head.contact_net.parameters()]
    )
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(g.abs().max() > 0 for g in grads[:2])

    # Mirror symmetry over the 28 shoe-prior features: Fz/F_heel/F_fore/My_h/area/strain swap R<->L, Mx_h flips sign
    if mr.residuals["positions"] < 1e-4:
        Sm = mr.body(body_s) + (mr.muscles(act), mr.touch(touch))
        ci = head.contact_inputs(S, act, act)
        cim = head.contact_inputs(Sm, mr.muscles(act), mr.muscles(act))
        sp = ci[:, 20 : 20 + 28].view(4, 2, 2, 7)
        spm = cim[:, 20 : 20 + 28].view(4, 2, 2, 7)
        sign = torch.tensor([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
        torch.testing.assert_close(spm, sp.flip(-2) * sign, atol=1e-3, rtol=1e-3)


def test_drift_is_the_semi_implicit_euler_position_update():
    """n substeps p += h v_k with v linear from v0 to vn give dt ((1 - W) v0 + W vn), W = (n + 1) / (2 n)."""
    gen = torch.Generator().manual_seed(1)
    n, dt = 5, 0.01
    v0, vn, w0, wn = (torch.randn(3, generator=gen) for _ in range(4))
    qd0, qdn = (torch.randn(2, generator=gen) for _ in range(2))
    p = torch.zeros(3)
    for k in range(1, n + 1):
        p = p + dt / n * (v0 + (vn - v0) * k / n)
    W = (n + 1) / (2 * n)
    torch.testing.assert_close(p, dt * ((1 - W) * v0 + W * vn))
    wm = WorldModel(2, 1, 4, hidden=(8,), structured=True, dt=dt, substeps=n)
    assert wm.drift_w == W
    S = (torch.zeros(1, 3), torch.eye(3)[None], v0[None], w0[None], torch.zeros(1, 2), qd0[None])
    gp, gth, gq = wm._drift(S, vn[None], wn[None], qdn[None])  # identity root frame: the drift is the formula itself
    torch.testing.assert_close(gp[0], p)
    torch.testing.assert_close(gth[0], dt * ((1 - W) * w0 + W * wn))
    torch.testing.assert_close(gq[0], dt * ((1 - W) * qd0 + W * qdn))


# ---------------------------------------------------------------- mirror maps of the two models


def _models():
    from muscle_supermimic.assets.robots.mshuman700 import compiled_model as ms_model
    from muscle_supermimic.assets.robots.myofullbody import compiled_model as myo_model
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import FOOT_BODIES as MS_FEET
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES as MS_TRACKED
    from muscle_supermimic.tasks.tracking.config.myofullbody.env_cfgs import FOOT_BODIES as MYO_FEET
    from muscle_supermimic.tasks.tracking.config.myofullbody.env_cfgs import TRACKED_BODIES as MYO_TRACKED

    return {
        "myofullbody": (lambda: myo_model(), MYO_TRACKED, MYO_FEET),
        "mshuman700_locked_hands": (lambda: ms_model(lock_hands=True), MS_TRACKED, MS_FEET),
    }


@pytest.fixture(scope="module", params=["myofullbody", "mshuman700_locked_hands"])
def mirror(request):
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.mirror import Mirror
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    make, tracked, feet = _models()[request.param]
    m = make()
    kin, geo = SkeletonKinematics(tracked, "cpu", m), MuscleGeometry(m, "cpu")
    return Mirror(kin, geo, feet, "cpu"), kin, geo


def test_mirror_maps_are_symmetric_involutions(mirror):
    from muscle_supermimic.tasks.tracking.mdp.mirror import partner_name

    mr, kin, geo = mirror
    # the constructor validated the maps against the model's own asymmetry (docstring of mirror.py): MS-Human-700's
    # skeleton is exact, MyoFullBody's symmetric to 2 mm; muscle paths to < 1 mm but for a few known muscles
    r = mr.residuals
    assert r["positions"] < 3e-3 and r["rotations"] < 1e-2 and r["default_pose"] < 1e-3, r
    assert int((mr.muscle_residual > 1e-3).sum()) <= 8 and int((mr.muscle_residual > 5e-3).sum()) <= 6, r
    assert float(mr.muscle_residual.median()) < 1e-5 and float(mr.muscle_residual.max()) < 5e-2
    names = kin.info.indep_names
    for k, name in enumerate(names):  # the joint map found from the kinematics agrees with the names
        assert names[int(mr.j_src[k])] == partner_name(name), (name, names[int(mr.j_src[k])])
    mus = kin.info.muscle_names
    n_side = 0
    for i, name in enumerate(mus):  # muscles pair by name; a midline muscle maps to itself
        p = mus[int(mr.muscle_perm[i])]
        if p != name:
            n_side += 1
            assert p in (partner_name(name), name + "_left", name + "_L", name + "_l") or name in (p + "_left", p + "_L", p + "_l"), (name, p)
    assert n_side == len(mus)  # no midline muscle in either model
    assert mr.touch_perm.tolist() == [2, 3, 0, 1]  # right heel, right toes, left heel, left toes
    # involutions
    gen = torch.Generator().manual_seed(0)
    S = _state(4, kin.num_q, gen)
    for a, b in zip(mr.body(mr.body(S)), S, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    x = torch.randn(4, geo.num_muscles, generator=gen)
    torch.testing.assert_close(mr.muscles(mr.muscles(x)), x, atol=0, rtol=0)
    t = torch.randn(4, 4, generator=gen)
    torch.testing.assert_close(mr.touch(mr.touch(t)), t, atol=0, rtol=0)
    # a left-side joint motion becomes the same right-side motion; the spine's lateral bending and axial rotation flip
    q0 = mr.q0.clone()
    for name, sign in (("hip_flexion_l", 1.0), ("knee_angle_l", 1.0), ("elbow_flex_l", 1.0), ("elbow_flexion_l", 1.0),
                       ("lat_bending", -1.0), ("axial_rotation", -1.0), ("flex_extension", 1.0),
                       ("L5_S1_LB", -1.0), ("L5_S1_AR", -1.0), ("L5_S1_FE", 1.0)):  # fmt: skip
        if name not in names:
            continue
        q = q0.clone()
        q[names.index(name)] += 0.3
        qm = mr.joints(q)
        assert torch.isclose(qm[names.index(partner_name(name))] - q0[names.index(partner_name(name))], torch.tensor(sign * 0.3)), name


def test_world_model_contact_residual_and_mobility_drift(mirror):
    from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics

    mr, kin, geo = mirror
    tracked = [kin.body_names[i] for i in kin.tracked_idx]
    all_b = not all(n in tracked for n in ("calcn_r", "calcn_l"))
    names = kin.body_names if all_b else tracked
    foot_idx = tuple(names.index(n) for n in ("calcn_r", "calcn_l"))
    probe_r = torch.tensor([[[0.0, -0.05, -0.10], [0.02, -0.05, -0.10], [-0.02, -0.05, -0.10], [0.0, -0.04, -0.10]],
                            [[0.18, -0.05, -0.10], [0.20, -0.05, -0.10], [0.16, -0.05, -0.10], [0.19, -0.04, -0.10]]])
    probes = torch.stack((probe_r, probe_r * torch.tensor([1.0, 1.0, -1.0])))
    anc_r = torch.tensor([[-0.05, -0.05, -0.10], [0.15, -0.05, -0.10]])
    shoe_prior = (
        torch.stack((anc_r, anc_r * torch.tensor([1.0, 1.0, -1.0]))),
        torch.full((2, 2), 0.02),
        torch.full((2, 2), 1e-3),
        torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        torch.zeros(2, 3),
        torch.zeros(2),
        torch.tensor([[1.5e5, 8.0, 2.0e4, -0.5, 0.0, 1.0, 0.05, -1.0, 0.0]]).expand(2, 9).clone(),
    )
    dyn = ShoeImpulseDynamics(kin.info.m, "cpu")
    nq, nm = kin.num_q, geo.num_muscles
    wm = WorldModel(
        nq, nm, 4, hidden=(8,), structured=True, dt=0.01, substeps=5,
        contact_head=True, contact_hidden=(16,), foot_kin=(kin, foot_idx, probes, all_b),
        shoe_prior=shoe_prior, contact_residual=True, contact_dyn=dyn,
    )
    assert wm.contact_residual and wm.has_contact_drift

    gen = torch.Generator().manual_seed(5)
    S = _state(4, nq, gen)
    S1 = _state(4, nq, gen)
    imp_h = torch.randn(4, 12, generator=gen) * 5.0
    t = wm.targets(S, S1, contact_impulse_h=imp_h)
    S1_hat = wm.integrate(S, t, contact_impulse_h=imp_h)
    for a, b in zip(S1_hat, S1, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    # Zero-init contact_net: physical contact output equals analytical prior (+ residual mean) and drives drift
    act = torch.rand(4, nm, generator=gen)
    touch = torch.zeros(4, 4)
    S_hit = ((S[0] * torch.tensor([1.0, 1.0, 0.01])).detach().requires_grad_(True), *S[1:], act, touch)
    body1, _, c_phys = wm.step(S_hit, act, act, return_contact=True)
    _, prior_16 = wm.contact_inputs_and_prior(S_hit, act, act)
    torch.testing.assert_close(c_phys, prior_16, atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        wm.net[0].weight[0, -16:] = 0.5
        wm.contact_net[-1].weight[:, 0] = 0.2
    body2, _, c2 = wm.step(S_hit, act, act, return_contact=True)
    fxyz = wm.contact_force_xyz(S_hit, c2)
    grads = torch.autograd.grad(body2[2].square().sum() + fxyz.square().sum(), [S_hit[0], *wm.contact_net.parameters()])
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(g.abs().max() > 0 for g in grads[:2])


def test_shoe_prior_warp_matches_torch_and_gradients():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp shoe_prior test")
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import shoe_prior_warp

    torch.manual_seed(7)
    B, C = 8, 12
    Pf_cpu = 0.01 * torch.randn(B, 2, 3) - torch.tensor([0.0, 0.0, 0.008])
    Rf_cpu = quat_to_mat(torch.randn(B, 2, 4))
    Vf_cpu = torch.randn(B, 2, 3)
    Wf_cpu = torch.randn(B, 2, 3)
    Ht_cpu = quat_to_mat(torch.randn(B, 4))
    anc = torch.randn(2, C, 3) * 0.04
    rest = torch.full((2, C), 0.02)
    area = torch.full((2, C), 2e-4)
    area[:, -2:] = 0.0  # test padded slots
    fore = (anc[..., 0] >= 0.0).float()
    com = torch.tensor([[0.03, 0.0, 0.01], [0.03, 0.0, 0.01]])
    gh = torch.zeros(2)
    params = torch.tensor([[1.8e5, 12.0, 1.5e4, -0.6, 0.0, 1.0, 0.05, -1.0, 0.0]]).expand(2, 9).clone()
    tot_a = area.sum(-1)

    wm_cpu = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True,
        foot_kin=(None, (0, 1), torch.zeros(2, 2, 4, 3), True),
        shoe_prior=(anc, rest, area, fore, com, gh, params),
    )
    ins_cpu = [x.clone().requires_grad_(True) for x in (Pf_cpu, Rf_cpu, Vf_cpu, Wf_cpu, Ht_cpu)]
    out_cpu = wm_cpu._shoe_prior_grid(*ins_cpu)
    w_loss = torch.randn_like(out_cpu)
    g_cpu = torch.autograd.grad((out_cpu * w_loss).sum(), ins_cpu)

    dev = "cuda:0"
    ins_gpu = [x.to(dev).clone().requires_grad_(True) for x in (Pf_cpu, Rf_cpu, Vf_cpu, Wf_cpu, Ht_cpu)]
    out_gpu = shoe_prior_warp(
        *ins_gpu, anc.to(dev), rest.to(dev), area.to(dev), fore.to(dev),
        com.to(dev), gh.to(dev), params.to(dev), tot_a.to(dev), 0.005, wm_cpu._solid_modulus_pa,
    )
    g_gpu = torch.autograd.grad((out_gpu * w_loss.to(dev)).sum(), ins_gpu)

    torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-3)
    for gg, gc in zip(g_gpu, g_cpu, strict=True):
        torch.testing.assert_close(gg.cpu(), gc, atol=1e-3, rtol=1e-3)


def test_shoe_prior_warp_plantar_mtp_matches_torch_and_gradients():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp shoe_prior plantar/MTP test")
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import shoe_prior_warp

    torch.manual_seed(11)
    B, C = 8, 12
    Pf_cpu = 0.01 * torch.randn(B, 2, 3) - torch.tensor([0.0, 0.0, 0.008])
    # Span oblique (up_z in (0.10, 0.45)), steep (> 0.45), and cutoff (<= 0.10) pitches.
    pitch = torch.linspace(0.0, 1.55, B * 2).reshape(B, 2, 1)
    yaw = 0.2 * torch.randn(B, 2, 1)
    qz = torch.sin(0.5 * pitch)
    qw = torch.cos(0.5 * pitch)
    q_pitch = torch.cat([qw, torch.zeros_like(qz), qz, torch.zeros_like(qz)], dim=-1)
    q_yaw = torch.cat([torch.cos(0.5 * yaw), torch.zeros_like(qz), torch.zeros_like(qz), torch.sin(0.5 * yaw)], dim=-1)
    Rf_cpu = quat_to_mat(q_yaw) @ quat_to_mat(q_pitch)
    Vf_cpu = torch.randn(B, 2, 3)
    Wf_cpu = torch.randn(B, 2, 3)
    Ht_cpu = quat_to_mat(torch.randn(B, 4))
    qm_cpu = -0.35 + 0.1 * torch.randn(B, 2)

    anc = torch.randn(2, C, 3) * 0.04
    rest = torch.full((2, C), 0.025)
    area = torch.full((2, C), 2e-4)
    area[:, -2:] = 0.0
    fore = (anc[..., 0] >= 0.0).float()
    gap0 = torch.linspace(-0.004, 0.010, C).expand(2, C).clone()
    arm_mtp = torch.where(fore > 0.5, -0.05, 0.0)
    p_axis = torch.nn.functional.normalize(torch.tensor([[0.05, -0.03, 1.0], [0.05, 0.03, 1.0]]), dim=-1)
    tilted = torch.ones(2)
    com = torch.tensor([[0.03, 0.0, 0.01], [0.03, 0.0, 0.01]])
    gh = torch.zeros(2)
    params = torch.tensor([[1.8e5, 12.0, 1.5e4, -0.6, 0.0, 1.0, 0.05, -1.0, 0.0]]).expand(2, 9).clone()
    tot_a = area.sum(-1)

    wm_cpu = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True,
        foot_kin=(None, (0, 1), torch.zeros(2, 2, 4, 3), True),
        shoe_prior=(anc, rest, area, fore, com, gh, params, gap0, arm_mtp, p_axis, tilted),
    )
    ins_cpu = [x.clone().requires_grad_(True) for x in (Pf_cpu, Rf_cpu, Vf_cpu, Wf_cpu, Ht_cpu, qm_cpu)]
    out_cpu = wm_cpu._shoe_prior_grid(*ins_cpu)
    w_loss = torch.randn_like(out_cpu)
    g_cpu = torch.autograd.grad((out_cpu * w_loss).sum(), ins_cpu)

    dev = "cuda:0"
    ins_gpu = [x.to(dev).clone().requires_grad_(True) for x in (Pf_cpu, Rf_cpu, Vf_cpu, Wf_cpu, Ht_cpu, qm_cpu)]
    out_gpu = shoe_prior_warp(
        *ins_gpu[:5], anc.to(dev), rest.to(dev), area.to(dev), fore.to(dev),
        com.to(dev), gh.to(dev), params.to(dev), tot_a.to(dev), 0.005, wm_cpu._solid_modulus_pa,
        ins_gpu[5], gap0.to(dev), arm_mtp.to(dev), p_axis.to(dev), tilted.to(dev), wm_cpu._mtp_cutoff,
    )
    g_gpu = torch.autograd.grad((out_gpu * w_loss.to(dev)).sum(), ins_gpu)

    torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-3)
    for gg, gc in zip(g_gpu, g_cpu, strict=True):
        torch.testing.assert_close(gg.cpu(), gc, atol=1e-3, rtol=1e-3)


def test_shoe_prior_multishoe_material_and_legacy_load():
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import SHOE_MATERIAL_DIM

    torch.manual_seed(17)
    B, S, C = 6, 2, 10
    Pf = 0.01 * torch.randn(B, 2, 3) - torch.tensor([0.0, 0.0, 0.008])
    Rf = quat_to_mat(torch.randn(B, 2, 4))
    Vf = torch.randn(B, 2, 3)
    Wf = torch.randn(B, 2, 3)
    Ht = quat_to_mat(torch.randn(B, 4))
    qm = -0.25 + 0.05 * torch.randn(B, 2)
    shoe_id = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.long)

    anc = torch.randn(S, 2, C, 3) * 0.04
    rest = torch.stack((torch.full((2, C), 0.025), torch.full((2, C), 0.032)))
    area = torch.full((S, 2, C), 2e-4)
    area[0, :, -3:] = 0.0  # shoe 0 has fewer columns than shoe 1
    fore = (anc[..., 0] >= 0.0).float()
    gap0 = torch.zeros(S, 2, C)
    arm_mtp = torch.where(fore > 0.5, -0.05, 0.0)
    p_axis = torch.zeros(S, 2, 3)
    p_axis[..., 2] = 1.0
    tilted = torch.ones(S, 2)
    com = torch.zeros(S, 2, 3)
    gh = torch.zeros(S, 2)
    p0 = torch.tensor([1.5e5, 14.0, 1.5e4, -0.6, 0.0, 1.0, 0.05, -1.0, 0.0])
    p1 = torch.tensor([3.8e5, 11.0, 2.2e4, -1.0, 0.0, 1.0, 0.05, -1.0, 0.0])
    params = torch.stack((p0.expand(2, 9), p1.expand(2, 9))).clone()
    mat_props = torch.randn(S, 2, SHOE_MATERIAL_DIM)

    wm_cpu = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True, contact_hidden=(16,),
        foot_kin=(None, (0, 1), torch.zeros(S, 2, 2, 4, 3), True),
        shoe_prior=(anc, rest, area, fore, com, gh, params, gap0, arm_mtp, p_axis, tilted, mat_props),
    )
    assert wm_cpu.has_shoe_material
    assert wm_cpu.contact_in_norm.mean.shape[0] == 18 + 2 + 2 * 1 + 28 + 2 * SHOE_MATERIAL_DIM

    ins_cpu = [x.clone().requires_grad_(True) for x in (Pf, Rf, Vf, Wf, Ht, qm)]
    out_cpu = wm_cpu._shoe_prior_grid(*ins_cpu, shoe_id=shoe_id)
    assert out_cpu.shape == (2, B, 2, 7)

    # Same pose/input on shoe 1 (stiffer G1, more active cols) differs from shoe 0.
    same_cpu = wm_cpu._shoe_prior_grid(
        Pf[:1].expand(2, -1, -1), Rf[:1].expand(2, -1, -1, -1), Vf[:1].expand(2, -1, -1),
        Wf[:1].expand(2, -1, -1), Ht[:1].expand(2, -1, -1), qm[:1].expand(2, -1),
        shoe_id=torch.tensor([0, 1]),
    )
    assert not torch.allclose(same_cpu[:, 0], same_cpu[:, 1])

    # Legacy single-shoe state_dict (no S dim) loads cleanly into single-shoe WorldModel.
    wm_single = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True, contact_hidden=(16,),
        foot_kin=(None, (0, 1), torch.zeros(2, 2, 4, 3), True),
        shoe_prior=(anc[0], rest[0], area[0], fore[0], com[0], gh[0], params[0], gap0[0], arm_mtp[0], p_axis[0], tilted[0]),
    )
    legacy_sd = {k: (v.squeeze(0) if k in wm_single._LEGACY_SHOE_BUFS else v) for k, v in wm_single.state_dict().items()}
    wm_single.load_state_dict(legacy_sd, strict=True)

    if not torch.cuda.is_available():
        return
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import shoe_prior_warp

    dev = "cuda:0"
    w_loss = torch.randn_like(out_cpu)
    g_cpu = torch.autograd.grad((out_cpu * w_loss).sum(), ins_cpu)
    ins_gpu = [x.to(dev).clone().requires_grad_(True) for x in (Pf, Rf, Vf, Wf, Ht, qm)]
    out_gpu = shoe_prior_warp(
        *ins_gpu[:5], anc.to(dev), rest.to(dev), area.to(dev), fore.to(dev),
        com.to(dev), gh.to(dev), params.to(dev), area.sum(-1).to(dev), 0.005, wm_cpu._solid_modulus_pa,
        ins_gpu[5], gap0.to(dev), arm_mtp.to(dev), p_axis.to(dev), tilted.to(dev), wm_cpu._mtp_cutoff,
        shoe_id=shoe_id.to(dev),
    )
    g_gpu = torch.autograd.grad((out_gpu * w_loss.to(dev)).sum(), ins_gpu)
    torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-3)
    for gg, gc in zip(g_gpu, g_cpu, strict=True):
        torch.testing.assert_close(gg.cpu(), gc, atol=1e-3, rtol=1e-3)


def test_shoe_prior_rigid_bed_plantar_mtp_matches_torch_and_finite_diff_grads():
    """Verify unsplit rigid-bed shoe_prior_warp with plantar MTP gap matches CPU PyTorch and FD gradients."""
    torch.manual_seed(42)
    B, S, C = 3, 2, 24
    anc = torch.zeros((S, 2, C, 3))
    for c in range(C):
        anc[:, :, c, 0] = -0.08 + 0.012 * c
        anc[:, :, c, 1] = -0.02 + 0.04 * (c % 2)
        anc[:, :, c, 2] = -0.03
    rest = torch.full((S, 2, C), 0.032)
    area = torch.full((S, 2, C), 1.5e-4)
    fore = (anc[..., 0] > 0.05).float()
    com = torch.zeros((S, 2, 3))
    gh = torch.zeros((S, 2))
    params = torch.tensor([2.5e5, 16.0, 0.0, 0.0, 0.1, 1.0, 0.05, 0.2, 5.0e5]).view(1, 1, 9).expand(S, 2, 9).clone()
    gap0 = torch.full((S, 2, C), 0.001)
    arm_mtp = torch.where(anc[..., 0] > 0.08, -(anc[..., 0] - 0.08), torch.zeros_like(anc[..., 0]))
    p_axis = torch.zeros((S, 2, 3))
    p_axis[..., 2] = 1.0
    tilted = torch.ones((S, 2))

    shoe_prior = (anc, rest, area, fore, com, gh, params, gap0, arm_mtp, p_axis, tilted)
    wm = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True, contact_hidden=(16,),
        foot_kin=(None, (0, 1), torch.zeros(S, 2, 2, 4, 3), True),
        shoe_prior=shoe_prior,
    )
    Pf = torch.tensor([
        [[0.0, 0.0, 0.045], [0.0, 0.2, 0.055]],
        [[0.0, 0.0, 0.050], [0.0, 0.2, 0.042]],
        [[0.0, 0.0, 0.038], [0.0, 0.2, 0.048]],
    ], dtype=torch.float32)
    ang = torch.tensor([[0.42, 0.30], [0.35, 0.48], [0.25, 0.38]])
    Rf = torch.zeros((B, 2, 3, 3))
    for b in range(B):
        for f in range(2):
            a = ang[b, f]
            Rf[b, f] = torch.tensor([[torch.cos(a), 0.0, torch.sin(a)], [0.0, 1.0, 0.0], [-torch.sin(a), 0.0, torch.cos(a)]])
    Vf = 0.2 * torch.randn((B, 2, 3))
    Wf = 1.5 * torch.randn((B, 2, 3))
    Ht = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    qm = torch.tensor([[-0.08, -0.05], [-0.06, -0.09], [-0.04, -0.07]], dtype=torch.float32)
    sid = torch.tensor([0, 1, 0], dtype=torch.long)

    ins_cpu = [x.clone().requires_grad_(True) for x in (Pf, Rf, Vf, Wf, Ht, qm)]
    out_cpu = wm._shoe_prior_grid(*ins_cpu[:5], q_mtp=ins_cpu[5], shoe_id=sid)
    w_loss = torch.randn_like(out_cpu)
    g_cpu = torch.autograd.grad((out_cpu * w_loss).sum(), ins_cpu)
    assert float(g_cpu[5].abs().max()) > 1e-2

    if not torch.cuda.is_available():
        return
    wm_gpu = copy.deepcopy(wm).to("cuda:0")
    ins_gpu = [x.to("cuda:0").clone().requires_grad_(True) for x in (Pf, Rf, Vf, Wf, Ht, qm)]
    out_gpu = wm_gpu._shoe_prior_grid(*ins_gpu[:5], q_mtp=ins_gpu[5], shoe_id=sid.to("cuda:0"))
    g_gpu = torch.autograd.grad((out_gpu * w_loss.to("cuda:0")).sum(), ins_gpu)
    torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-3)
    for gg, gc in zip(g_gpu, g_cpu, strict=True):
        torch.testing.assert_close(gg.cpu(), gc, atol=1e-3, rtol=1e-3)

    # Central finite-difference check on q_mtp gradient of CUDA Warp kernel.
    eps = 1e-4
    g_qm_fd = torch.zeros_like(qm)
    sid_gpu = sid.to("cuda:0")
    w_gpu = w_loss.to("cuda:0")
    with torch.no_grad():
        for b in range(B):
            for f in range(2):
                qp = qm.clone()
                qm_ = qm.clone()
                qp[b, f] += eps
                qm_[b, f] -= eps
                lp = (wm_gpu._shoe_prior_grid(*[x.to("cuda:0") for x in (Pf, Rf, Vf, Wf, Ht)], q_mtp=qp.to("cuda:0"), shoe_id=sid_gpu) * w_gpu).sum()
                lm = (wm_gpu._shoe_prior_grid(*[x.to("cuda:0") for x in (Pf, Rf, Vf, Wf, Ht)], q_mtp=qm_.to("cuda:0"), shoe_id=sid_gpu) * w_gpu).sum()
                g_qm_fd[b, f] = (lp - lm).cpu() / (2.0 * eps)
    torch.testing.assert_close(g_gpu[5].cpu(), g_qm_fd, atol=2e-3, rtol=2e-2)


def test_shoe_prior_tilted_no_inv_cos_matches_live_equilibrium_and_finite_diff_grads():
    """Verify tilted shoe_prior matches live ColumnBed equilibrium across 0-75 deg (no inv_cos blow-up) and FD grads."""
    import math
    from types import SimpleNamespace

    import numpy as np
    from digital_shoe.column_bed import TOP_BONDED, ColumnBed
    from digital_shoe.runtime import FoundationConfig, ShoeMaterial

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for ColumnBed / Warp shoe_prior parity test")

    import warp as wp

    rest_len = 0.032
    area_val = 2.0e-3
    pen_m = 0.012
    mat = ShoeMaterial(
        instantaneous_shear_modulus_pa=2.5e5,
        hyperfoam_exponent=16.0,
        equilibrium_fraction=1.0,
        maxwell_relaxation_time_s=0.01,
        pasternak_n_per_m=0.0,
        slider_modulus_pa=0.0,
        slider_yield_pa=0.0,
        effective_poisson_ratio=0.0,
    )
    fcfg = FoundationConfig(ground_height_m=0.0, mu=0.0, normal_damping=0.0)
    # Provide a flat plantar triangle at z = rest_len so ColumnBed enables tilted_plantar=True with zero gap.
    plantar_verts = np.array([[-0.1, -0.1, rest_len], [0.1, -0.1, rest_len], [0.0, 0.1, rest_len]], dtype=np.float32)
    plantar_faces = np.array([[0, 2, 1]], dtype=np.int32)
    bed = ColumnBed(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([rest_len], dtype=np.float32),
        np.array([area_val], dtype=np.float32),
        np.array([[-1, -1, -1, -1]], dtype=np.int32),
        0.01,
        np.array([TOP_BONDED], dtype=np.int32),
        mat,
        fcfg,
        np.array([0], dtype=np.int32),
        wp.array(np.zeros((1, 3), dtype=np.float32), dtype=wp.vec3, device="cuda:0"),
        device="cuda:0",
        plantar_surface=(plantar_verts, plantar_faces),
        plantar_axis_local=(0.0, 0.0, 1.0),
    )
    assert bed.bed.tilted_plantar == 1
    bed.set_timesteps(0.0005)
    p0 = bed.bed.params.numpy()[0]
    param_keys = ("g_eq", "alpha", "g_eq2", "alpha2", "beta", "one_minus_two_poisson",
                  "stretch_floor", "onset_stretch", "onset_pressure")
    params = torch.tensor([float(p0[k]) for k in param_keys], dtype=torch.float32).view(1, 1, 9).expand(1, 2, 9).clone()
    anc = torch.zeros((1, 2, 1, 3), dtype=torch.float32)
    rest = torch.full((1, 2, 1), rest_len, dtype=torch.float32)
    area = torch.full((1, 2, 1), area_val, dtype=torch.float32)
    fore = torch.ones((1, 2, 1), dtype=torch.float32)
    com = torch.zeros((1, 2, 3), dtype=torch.float32)
    gh = torch.zeros((1, 2), dtype=torch.float32)
    gap0 = torch.zeros((1, 2, 1), dtype=torch.float32)
    arm_mtp = torch.zeros((1, 2, 1), dtype=torch.float32)
    p_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32).view(1, 1, 3).expand(1, 2, 3).clone()
    tilted = torch.ones((1, 2), dtype=torch.float32)
    wm = WorldModel(
        2, 1, 4, hidden=(8,), dt=0.01, contact_head=True, contact_hidden=(16,),
        foot_kin=(None, (0, 1), torch.zeros(1, 2, 2, 4, 3), True),
        shoe_prior=(anc, rest, area, fore, com, gh, params, gap0, arm_mtp, p_axis, tilted),
    )
    wm_gpu = copy.deepcopy(wm).to("cuda:0")

    carrier = SimpleNamespace(
        body_q=wp.zeros(1, dtype=wp.transform, device="cuda:0"),
        body_qd=wp.zeros(1, dtype=wp.spatial_vector, device="cuda:0"),
        body_f=wp.zeros(1, dtype=wp.spatial_vector, device="cuda:0"),
    )
    for pitch_deg in (0.0, 20.0, 45.0, 65.0, 75.0):
        a = math.radians(pitch_deg)
        ca, sa = math.cos(a), math.sin(a)
        bed.reset(wp.array([True], dtype=wp.bool, device="cuda:0"))
        q_xyzw = (0.0, math.sin(0.5 * a), 0.0, math.cos(0.5 * a))
        carrier.body_q.assign(np.array([[0.0, 0.0, -pen_m, *q_xyzw]], dtype=np.float32))
        carrier.body_qd.zero_()
        bed.apply(carrier)
        fz_live = float(carrier.body_f.numpy()[0, 2])

        Pf = torch.tensor([[[0.0, 0.0, -pen_m], [0.0, 0.0, -pen_m]]], dtype=torch.float32)
        Rf = torch.tensor([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=torch.float32).view(1, 1, 3, 3).expand(1, 2, 3, 3).clone()
        Vf = torch.zeros_like(Pf)
        Wf = torch.zeros_like(Pf)
        Ht = torch.eye(3, dtype=torch.float32).unsqueeze(0)
        fz_cpu = float(wm._shoe_prior_grid(Pf, Rf, Vf, Wf, Ht)[0, 0, 0, 0]) * 1000.0
        fz_gpu = float(wm_gpu._shoe_prior_grid(Pf.cuda(), Rf.cuda(), Vf.cuda(), Wf.cuda(), Ht.cuda())[0, 0, 0, 0]) * 1000.0
        np.testing.assert_allclose(fz_cpu, fz_live, rtol=1e-3, atol=0.1, err_msg=f"CPU mismatch at {pitch_deg} deg")
        np.testing.assert_allclose(fz_gpu, fz_live, rtol=1e-3, atol=0.1, err_msg=f"GPU mismatch at {pitch_deg} deg")

    # Central finite-difference check on _shoe_prior_bwd across both rolloff (65 deg) and plateau (35 deg) angles.
    torch.manual_seed(7)
    Pf_fd = torch.tensor([[[0.0, 0.0, -0.011], [0.0, 0.1, -0.013]]], dtype=torch.float32, device="cuda:0")
    Rf_fd = torch.stack([
        torch.tensor([[math.cos(math.radians(65.0)), 0.0, math.sin(math.radians(65.0))],
                      [0.0, 1.0, 0.0],
                      [-math.sin(math.radians(65.0)), 0.0, math.cos(math.radians(65.0))]]),
        torch.tensor([[math.cos(math.radians(35.0)), 0.0, math.sin(math.radians(35.0))],
                      [0.0, 1.0, 0.0],
                      [-math.sin(math.radians(35.0)), 0.0, math.cos(math.radians(35.0))]]),
    ]).unsqueeze(0).to("cuda:0")
    Vf_fd = torch.tensor([[[0.1, -0.05, -0.25], [-0.1, 0.05, -0.15]]], dtype=torch.float32, device="cuda:0")
    Wf_fd = torch.tensor([[[0.4, -0.8, 0.2], [-0.3, 0.6, -0.1]]], dtype=torch.float32, device="cuda:0")
    Ht_fd = torch.eye(3, dtype=torch.float32, device="cuda:0").unsqueeze(0)
    w_loss = torch.randn((2, 1, 2, 7), dtype=torch.float32, device="cuda:0")
    w_loss[..., 6] = 0.0

    ins = [x.clone().requires_grad_(True) for x in (Pf_fd, Rf_fd, Vf_fd, Wf_fd, Ht_fd)]
    out = wm_gpu._shoe_prior_grid(*ins)
    grads = torch.autograd.grad((out * w_loss).sum(), ins)
    eps = 1e-4
    for idx, (x0, g_an) in enumerate(zip((Pf_fd, Rf_fd, Vf_fd, Wf_fd, Ht_fd), grads, strict=True)):
        g_fd = torch.zeros_like(x0)
        flat0 = x0.reshape(-1)
        flat_g = g_fd.reshape(-1)
        for j in range(flat0.numel()):
            xp = flat0.clone()
            xm = flat0.clone()
            xp[j] += eps
            xm[j] -= eps
            args_p = [x.clone() for x in (Pf_fd, Rf_fd, Vf_fd, Wf_fd, Ht_fd)]
            args_m = [x.clone() for x in (Pf_fd, Rf_fd, Vf_fd, Wf_fd, Ht_fd)]
            args_p[idx] = xp.view_as(x0)
            args_m[idx] = xm.view_as(x0)
            lp = (wm_gpu._shoe_prior_grid(*args_p) * w_loss).sum().item()
            lm = (wm_gpu._shoe_prior_grid(*args_m) * w_loss).sum().item()
            flat_g[j] = (lp - lm) / (2.0 * eps)
        torch.testing.assert_close(g_an, g_fd, atol=5e-3, rtol=2e-2)


def test_shoe_impulse_dynamics_uses_body_inertia_updates():
    """Verify ShoeImpulseDynamics incorporates combined foot+shoe mass/COM/inertia without mutating MjModel."""
    import mujoco
    import numpy as np

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import _combine_body_with_shoe_mass

    m_bare = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    m_ref = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    d_bare = mujoco.MjData(m_bare)
    mujoco.mj_kinematics(m_bare, d_bare)

    anchors = np.array([[0.05, 0.0, -0.04], [0.12, 0.02, -0.04], [-0.03, -0.02, -0.04]], dtype=np.float64)
    rest = np.full(3, 0.032, dtype=np.float64)
    updates = []
    for side, shoe_mass in (("r", 0.204), ("l", 0.173)):
        bid = m_bare.body(f"calcn_{side}").id
        up_local = d_bare.xmat[bid].reshape(3, 3)[2, :]
        m_tot, c_tot, i_tot, q_tot = _combine_body_with_shoe_mass(m_bare, bid, anchors, rest, up_local, shoe_mass)
        updates.append((bid, m_tot, c_tot, i_tot, q_tot))
        m_ref.body_mass[bid] = m_tot
        m_ref.body_ipos[bid] = c_tot
        m_ref.body_inertia[bid] = i_tot
        m_ref.body_iquat[bid] = q_tot

    bare_mass_before = m_bare.body_mass.copy()
    bare_ipos_before = m_bare.body_ipos.copy()
    dyn_upd = ShoeImpulseDynamics(m_bare, "cpu", dtype=torch.float64, body_inertia_updates=updates)
    dyn_ref = ShoeImpulseDynamics(m_ref, "cpu", dtype=torch.float64)
    dyn_bare = ShoeImpulseDynamics(m_bare, "cpu", dtype=torch.float64)

    np.testing.assert_array_equal(m_bare.body_mass, bare_mass_before)
    np.testing.assert_array_equal(m_bare.body_ipos, bare_ipos_before)

    q = torch.zeros((2, dyn_upd.kin.num_q), dtype=torch.float64)
    q[1, 0] = 0.25
    M_upd, JT_upd = dyn_upd.matrices_root(q)
    M_ref, JT_ref = dyn_ref.matrices_root(q)
    M_bare, JT_bare = dyn_bare.matrices_root(q)
    torch.testing.assert_close(M_upd, M_ref, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(JT_upd, JT_ref, atol=1e-10, rtol=1e-10)
    assert float((JT_upd - JT_bare).abs().max()) > 5e-3
    assert float((M_upd - M_bare).abs().max()) > 1e-2


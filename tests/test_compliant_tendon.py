"""Unit tests for real-time MuJoCo-Warp compliant series-elastic tendon physics."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco_warp as mjwarp
import numpy as np
import pytest
import torch
import warp as wp

from muscle_supermimic.assets.robots.mshuman700 import get_mshuman700_cfg
from muscle_supermimic.tasks.tracking.mdp.compliant_tendon import CompliantTendonPhysics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp")
def test_compliant_tendon_physics_step_and_force_injection():
    model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn().compile()
    wm = mjwarp.put_model(model)
    wd = mjwarp.make_data(model, nworld=2)
    sim = SimpleNamespace(wp_model=wm, wp_data=wd, wp_device=wp.get_device("cuda:0"), device="cuda:0")

    ct = CompliantTendonPhysics(sim, model, decimation=20)
    # MuJoCo built-in rigid muscle gainprm/biasprm F0 on GPU must be zeroed.
    assert float(wp.to_torch(wm.actuator_gainprm)[..., 2].abs().max()) == 0.0
    assert float(wp.to_torch(wm.actuator_biasprm)[..., 2].abs().max()) == 0.0

    # Reset fiber lengths to equilibrium.
    ct.reset(torch.tensor([0, 1], device="cuda:0"))
    lm0 = ct.l_m_norm.clone()
    assert torch.isfinite(lm0).all()
    assert (lm0 >= 0.5).all() and (lm0 <= 1.3).all()

    # Excite muscles and step 20 substeps: fiber should shorten to stretch the series tendon and produce pulling torque.
    wp.to_torch(wd.ctrl).fill_(0.5)
    wp.to_torch(wd.act).fill_(0.5)
    ct.begin_step()
    for _ in range(20):
        mjwarp.step1(wm, wd)
        ct.apply(scoped=False, sync_tendons=False, clear_qfrc=True)
        mjwarp.step2(wm, wd)

    assert torch.isfinite(ct.l_m_norm).all()
    assert torch.isfinite(ct.step_v_fiber).all()
    assert torch.isfinite(ct.step_f_tendon).all()
    assert float(ct.step_f_tendon.max()) > 50.0, "Active muscles should generate positive elastic tendon force"
    assert float(wp.to_torch(wd.qfrc_applied).abs().max()) > 1.0, "Tendon force should inject joint torque via ten_J"
    # Masked reset should restore fiber length cleanly.
    ct.reset(torch.tensor([True, False], device="cuda:0"), masked=True)
    assert torch.isfinite(ct.l_m_norm).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp")
def test_compliant_tendon_torque_matches_rigid_direction():
    model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn().compile()
    wm_r = mjwarp.put_model(model)
    wd_r = mjwarp.make_data(model, nworld=1)
    wp.to_torch(wd_r.act).fill_(0.5)
    wp.to_torch(wd_r.ctrl).fill_(0.5)
    mjwarp.forward(wm_r, wd_r)
    qfrc_rigid = wp.to_torch(wd_r.qfrc_actuator)[0].cpu().numpy().copy()

    wm_c = mjwarp.put_model(model)
    wd_c = mjwarp.make_data(model, nworld=1)
    sim_c = SimpleNamespace(wp_model=wm_c, wp_data=wd_c, wp_device=wp.get_device("cuda:0"), device="cuda:0")
    ct = CompliantTendonPhysics(sim_c, model, decimation=20)
    mjwarp.step1(wm_c, wd_c)
    ct.reset(torch.tensor([0], device="cuda:0"))
    wp.to_torch(wd_c.act).fill_(0.5)
    wp.to_torch(wd_c.ctrl).fill_(0.5)
    for _ in range(40):
        mjwarp.step1(wm_c, wd_c)
        ct.apply(scoped=False, sync_tendons=False, clear_qfrc=True)
    qfrc_comp = wp.to_torch(wd_c.qfrc_applied)[0].cpu().numpy().copy()
    cos_sim = float(np.dot(qfrc_rigid, qfrc_comp) / (np.linalg.norm(qfrc_rigid) * np.linalg.norm(qfrc_comp) + 1e-9))
    assert cos_sim > 0.90, f"Compliant tendon torque direction mismatch: cos_sim={cos_sim:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp")
def test_compliant_tendon_uses_physics_dt_and_consistent_fiber_velocity():
    # Template XML model has default timestep 0.002s, while training/eval runs at physics_dt=0.0005s.
    template_model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn().compile()
    sim_model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn().compile()
    sim_model.opt.timestep = 0.0005
    assert template_model.opt.timestep != sim_model.opt.timestep

    wm = mjwarp.put_model(sim_model)
    wd = mjwarp.make_data(sim_model, nworld=1)
    sim = SimpleNamespace(
        mj_model=sim_model, wp_model=wm, wp_data=wd, wp_device=wp.get_device("cuda:0"), device="cuda:0"
    )

    # Without explicit dt, should inherit sim.mj_model.opt.timestep (not template_model.opt.timestep).
    ct_auto = CompliantTendonPhysics(sim, template_model, decimation=20)
    assert ct_auto.dt == pytest.approx(0.0005)

    # With explicit dt, integrated fiber displacement over decimation substeps must equal step_v_fiber * step_dt.
    decimation = 20
    dt = 0.0005
    ct = CompliantTendonPhysics(sim, template_model, decimation=decimation, dt=dt)
    assert ct.dt == pytest.approx(dt)
    mjwarp.step1(wm, wd)
    ct.reset(torch.tensor([0], device="cuda:0"))
    lm0 = ct.l_m_norm.clone()
    wp.to_torch(wd.ctrl).fill_(0.5)
    wp.to_torch(wd.act).fill_(0.5)
    ct.begin_step()
    for _ in range(decimation):
        mjwarp.step1(wm, wd)
        ct.apply(scoped=False, sync_tendons=False, clear_qfrc=True)
        mjwarp.step2(wm, wd)

    l_opt = wp.to_torch(ct.l_opt_wp)
    # Exclude any muscle that hit the [0.4, 1.6] clamp boundary.
    unclamped = (ct.l_m_norm[0] > 0.41) & (ct.l_m_norm[0] < 1.59)
    assert bool(unclamped.any())
    dlf_dt = ((ct.l_m_norm[0] - lm0[0]) * l_opt) / (decimation * dt)
    v_rec = ct.step_v_fiber[0]
    err = (dlf_dt[unclamped] - v_rec[unclamped]).abs().max().item()
    assert err < 1e-4, f"Integrated dl_f/dt disagrees with step_v_fiber by {err:.6f} m/s"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp")
def test_compliant_tendon_scales_lopt_and_applies_pennation_angle():
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.metabolics import RAJAGOPAL_PENNATION_ANGLE_RAD, extract_muscle_params

    scale = SubjectScale(mass_kg=75.75, femur_scale=(1.12, 1.12), tibia_scale=(1.10, 1.10))
    model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=scale).spec_fn().compile()
    wm = mjwarp.put_model(model)
    wd = mjwarp.make_data(model, nworld=1)
    sim = SimpleNamespace(mj_model=model, wp_model=wm, wp_data=wd, wp_device=wp.get_device("cuda:0"), device="cuda:0")

    ct = CompliantTendonPhysics(sim, model, decimation=20, dt=0.0005)
    params = extract_muscle_params(model, body_mass_kg=scale.mass_kg)
    np.testing.assert_allclose(wp.to_torch(ct.l_opt_wp).cpu().numpy(), params.l_opt, rtol=1e-5)

    sol_i = list(params.names).index("soleus_r")
    assert float(wp.to_torch(ct.sin_alpha0_wp)[sol_i]) == pytest.approx(
        np.sin(RAJAGOPAL_PENNATION_ANGLE_RAD["soleus"]), rel=1e-5
    )
    mjwarp.step1(wm, wd)
    ct.reset(torch.tensor([0], device="cuda:0"))
    lm_sol = float(ct.l_m_norm[0, sol_i])
    sin_a0 = float(wp.to_torch(ct.sin_alpha0_wp)[sol_i])
    cos_a = float(np.sqrt(1.0 - (sin_a0 / lm_sol) ** 2))
    l_mtu = float(wp.to_torch(wd.ten_length)[0, model.actuator_trnid[sol_i, 0]])
    l_t = l_mtu - lm_sol * float(params.l_opt[sol_i]) * cos_a
    # Exact pennation equilibrium reset places tendon right at slack length (when unclamped).
    if 0.51 < lm_sol < 1.29:
        assert l_t == pytest.approx(float(wp.to_torch(ct.l_t_slack_wp)[sol_i]), abs=1e-4)

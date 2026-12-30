"""Analytic activation dynamics against MuJoCo stepping the full model."""

import mujoco
import numpy as np
import torch

from muscle_supermimic.assets.robots.mshuman700 import compiled_model
from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation


def test_activation_matches_mujoco():
    m = compiled_model()
    m.opt.timestep = 0.002
    substeps = 10
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.5  # in the air: contacts do not matter for the activation
    rng = np.random.default_rng(0)
    mus = MuscleActivation(m, substeps, m.opt.timestep, "cpu")
    act = torch.tensor(rng.uniform(0, 1, m.na))
    d.act[:] = act.numpy()
    for _ in range(4):
        ctrl = rng.uniform(0, 1, m.nu)
        d.ctrl[:] = ctrl
        mean_mj = np.zeros(m.na)
        for _ in range(substeps):
            mean_mj += d.act / substeps
            mujoco.mj_step(m, d)
        act, mean = mus.step(act.float(), torch.tensor(ctrl, dtype=torch.float32))
        np.testing.assert_allclose(act.numpy(), d.act, atol=1e-6)
        np.testing.assert_allclose(mean.numpy(), mean_mj, atol=1e-6)
        act = torch.tensor(d.act.copy())


def test_activation_warp_matches_torch_fwd_and_bwd():
    if not torch.cuda.is_available():
        return
    m = compiled_model()
    for smooth_val in (0.0, 0.05):
        m.actuator_dynprm[:, 2] = smooth_val
        mus = MuscleActivation(m, substeps=20, dt=0.0005, device="cuda:0")
        torch.manual_seed(0)
        act0 = torch.rand(64, m.na, device="cuda:0")
        ctrl0 = torch.rand(64, m.nu, device="cuda:0") * 1.2 - 0.1  # exercise [0, 1] clamp boundaries too
        w_a = torch.randn_like(act0)
        w_m = torch.randn_like(act0)

        a_ref = act0.clone().requires_grad_(True)
        c_ref = ctrl0.clone().requires_grad_(True)
        out_a_ref, out_m_ref = mus._step_torch(a_ref, c_ref)
        (out_a_ref * w_a + out_m_ref * w_m).sum().backward()

        a_wp = act0.clone().requires_grad_(True)
        c_wp = ctrl0.clone().requires_grad_(True)
        out_a_wp, out_m_wp = mus.step(a_wp, c_wp)
        (out_a_wp * w_a + out_m_wp * w_m).sum().backward()

        torch.testing.assert_close(out_a_wp, out_a_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_m_wp, out_m_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(a_wp.grad, a_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(c_wp.grad, c_ref.grad, atol=1e-5, rtol=1e-5)

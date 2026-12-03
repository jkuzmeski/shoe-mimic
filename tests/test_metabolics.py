"""Unit tests for OpenSim-faithful muscle metabolic cost and running economy calculations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from muscle_supermimic.assets.robots.mshuman700 import get_mshuman700_cfg
from muscle_supermimic.tasks.tracking.mdp.metabolics import (
    O2_ENERGY_EQUIV_J_PER_ML,
    MuscleMetabolicParams,
    TorchMetabolicCost,
    bhargava2004,
    detect_stride_window,
    extract_muscle_params,
    infer_excitation,
    summarize_running_economy,
    umberger2010_uchida2016,
)


def _single_muscle_params(f_slow: float = 0.5, mass: float = 0.5, body_mass: float = 70.0) -> MuscleMetabolicParams:
    return MuscleMetabolicParams(
        names=("test_r",),
        f_max=np.array([2000.0]),
        l_opt=np.array([0.08]),
        l_t_slack=np.array([0.25]),
        mass=np.array([mass]),
        f_slow=np.array([f_slow]),
        vmax=np.array([10.0]),
        tau_act=np.array([0.01]),
        tau_deact=np.array([0.04]),
        body_mass_kg=body_mass,
        lr0=np.array([0.2]),
        lr1=np.array([0.3]),
        range0=np.array([0.75]),
        range1=np.array([1.05]),
        lmin=np.array([0.5]),
        lmax=np.array([1.6]),
        mj_vmax=np.array([1.5]),
        fvmax=np.array([1.4]),
    )


def _make_states(act: float, exc: float | None = None, l_norm: float = 1.0, v_norm: float = 0.0, f_act: float = 0.0):
    exc = act if exc is None else exc
    l_opt = 0.08
    return {
        "act": np.array([[act]]),
        "exc": np.array([[exc]]),
        "ten_len": np.array([[0.25]]),
        "v_fiber": np.array([[v_norm * l_opt]]),
        "l_norm": np.array([[l_norm]]),
        "v_norm": np.array([[v_norm]]),
        "fl": np.array([[1.0]]),
        "f_iso": np.array([[2000.0 * act]]),
        "f_act": np.array([[f_act]]),
    }


def test_umberger_zero_activation_floor_and_basal():
    p = _single_muscle_params(mass=0.5, body_mass=70.0)
    out = umberger2010_uchida2016(_make_states(0.0), p)
    # 1.0 W/kg floor * 0.5 kg = 0.5 W muscle, plus 1.2 * 70 = 84 W basal.
    assert out["net_w"][0] == pytest.approx(0.5)
    assert out["basal_w"][0] == pytest.approx(84.0)
    assert out["gross_w"][0] == pytest.approx(84.5)


def test_bhargava_zero_activation_and_basal():
    p = _single_muscle_params(mass=0.5, body_mass=70.0)
    out = bhargava2004(_make_states(0.0), p)
    assert out["net_w"][0] == pytest.approx(0.0)
    assert out["gross_w"][0] == pytest.approx(84.0)


def test_uchida_orderly_recruitment_lowers_low_activation_cost_and_converges_at_max():
    p = _single_muscle_params(f_slow=0.5, mass=1.0)
    s_low = _make_states(0.15)
    u_low = umberger2010_uchida2016(s_low, p, use_uchida_recruitment=True)
    v_low = umberger2010_uchida2016(s_low, p, use_uchida_recruitment=False)
    assert u_low["net_w"][0] < v_low["net_w"][0]

    s_max = _make_states(1.0)
    u_max = umberger2010_uchida2016(s_max, p, use_uchida_recruitment=True)
    v_max = umberger2010_uchida2016(s_max, p, use_uchida_recruitment=False)
    assert u_max["net_w"][0] == pytest.approx(v_max["net_w"][0], rel=1e-6)


def test_concentric_vs_isometric_vs_eccentric():
    p = _single_muscle_params(mass=0.5)
    iso = _make_states(0.5, v_norm=0.0, f_act=1000.0)
    conc = _make_states(0.5, v_norm=-2.0, f_act=600.0)
    ecc = _make_states(0.5, v_norm=2.0, f_act=1200.0)

    for fn in (umberger2010_uchida2016, bhargava2004):
        e_iso = fn(iso, p)["net_w"][0]
        e_conc = fn(conc, p)["net_w"][0]
        e_ecc = fn(ecc, p)["net_w"][0]
        assert e_conc > e_iso
        assert e_ecc >= 0.0


def test_infer_excitation_constant_and_ramp():
    dt = 0.01
    tau_act = np.array([0.01])
    tau_deact = np.array([0.04])
    const_a = np.full((20, 1), 0.35)
    assert np.allclose(infer_excitation(const_a, dt, tau_act, tau_deact), 0.35)

    # Rising activation requires excitation > activation.
    ramp_a = np.linspace(0.1, 0.5, 40)[:, None]
    u = infer_excitation(ramp_a, dt, tau_act, tau_deact)
    assert np.all(u[1:-1] > ramp_a[1:-1])


def test_running_economy_units_and_stride_window():
    p = _single_muscle_params(mass=1.0, body_mass=70.0)
    T, fps = 200, 100.0
    speed = 4.0
    t = np.arange(T) / fps
    root_pos = np.stack([speed * t, np.zeros(T), np.ones(T)], axis=-1)
    # 10 W/kg net + 1.2 W/kg basal = 11.2 W/kg gross.
    metab = {
        "muscle_w": np.full((T, 1), 700.0),
        "am_w": np.full((T, 1), 400.0),
        "sl_w": np.full((T, 1), 150.0),
        "work_w": np.full((T, 1), 150.0),
        "basal_w": np.full(T, 84.0),
        "net_w": np.full(T, 700.0),
        "gross_w": np.full(T, 784.0),
    }
    s = summarize_running_economy(metab, root_pos, fps, p)
    assert s["speed_mps"] == pytest.approx(speed, rel=1e-6)
    assert s["gross_power_w_kg"] == pytest.approx(11.2, rel=1e-6)
    assert s["cot_gross_j_kg_m"] == pytest.approx(11.2 / 4.0, rel=1e-6)
    assert s["vo2_gross_ml_kg_min"] == pytest.approx(11.2 * 60.0 / O2_ENERGY_EQUIV_J_PER_ML, rel=1e-6)
    assert s["running_economy_gross_ml_o2_kg_km"] == pytest.approx((11.2 / 4.0) * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML, rel=1e-6)

    # Synthetic 3-stride GRF signal.
    grf = np.zeros((300, 2))
    for strike in (20, 90, 160, 230):
        grf[strike : strike + 25, 0] = 1500.0
    start, end, n_strides = detect_stride_window(grf)
    assert (start, end, n_strides) == (20, 230, 3)


def test_mshuman700_locomotion_muscle_mass_is_physiological():
    spec = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn()
    model = spec.compile()
    params = extract_muscle_params(model, body_mass_kg=66.5)
    assert len(params.names) == 100
    total_muscle_mass = float(params.mass.sum())
    # Anatomical bilateral lower-limb muscle mass is ~16-24 kg (~25-35% of body mass).
    assert 12.0 < total_muscle_mass < 26.0, f"Unexpected lower-limb muscle mass: {total_muscle_mass:.2f} kg"


def test_torch_metabolic_cost_differentiable_and_matches_numpy():
    spec = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn()
    model = spec.compile()
    tmc = TorchMetabolicCost(model, device="cpu", body_mass_kg=66.5)
    params = extract_muscle_params(model, body_mass_kg=66.5)

    B, M = 4, model.nu
    # Test at l_norm > 1.0 so length-dependent Umberger scaling has non-zero d/dL gradient.
    L = torch.tensor(params.lr1, dtype=torch.float32).expand(B, M).clone().requires_grad_(True)
    Ld = torch.full((B, M), -0.05, dtype=torch.float32, requires_grad=True)
    f_act_cap = torch.tensor(params.f_max, dtype=torch.float32).expand(B, M).clone().requires_grad_(True)
    act = torch.full((B, M), 0.25, dtype=torch.float32, requires_grad=True)
    exc = torch.full((B, M), 0.20, dtype=torch.float32, requires_grad=True)

    # Check finite gradients with compliant tendons enabled.
    p_comp = tmc.net_power_w_kg(L, Ld, f_act_cap, act, exc, compliant_tendons=True)
    assert p_comp.shape == (B,)
    assert torch.isfinite(p_comp).all()
    p_comp.sum().backward()
    for tensor in (L, Ld, f_act_cap, act, exc):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    # Decreasing excitation while shortening (tendon recoil) reduces concentric cost vs rigid tendon.
    p_rigid = tmc.net_power_w_kg(L.detach(), Ld.detach(), f_act_cap.detach(), act.detach(), exc.detach(), compliant_tendons=False)
    assert (p_comp.detach() < p_rigid).all()

    # Check rigid-tendon numerical agreement with NumPy Umberger10+Uchida16 at l_norm = 0.90 <= 1.0.
    L_mid = torch.tensor(0.5 * (params.lr0 + params.lr1), dtype=torch.float32).expand(B, M)
    p_rigid_mid = tmc.net_power_w_kg(L_mid, Ld.detach(), f_act_cap.detach(), act.detach(), exc.detach(), compliant_tendons=False)
    states = {
        "act": act.detach().numpy(),
        "exc": exc.detach().numpy(),
        "v_fiber": Ld.detach().numpy(),
        "l_norm": np.full((B, M), 0.9),
        "v_norm": Ld.detach().numpy() / params.l_opt[None, :],
        "fl": np.ones((B, M)),
        "f_act": (f_act_cap * act).detach().numpy(),
    }
    np_net_w_kg = umberger2010_uchida2016(states, params, use_uchida_recruitment=True)["net_w"] / params.body_mass_kg
    assert np.allclose(p_rigid_mid.numpy(), np_net_w_kg, rtol=1e-3, atol=1e-3)

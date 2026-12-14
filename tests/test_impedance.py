"""Unit tests for physiological ImpedanceMuscleMapper (metabolic QP, FISTA convergence, co-contraction, checkpoints)."""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pytest
import torch


def _build_locomotion_mapper_context():
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
    from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
    from muscle_supermimic.tasks.tracking.mdp.metabolics import TorchMetabolicCost
    from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    passive = ("mtp_angle_r", "mtp_angle_l")
    tracked = tuple(b for b in TRACKED_BODIES[:9] if not b.startswith("toes_"))
    kin = SkeletonKinematics(tracked, "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    muscle = MuscleActivation(m, 20, 0.0005, "cpu")
    met = TorchMetabolicCost(m, "cpu")
    control_names = [n for n in kin.info.indep_names if n not in passive]
    muscle_names = list(kin.info.muscle_names)
    return m, kin, geo, muscle, met, passive, control_names, muscle_names


def _stance_state(kin, muscle_names: list[str], act: torch.Tensor | None = None):
    q = torch.zeros((1, kin.num_q), dtype=torch.float32)
    qd = torch.zeros((1, kin.num_q), dtype=torch.float32)
    q[0, kin.info.indep_names.index("hip_flexion_r")] = 0.25
    q[0, kin.info.indep_names.index("knee_angle_r")] = 0.45
    q[0, kin.info.indep_names.index("ankle_angle_r")] = 0.15
    p = torch.tensor([[0.0, 0.0, 0.92]])
    R = torch.eye(3).unsqueeze(0)
    v = torch.zeros((1, 3))
    w = torch.zeros((1, 3))
    if act is None:
        act = torch.zeros((1, len(muscle_names)), dtype=torch.float32)
    touch = torch.zeros((1, 4), dtype=torch.float32)
    return (p, R, v, w, q, qd, act, touch)


def _achieved_torque(mapper, S, u: torch.Tensor) -> torch.Tensor:
    q, qd = S[4], S[5]
    L, Ld, J_L = mapper.geo.length_moment_arms(q, qd)
    act_cur = S[6] if (len(S) > 6 and S[6] is not None) else None
    f_act, f_pass = mapper.hill_gains(L, Ld, act_cur)
    R = -J_L[..., mapper.control].transpose(-1, -2)
    return torch.matmul(R, (f_act * u + f_pass).unsqueeze(-1)).squeeze(-1)


def test_metabolic_reg_shifts_recruitment_to_slow_twitch_and_lowers_power():
    """Metabolic-weighted QP shifts activation from fast-twitch/large to slow-twitch/short-fiber and reduces power."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    m, kin, geo, _, met, passive, control_names, mnames = _build_locomotion_mapper_context()
    S = _stance_state(kin, mnames)
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)

    mapper_unw = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd,
        tau_cap_frac=0.12, reg=5e-3, pgd_iters=16, metabolic_reg=False, passive_joints=passive,
    )
    mapper_met = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd,
        tau_cap_frac=0.12, reg=5e-3, pgd_iters=16, metabolic_reg=True, passive_joints=passive,
    )

    # Check normalized Umberger weight properties (mean=1, bounded, physiological ordering).
    w = mapper_met.reg_weights
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-4)
    assert float(w.min()) >= 0.15 and float(w.max()) <= 6.5
    i_sol, i_gas = mnames.index("soleus_r"), mnames.index("gasmed_r")
    i_vl, i_vm = mnames.index("vaslat_r"), mnames.index("vasmed_r")
    assert float(w[i_gas]) > float(w[i_sol])
    assert float(w[i_vl]) > float(w[i_vm])

    # Command ankle plantarflexion torque via delta_q on ankle_angle_r (neutral kp, kd).
    ai = control_names.index("ankle_angle_r")
    ki = control_names.index("knee_angle_r")
    nq = mapper_unw.nq
    theta_ankle = torch.zeros((1, 3 * nq), dtype=torch.float32)
    theta_ankle[0, ai] = -1.2  # negative ankle_angle_r target -> plantarflexion torque
    f0 = torch.tensor([0], dtype=torch.long)

    u_unw = mapper_unw(S, f0, theta_ankle)
    u_met = mapper_met(S, f0, theta_ankle)
    tau_unw = _achieved_torque(mapper_unw, S, u_unw)[0, ai].item()
    tau_met = _achieved_torque(mapper_met, S, u_met)[0, ai].item()

    L, Ld = geo.length_velocity(S[4], S[5])
    f_act, _ = geo.hill_gains(L, Ld)
    p_unw = met.net_power_w_kg(L, Ld, f_act, u_unw, u_unw).item()
    p_met = met.net_power_w_kg(L, Ld, f_act, u_met, u_met).item()

    assert abs(tau_met - tau_unw) < 3.0, f"Ankle torque drifted: {tau_unw:.2f} vs {tau_met:.2f} Nm"
    assert float(u_met[0, i_sol]) > float(u_unw[0, i_sol]), "Expected higher slow-twitch soleus recruitment"
    assert float(u_met[0, i_gas]) < float(u_unw[0, i_gas]), "Expected lower fast-twitch gastroc recruitment"
    assert p_met < p_unw * 0.95, f"Expected >=5% Umberger power drop at matched ankle torque: {p_unw:.3f} -> {p_met:.3f}"

    # Knee extension recruitment shifts away from huge fast-twitch vaslat toward slower-twitch vasmed.
    theta_knee = torch.zeros((1, 3 * nq), dtype=torch.float32)
    theta_knee[0, ki] = -1.2
    uk_unw = mapper_unw(S, f0, theta_knee)
    uk_met = mapper_met(S, f0, theta_knee)
    ratio_unw = float(uk_unw[0, i_vm] / uk_unw[0, i_vl].clamp(min=1e-6))
    ratio_met = float(uk_met[0, i_vm] / uk_met[0, i_vl].clamp(min=1e-6))
    assert ratio_met > ratio_unw * 1.4, f"Expected vasmed/vaslat shift: {ratio_unw:.3f} -> {ratio_met:.3f}"


def test_higher_pgd_iters_eliminates_warm_start_lag_cocontraction():
    """Increasing pgd_iters (e.g. 16 vs 2/8) eliminates stale warm-start antagonist activation lag."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    m, kin, geo, muscle, _, passive, control_names, mnames = _build_locomotion_mapper_context()
    # Stale high antagonist activation (tibant_r=0.35, bflh_r=0.35) when plantarflexion + knee ext are requested.
    act0 = torch.zeros((1, len(mnames)), dtype=torch.float32)
    i_ta = mnames.index("tibant_r")
    i_bf = mnames.index("bflh_r")
    act0[0, i_ta] = 0.35
    act0[0, i_bf] = 0.35
    S = _stance_state(kin, mnames, act=act0)
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)

    ai = control_names.index("ankle_angle_r")
    ki = control_names.index("knee_angle_r")
    f0 = torch.tensor([0], dtype=torch.long)

    def run(iters: int) -> torch.Tensor:
        mp = ImpedanceMuscleMapper(
            m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
            tau_cap_frac=0.12, reg=5e-3, pgd_iters=iters, metabolic_reg=True, passive_joints=passive,
        )
        theta = torch.zeros((1, 3 * mp.nq), dtype=torch.float32)
        theta[0, ai] = -1.0
        theta[0, ki] = -1.0
        return mp(S, f0, theta)

    u2 = run(2)
    u8 = run(8)
    u16 = run(16)
    u64 = run(64)

    # 16 iterations cuts max excitation error >2.5x and mean error >4x vs 8 iterations (O(1/k^2) FISTA).
    err_2 = float((u2 - u64).abs().max())
    err_8 = float((u8 - u64).abs().max())
    err_16 = float((u16 - u64).abs().max())
    mean_8 = float((u8 - u64).abs().mean())
    mean_16 = float((u16 - u64).abs().mean())
    assert err_16 < 0.5 * err_8 < 0.5 * err_2
    assert mean_16 < 0.3 * mean_8 and mean_16 < 2e-3
    assert float(u16[0, i_ta]) < 1e-3 and float(u16[0, i_bf]) < 1e-3

    # Also test zero-torque swing with stale antagonist activation: higher pgd_iters decays stale lag strictly better.
    def run_zero_tau(iters: int) -> torch.Tensor:
        mp = ImpedanceMuscleMapper(
            m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
            tau_cap_frac=0.12, reg=5e-3, pgd_iters=iters, metabolic_reg=True, passive_joints=passive,
        )
        return mp(S, f0, torch.zeros((1, 3 * mp.nq), dtype=torch.float32))

    uz_8 = run_zero_tau(8)
    uz_16 = run_zero_tau(16)
    uz_64 = run_zero_tau(64)
    assert float((uz_16 - uz_64).abs().mean()) < float((uz_8 - uz_64).abs().mean())
    assert float(uz_16[0, i_ta]) <= float(uz_8[0, i_ta]) and float(uz_16[0, i_bf]) <= float(uz_8[0, i_bf])


def test_cocontract_nullspace_zero_at_neutral_smooth_with_kp_preserves_torque_and_bptt_grad():
    """Co-contraction channel is 0 for raw_kp <= 0, rises smoothly for raw_kp > 0 preserving tau_des & BPTT grads."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    m, kin, geo, muscle, met, passive, control_names, mnames = _build_locomotion_mapper_context()
    S = _stance_state(kin, mnames)
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)
    ai = control_names.index("ankle_angle_r")
    i_sol, i_gas, i_ta = mnames.index("soleus_r"), mnames.index("gasmed_r"), mnames.index("tibant_r")
    f0 = torch.tensor([0], dtype=torch.long)

    mp_off = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd,
        tau_cap_frac=0.12, reg=5e-3, pgd_iters=16, metabolic_reg=True, cocontract_scale=0.0, passive_joints=passive,
    )
    mp_co = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd,
        tau_cap_frac=0.12, reg=5e-3, pgd_iters=16, metabolic_reg=True, cocontract_scale=0.15, passive_joints=passive,
    )
    nq = mp_co.nq

    # 1. Strictly zero overhead at neutral / low stiffness (raw_kp <= 0).
    for rk in (-1.0, 0.0):
        theta = torch.zeros((1, 3 * nq), dtype=torch.float32)
        theta[0, ai] = -0.8
        theta[0, nq + ai] = rk
        torch.testing.assert_close(mp_co(S, f0, theta), mp_off(S, f0, theta), atol=0.0, rtol=0.0)

    # 2. Pure stabilization (raw_dq=0 -> tau_des=0): agonist & antagonist rise monotonically while net torque stays balanced.
    L, Ld = geo.length_velocity(S[4], S[5])
    f_act, _ = geo.hill_gains(L, Ld)
    prev_sol = prev_ta = prev_pw = -1.0
    tau_base = None
    for rk in (0.0, 0.5, 1.0, 2.0):
        theta = torch.zeros((1, 3 * nq), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            theta[0, nq + ai] = rk
        u = mp_co(S, f0, theta)
        tau_a = _achieved_torque(mp_co, S, u)[0, ai].item()
        if tau_base is None:
            tau_base = tau_a
        pw = met.net_power_w_kg(L, Ld, f_act, u, u).squeeze()
        pw.backward()
        assert abs(tau_a) < 2.5, f"Net ankle torque drifted far from zero: {tau_a:.2f} Nm at raw_kp={rk}"
        assert abs(tau_a - tau_base) < 1.5, f"Co-contraction perturbed net torque: {tau_base:.2f} -> {tau_a:.2f} Nm at raw_kp={rk}"
        sol_v, ta_v, pw_v = float(u[0, i_sol]), float(u[0, i_ta]), float(pw)
        assert sol_v > prev_sol and ta_v > prev_ta and pw_v > prev_pw
        if rk > 0.0:
            assert torch.isfinite(theta.grad).all()
            assert float(theta.grad[0, nq + ai]) > 0.0
        prev_sol, prev_ta, prev_pw = sol_v, ta_v, pw_v

    # 3. Activation-aware mode (use_act=True) stays strictly inside [0, 1] with finite BPTT gradients.
    S_act = _stance_state(kin, mnames, act=torch.full((1, len(mnames)), 0.05))
    mp_act = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        tau_cap_frac=0.12, reg=5e-3, pgd_iters=16, metabolic_reg=True, cocontract_scale=0.15, passive_joints=passive,
    )
    theta_a = torch.zeros((1, 3 * nq), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        theta_a[0, ai] = -0.6
        theta_a[0, nq + ai] = 1.0
    u_a = mp_act(S_act, f0, theta_a)
    assert bool(((u_a >= 0.0) & (u_a <= 1.0)).all())
    assert float(u_a[0, i_ta]) > 0.05 and float(u_a[0, i_sol]) > 0.05
    u_a.sum().backward()
    assert torch.isfinite(theta_a.grad).all() and float(theta_a.grad[0, nq + ai].abs()) > 0.0


def test_legacy_defaults_backward_compatible_and_runner_checkpoint_round_trip(tmp_path):
    """Legacy defaults reproduce exact unweighted QP and SuperMimicRunner save/load round-trips all new fields."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from test_mtp_physics import _write_periodic_treadmill_clip

    # 1. Exact bit-for-bit parity of legacy defaults against explicit unweighted FISTA reference.
    m, kin, geo, muscle, _, passive, _, mnames = _build_locomotion_mapper_context()
    S = _stance_state(kin, mnames, act=torch.full((1, len(mnames)), 0.1))
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)
    mp_default = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle, passive_joints=passive)
    mp_explicit = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        reg=1e-2, pgd_iters=8, metabolic_reg=False, cocontract_scale=0.0, passive_joints=passive,
    )
    gen = torch.Generator().manual_seed(7)
    theta = torch.randn((1, 3 * mp_default.nq), generator=gen)
    f0 = torch.tensor([0], dtype=torch.long)
    torch.testing.assert_close(mp_default(S, f0, theta), mp_explicit(S, f0, theta), atol=0.0, rtol=0.0)
    assert torch.equal(mp_default.reg_weights, torch.ones(mp_default.nm))

    # 2. SuperMimicRunnerCfg + save/load round-trip on CPU (both v32 new fields and legacy v30 ckpt without them).
    m_bare = get_spec(locomotion=True).compile()
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m_bare).indep_names))
    env_cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    env_cfg.scene.num_envs = 2
    env_cfg.commands["motion"].motion_file = str(clip)
    env_cfg.commands["motion"].compile = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"))

    rl_v32 = asdict(SuperMimicRunnerCfg(
        wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,),
        compile=False, amp="none",
        impedance_action=True, impedance_tau_act=0.02, impedance_zeta=0.9,
        impedance_tau_cap_frac=0.12, impedance_act_aware=True,
        impedance_metabolic_reg=True, impedance_pgd_iters=16,
        impedance_reg=5e-3, impedance_cocontract_scale=0.15,
    ))
    r_v32 = SuperMimicRunner(env, rl_v32, device="cpu")
    assert r_v32.impedance.metabolic_reg is True
    assert r_v32.impedance.pgd_iters == 16
    assert r_v32.impedance.cocontract_scale == pytest.approx(0.15)
    assert r_v32.imp_state_dim == 3 * r_v32.impedance.nq
    ck_v32 = tmp_path / "v32.pt"
    r_v32.save(str(ck_v32))

    # Load v32 checkpoint into a default runner (actor-only eval path) -> must rebuild impedance with v32 settings!
    rl_default = asdict(SuperMimicRunnerCfg(
        wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,),
        compile=False, amp="none",
    ))
    r_eval = SuperMimicRunner(env, rl_default, device="cpu")
    assert r_eval.impedance is None
    r_eval.load(str(ck_v32), load_cfg={"actor": True})
    assert r_eval.impedance is not None
    assert r_eval.impedance.metabolic_reg is True
    assert r_eval.impedance.pgd_iters == 16
    assert r_eval.impedance.cocontract_scale == pytest.approx(0.15)
    assert r_eval.cfg.impedance_reg == pytest.approx(5e-3)
    assert r_eval.cfg.impedance_tau_act == pytest.approx(0.02)
    assert r_eval.imp_state_dim == 3 * r_eval.impedance.nq

    # Legacy checkpoint missing the 4 new keys restores exact legacy defaults (False, 8, 1e-2, 0.0).
    ck_raw = torch.load(str(ck_v32), map_location="cpu", weights_only=False)
    for k in ("impedance_metabolic_reg", "impedance_pgd_iters", "impedance_reg", "impedance_cocontract_scale"):
        ck_raw["cfg"].pop(k, None)
    ck_legacy = tmp_path / "legacy_v30.pt"
    torch.save(ck_raw, str(ck_legacy))
    r_eval.load(str(ck_legacy), load_cfg={"actor": True})
    assert r_eval.impedance.metabolic_reg is False
    assert r_eval.impedance.pgd_iters == 8
    assert r_eval.cfg.impedance_reg == pytest.approx(1e-2)
    assert r_eval.impedance.cocontract_scale == pytest.approx(0.0)
    assert r_eval.impedance.omega_n == pytest.approx(15.0)
    assert r_eval.impedance.metabolic_reg_clip == (0.2, 6.0)


def test_v33_balanced_kp0_and_metabolic_reg_clip_round_trip(tmp_path):
    """v33 omega_n=10 + tau_cap_frac=0.25 balances hip vs distal kp0; metabolic_reg_clip=(0.5, 2.5) tempers weights & round-trips."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from test_mtp_physics import _write_periodic_treadmill_clip

    m, kin, geo, muscle, _, passive, control_names, mnames = _build_locomotion_mapper_context()
    S = _stance_state(kin, mnames)
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)

    mp_v32 = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        omega_n=15.0, zeta=0.9, tau_cap_frac=0.12, reg=5e-3, pgd_iters=16,
        metabolic_reg=True, metabolic_reg_clip=(0.2, 6.0), cocontract_scale=0.15, passive_joints=passive,
    )
    mp_v33 = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        omega_n=10.0, zeta=0.9, tau_cap_frac=0.25, reg=1e-2, pgd_iters=16,
        metabolic_reg=True, metabolic_reg_clip=(0.5, 2.5), cocontract_scale=0.0, passive_joints=passive,
    )
    idx = {n: i for i, n in enumerate(control_names)}
    # Hip flexion/adduction drop ~2.25x (~430 -> ~191 Nm/rad) while distal/rotation joints rise ~2.1x.
    for j in ("hip_flexion_r", "hip_adduction_r", "hip_flexion_l", "hip_adduction_l"):
        assert 150.0 < float(mp_v33.kp0[idx[j]]) < 210.0
        assert float(mp_v33.kp0[idx[j]]) < 0.5 * float(mp_v32.kp0[idx[j]])
    for j in ("hip_rotation_r", "knee_angle_r"):
        assert float(mp_v33.kp0[idx[j]]) > 2.0 * float(mp_v32.kp0[idx[j]])
    # Distal ankle/subtalar priors respect discrete 100 Hz ZOH stability bounds (<= 0.8 * I / dt^2 and 0.8 * I / dt).
    for j in ("ankle_angle_r", "subtalar_angle_r"):
        ci = idx[j]
        assert float(mp_v33.kp0[ci]) <= float(mp_v33.kp_zoh_max[ci]) + 1e-4
        assert float(mp_v33.kd0[ci]) <= float(mp_v33.kd_zoh_max[ci]) + 1e-4

    # Tempered metabolic_reg_clip=(0.5, 2.5) keeps mean=1.0 and bounds max/min <= 5.0 (vs ~30x on v32).
    w32, w33 = mp_v32.reg_weights, mp_v33.reg_weights
    assert float(w33.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(w33.max() / w33.min()) <= 5.01 < float(w32.max() / w32.min())
    assert float(w33[mnames.index("vaslat_r")]) > float(w33[mnames.index("soleus_r")])

    # Validation checks on invalid omega_n / metabolic_reg_clip.
    with pytest.raises(ValueError):
        ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", omega_n=0.0, passive_joints=passive)
    with pytest.raises(ValueError):
        ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", metabolic_reg_clip=(2.0, 1.0), passive_joints=passive)

    # Checkpoint save/load round-trip for v33 fields and legacy v32 fallback.
    m_bare = get_spec(locomotion=True).compile()
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m_bare).indep_names))
    env_cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    env_cfg.scene.num_envs = 2
    env_cfg.commands["motion"].motion_file = str(clip)
    env_cfg.commands["motion"].compile = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"))

    rl_v33 = asdict(SuperMimicRunnerCfg(
        wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,),
        compile=False, amp="none",
        impedance_action=True, impedance_tau_act=0.02, impedance_omega_n=10.0, impedance_zeta=0.9,
        impedance_tau_cap_frac=0.25, impedance_act_aware=True,
        impedance_metabolic_reg=True, impedance_metabolic_reg_clip=(0.5, 2.5),
        impedance_pgd_iters=16, impedance_reg=1e-2, impedance_cocontract_scale=0.0,
    ))
    r_v33 = SuperMimicRunner(env, rl_v33, device="cpu")
    ck_v33 = tmp_path / "v33.pt"
    r_v33.save(str(ck_v33))

    r_eval = SuperMimicRunner(
        env, asdict(SuperMimicRunnerCfg(wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,), compile=False, amp="none")),
        device="cpu",
    )
    r_eval.load(str(ck_v33), load_cfg={"actor": True})
    assert r_eval.impedance.omega_n == pytest.approx(10.0)
    assert r_eval.impedance.metabolic_reg_clip == (0.5, 2.5)
    assert r_eval.cfg.impedance_tau_cap_frac == pytest.approx(0.25)
    assert r_eval.impedance.cocontract_scale == pytest.approx(0.0)

    # Removing the 2 new keys simulates a v32 checkpoint -> restores exact defaults (15.0, (0.2, 6.0)).
    ck_raw = torch.load(str(ck_v33), map_location="cpu", weights_only=False)
    ck_raw["cfg"].pop("impedance_omega_n", None)
    ck_raw["cfg"].pop("impedance_metabolic_reg_clip", None)
    ck_old = tmp_path / "v32_compat.pt"
    torch.save(ck_raw, str(ck_old))
    r_eval.load(str(ck_old), load_cfg={"actor": True})
    assert r_eval.impedance.omega_n == pytest.approx(15.0)
    assert r_eval.impedance.metabolic_reg_clip == (0.2, 6.0)


def test_v39_compliant_mapper_matches_compliant_tendon_physics_and_preserves_kp0():
    """Compliant ImpedanceMuscleMapper matches CompliantTendonPhysics (r > 0.90 on calves), captures passive torque, and preserves distal kp0."""
    from types import SimpleNamespace

    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        TENDON_STRAIN_AT_FMAX,
        TENDON_TOE_BETA,
        VMAX_OPENSIM_LOPT_S,
        extract_muscle_params,
    )

    m, kin, geo, muscle, _, passive, control_names, mnames = _build_locomotion_mapper_context()
    S0 = _stance_state(kin, mnames)
    ref_q = S0[4].clone()
    ref_qd = torch.zeros_like(ref_q)

    mp_comp = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        omega_n=10.0, zeta=0.9, tau_cap_frac=0.25, reg=1e-2, pgd_iters=16,
        metabolic_reg=True, metabolic_reg_clip=(0.5, 2.5), passive_joints=passive, compliant_tendons=True,
    )
    mp_rigid = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle,
        omega_n=10.0, zeta=0.9, tau_cap_frac=0.25, reg=1e-2, pgd_iters=16,
        metabolic_reg=True, metabolic_reg_clip=(0.5, 2.5), passive_joints=passive, compliant_tendons=False,
    )

    # 1. Discrete 100 Hz ZOH stability bounds on all joints (distal ankle/subtalar capped; hip/knee untouched).
    idx = {n: i for i, n in enumerate(control_names)}
    dt = mp_comp.step_dt
    assert bool((mp_comp.kp0 * (dt ** 2) / mp_comp.I_diag <= 0.8 + 1e-4).all())
    assert bool((mp_comp.kd0 * dt / mp_comp.I_diag <= 0.8 + 1e-4).all())
    assert bool((mp_comp.kd_runtime_max * dt / mp_comp.I_diag < 1.0).all())
    assert 45.0 < float(mp_comp.kp0[idx["ankle_angle_r"]]) <= 65.0
    assert 30.0 < float(mp_comp.kp0[idx["subtalar_angle_r"]]) <= 50.0
    assert 0.45 < float(mp_comp.kd0[idx["ankle_angle_r"]]) <= 0.65
    assert 0.30 < float(mp_comp.kd0[idx["subtalar_angle_r"]]) <= 0.50
    # Hip and knee remain strictly below ZOH cap (not clipped).
    for j in ("hip_flexion_r", "hip_adduction_r", "knee_angle_r"):
        assert float(mp_comp.kp0[idx[j]]) < 0.5 * float(mp_comp.kp_zoh_max[idx[j]])
        assert float(mp_comp.kd0[idx[j]]) < float(mp_comp.kd_zoh_max[idx[j]])

    # 2. Passive ankle dorsiflexion torque is physiological (<-8 Nm at +20 deg) vs near-zero in rigid mode.
    q_df = torch.zeros((1, kin.num_q), dtype=torch.float32)
    q_df[0, kin.info.indep_names.index("knee_angle_r")] = math.radians(15.0)
    q_df[0, kin.info.indep_names.index("ankle_angle_r")] = math.radians(20.0)
    L_df, Ld_df, J_df = geo.length_moment_arms(q_df, torch.zeros_like(q_df))
    R_df = -J_df[..., mp_comp.control].transpose(-1, -2)
    _, fp_c = mp_comp.hill_gains(L_df, Ld_df)
    _, fp_r = mp_rigid.hill_gains(L_df, Ld_df)
    tau_pass_c = float(torch.matmul(R_df, fp_c.unsqueeze(-1))[0, idx["ankle_angle_r"], 0])
    tau_pass_r = float(torch.matmul(R_df, fp_r.unsqueeze(-1))[0, idx["ankle_angle_r"], 0])
    assert tau_pass_c < -8.0, f"Expected physiological passive plantarflexion torque at +20 deg DF, got {tau_pass_c:.2f} Nm"
    assert abs(tau_pass_r) < 2.0

    # 3. Synthetic running gait cycle: compare ImpedanceMuscleMapper compliant force vs exact CompliantTendonPhysics ODE.
    T = 160
    dt = 0.01
    t_arr = np.arange(T, dtype=np.float64) * dt
    ph = 2.0 * math.pi * t_arr / 0.75  # ~1.33 Hz stride
    q_np = np.zeros((T, kin.num_q), dtype=np.float32)
    ind = kin.info.indep_names
    q_np[:, ind.index("hip_flexion_r")] = (0.20 + 0.55 * np.sin(ph)).astype(np.float32)
    q_np[:, ind.index("knee_angle_r")] = (0.75 - 0.55 * np.cos(ph)).astype(np.float32)
    q_np[:, ind.index("ankle_angle_r")] = (0.05 + 0.25 * np.sin(ph - 0.4)).astype(np.float32)
    qd_np = np.gradient(q_np, dt, axis=0).astype(np.float32)
    q_t, qd_t = torch.from_numpy(q_np), torch.from_numpy(qd_np)
    L_t, Ld_t = geo.length_velocity(q_t, qd_t)

    # Smooth physiological stance activation wave for calves/quads/hamstrings/glutes.
    act_np = np.full((T, m.nu), 0.05, dtype=np.float64)
    stance_wave = np.clip(np.sin(ph), 0.0, 1.0)
    for nm in ("soleus_r", "gasmed_r", "gaslat_r", "vaslat_r", "glmed1_r", "bflh_r"):
        act_np[:, mnames.index(nm)] = 0.05 + 0.70 * stance_wave
    act_t = torch.as_tensor(act_np, dtype=torch.float32)

    # Integrate exact CompliantTendonPhysics dynamics (CUDA if available, else exact CPU mirror).
    if torch.cuda.is_available():
        import mujoco
        import mujoco_warp as mjwarp
        import warp as wp
        from muscle_supermimic.tasks.tracking.mdp.compliant_tendon import CompliantTendonPhysics

        from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
        m_sim = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
        m_sim.opt.timestep = 0.0005
        wm = mjwarp.put_model(m_sim)
        wd = mjwarp.make_data(m_sim, nworld=1)
        sim = SimpleNamespace(mj_model=m_sim, wp_model=wm, wp_data=wd, wp_device=wp.get_device("cuda:0"), device="cuda:0")
        ct = CompliantTendonPhysics(sim, m_sim, decimation=20, dt=0.0005)
        full_q_all = kin.info.full_joint_pos(q_np)[0]
        qpos_wp = wp.to_torch(wd.qpos)
        act_wp = wp.to_torch(wd.act)
        qpos_wp[0, :7] = torch.as_tensor(m_sim.qpos0[:7], device="cuda:0")
        qpos_wp[0, 7:] = torch.as_tensor(full_q_all[0], device="cuda:0")
        mjwarp.kinematics(wm, wd)
        mjwarp.tendon(wm, wd)
        ct.reset(torch.tensor([0], device="cuda:0"))
        sim_ft = np.zeros((T, m.nu), dtype=np.float64)
        for t in range(T):
            qpos_wp[0, 7:] = torch.as_tensor(full_q_all[t], device="cuda:0")
            act_wp[0] = torch.as_tensor(act_np[t], dtype=torch.float32, device="cuda:0")
            mjwarp.kinematics(wm, wd)
            mjwarp.tendon(wm, wd)
            ct.begin_step()
            for _ in range(20):
                ct.apply(scoped=False, sync_tendons=False, clear_qfrc=True)
            sim_ft[t] = ct.step_f_tendon[0].cpu().numpy()
    else:
        params = extract_muscle_params(m)
        lo = params.l_opt
        lts = np.maximum(params.l_t_slack, 0.02)
        sa0 = np.sin(params.pennation_angle_rad)
        ln_inv_beta = math.log1p(1.0 / TENDON_TOE_BETA)
        L_np = L_t.numpy().astype(np.float64)
        lm = np.clip(np.sqrt((np.maximum(L_np[0] - lts, 0.0) / lo) ** 2 + sa0 ** 2), 0.5, 1.3)
        sim_ft = np.zeros((T, m.nu), dtype=np.float64)
        for t in range(T):
            acc = np.zeros(m.nu)
            for _ in range(10):
                ca = np.sqrt(np.maximum(1.0 - np.minimum(sa0 / np.maximum(lm, 0.4), 0.90) ** 2, 0.01))
                eps = (L_np[t] - lm * lo * ca - lts) / lts
                ftn = np.where(eps > 0.0, np.minimum(TENDON_TOE_BETA * (np.exp(np.minimum((eps / TENDON_STRAIN_AT_FMAX) * ln_inv_beta, 3.5)) - 1.0), 2.5), 0.0)
                fl = np.where((lm <= 0.5) | (lm >= 1.9), 0.0, np.where(lm <= 0.75, 0.5 * ((lm - 0.5) / 0.25) ** 2, np.where(lm <= 1.0, 1.0 - 0.5 * ((1.0 - lm) / 0.25) ** 2, np.where(lm <= 1.3, 1.0 - 0.5 * ((lm - 1.0) / 0.30) ** 2, 0.5 * ((1.9 - lm) / 0.60) ** 2))))
                fp = np.where(lm <= 1.0, 0.0, np.where(lm <= 1.6, (np.exp(4.0 * np.minimum(lm - 1.0, 0.6) / 0.6) - 1.0) / 53.598150033144236, 1.0 + 6.791038 * (lm - 1.6)))
                rhs = (ftn / ca) - fp
                v_lo, v_hi = np.full(m.nu, -1.0), np.full(m.nu, 1.0)
                for _ in range(7):
                    vm = 0.5 * (v_lo + v_hi)
                    fv = np.where(vm <= -1.0, 0.0, np.where(vm <= 0.0, (vm + 1.0) ** 2, np.where(vm <= 0.4, 1.4 - (0.4 - vm) ** 2 / 0.4, 1.4)))
                    neg = act_np[t] * fl * fv + 0.05 * vm - rhs < 0.0
                    v_lo = np.where(neg, vm, v_lo)
                    v_hi = np.where(neg, v_hi, vm)
                vn = 0.5 * (v_lo + v_hi)
                lm = np.clip(lm + 0.001 * VMAX_OPENSIM_LOPT_S * vn, 0.4, 1.6)
                acc += params.f_max * ftn
            sim_ft[t] = acc / 10.0

    f_cap_c, f_pass_c = mp_comp.hill_gains(L_t, Ld_t, act_t)
    comp_ft = (f_cap_c * act_t + f_pass_c).detach().numpy()
    sl = slice(20, T)  # skip initial 200 ms transient
    for nm in ("soleus_r", "gasmed_r", "gaslat_r", "vaslat_r", "glmed1_r"):
        mi = mnames.index(nm)
        r_val = float(np.corrcoef(sim_ft[sl, mi], comp_ft[sl, mi])[0, 1])
        assert r_val > 0.90, f"Compliant mapper force correlation too low on {nm}: r={r_val:.3f}"

    # 4. Smooth BPTT gradients flow through compliant hill_gains w.r.t. theta and state q.
    q_grad = S0[4].clone().requires_grad_(True)
    theta_g = torch.zeros((1, 3 * mp_comp.nq), dtype=torch.float32, requires_grad=True)
    S_g = (*S0[:4], q_grad, S0[5], S0[6], S0[7])
    u_g = mp_comp(S_g, torch.tensor([0], dtype=torch.long), theta_g)
    u_g.square().sum().backward()
    assert torch.isfinite(theta_g.grad).all() and float(theta_g.grad.abs().max()) > 0.0
    assert torch.isfinite(q_grad.grad).all() and float(q_grad.grad.abs().max()) > 0.0


def test_v44_recruitment_masks_soft_targets_bi_multiplier_and_non_compounding():
    """v44 recruitment rules: 16 knee / 12 bi masks, bit-exact baseline, bounded soft targets, unchanged unrelated weights, non-compounding."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import (
        BIARTICULAR_RECRUITMENT_BASES,
        KNEE_RECRUITMENT_BASES,
        ImpedanceMuscleMapper,
    )

    m, kin, geo, muscle, _, passive, control_names, mnames = _build_locomotion_mapper_context()
    assert len(mnames) == 100
    S_act = _stance_state(kin, mnames, act=torch.full((1, len(mnames)), 0.05))
    S_noact = _stance_state(kin, mnames)
    ref_q = S_act[4].clone()
    ref_qd = torch.zeros_like(ref_q)
    f0 = torch.tensor([0], dtype=torch.long)

    v43_kw = dict(
        ref_qd=ref_qd,
        omega_n=10.0,
        zeta=0.9,
        tau_cap_frac=0.25,
        reg=1e-2,
        pgd_iters=16,
        metabolic_reg=True,
        metabolic_reg_clip=(0.5, 2.5),
        cocontract_scale=0.0,
        passive_joints=passive,
    )
    mp_base = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", muscle=muscle, **v43_kw)
    mp_explicit = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", muscle=muscle, recruitment_knee_target=0.0, recruitment_bi_multiplier=1.0, **v43_kw
    )

    # 1. Exact bilateral masks (16 knee, 12 biarticular) derived from kin.info.muscle_names.
    assert int(mp_base.knee_mask.sum().item()) == 16
    assert int(mp_base.bi_mask.sum().item()) == 12
    assert set(mp_base.knee_muscle_names) == {f"{b}_{s}" for b in KNEE_RECRUITMENT_BASES for s in ("r", "l")}
    assert set(mp_base.bi_muscle_names) == {f"{b}_{s}" for b in BIARTICULAR_RECRUITMENT_BASES for s in ("r", "l")}

    # 2. Baseline parity: (0, 1) matches default bit-for-bit.
    gen = torch.Generator().manual_seed(11)
    theta = 0.5 * torch.randn((1, 3 * mp_base.nq), generator=gen)
    u_base = mp_base(S_act, f0, theta)
    torch.testing.assert_close(u_base, mp_explicit(S_act, f0, theta), atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_base.reg_vec, mp_base.base_reg_vec, atol=0.0, rtol=0.0)

    # 3. knee10 (k=0.10, b=1.0): soft knee activation target, bounded excitations, finite grads, unchanged reg_vec.
    mp_k10 = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", muscle=muscle, recruitment_knee_target=0.10, recruitment_bi_multiplier=1.0, **v43_kw
    )
    torch.testing.assert_close(mp_k10.reg_vec, mp_base.base_reg_vec, atol=0.0, rtol=0.0)
    theta_zero = torch.zeros((1, 3 * mp_k10.nq), dtype=torch.float32, requires_grad=True)
    u_k10_act = mp_k10(S_act, f0, theta_zero)
    assert bool(((u_k10_act >= 0.0) & (u_k10_act <= 1.0)).all())
    knee_idx = mp_k10.knee_mask > 0.5
    u_base_zero = mp_base(S_act, f0, theta_zero.detach())
    assert float(u_k10_act[0, knee_idx].mean()) > float(u_base_zero[0, knee_idx].mean()) + 0.02
    u_k10_act.square().sum().backward()
    assert torch.isfinite(theta_zero.grad).all()

    # Without activation-box lag, knee10 stays strictly bounded in [0, 1] and shifts knee activations upward softly.
    mp_k10_noact = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", muscle=None, recruitment_knee_target=0.10, recruitment_bi_multiplier=1.0, **v43_kw
    )
    mp_base_noact = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", muscle=None, **v43_kw)
    u_k10_na = mp_k10_noact(S_noact, f0, torch.zeros((1, 3 * mp_k10.nq)))
    u_b_na = mp_base_noact(S_noact, f0, torch.zeros((1, 3 * mp_k10.nq)))
    assert bool(((u_k10_na >= 0.0) & (u_k10_na <= 1.0)).all())
    assert float(u_k10_na[0, knee_idx].mean()) > float(u_b_na[0, knee_idx].mean()) + 0.02

    # 4. bi_low (k=0.0, b=2.0): doubles reg_vec ONLY on the 12 two-joint muscles, leaves the other 88 bit-identical,
    #    and shifts ankle plantarflexion load from gastrocnemius to soleus at matched torque.
    mp_bi = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", muscle=None, recruitment_knee_target=0.0, recruitment_bi_multiplier=2.0, **v43_kw
    )
    bi_idx = mp_bi.bi_mask > 0.5
    torch.testing.assert_close(mp_bi.reg_vec[bi_idx], 2.0 * mp_base.base_reg_vec[bi_idx], atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_bi.reg_vec[~bi_idx], mp_base.base_reg_vec[~bi_idx], atol=0.0, rtol=0.0)

    ai = control_names.index("ankle_angle_r")
    theta_ank = torch.zeros((1, 3 * mp_bi.nq), dtype=torch.float32)
    theta_ank[0, ai] = -1.0
    u_b_ank = mp_base_noact(S_noact, f0, theta_ank)
    u_bi_ank = mp_bi(S_noact, f0, theta_ank)
    i_sol, i_gm, i_gl = mnames.index("soleus_r"), mnames.index("gasmed_r"), mnames.index("gaslat_r")
    assert float(u_bi_ank[0, i_gm] + u_bi_ank[0, i_gl]) < float(u_b_ank[0, i_gm] + u_b_ank[0, i_gl])
    assert float(u_bi_ank[0, i_sol]) > float(u_b_ank[0, i_sol])
    assert abs(_achieved_torque(mp_bi, S_noact, u_bi_ank)[0, ai].item() - _achieved_torque(mp_base_noact, S_noact, u_b_ank)[0, ai].item()) < 3.0

    # 5. Repeatable switching & non-compounding back to baseline.
    mp_base.set_recruitment_preferences(knee_target=0.10, bi_multiplier=2.0)
    reg_once = mp_base.reg_vec.clone()
    u_once = mp_base(S_act, f0, theta)
    mp_base.set_recruitment_preferences(knee_target=0.10, bi_multiplier=2.0)
    torch.testing.assert_close(mp_base.reg_vec, reg_once, atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_base(S_act, f0, theta), u_once, atol=0.0, rtol=0.0)
    mp_base.set_recruitment_preferences(knee_target=0.0, bi_multiplier=1.0)
    torch.testing.assert_close(mp_base.reg_vec, mp_base.base_reg_vec, atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_base(S_act, f0, theta), u_base, atol=0.0, rtol=0.0)

    # 6. Validation on out-of-range preferences.
    with pytest.raises(ValueError):
        mp_base.set_recruitment_preferences(knee_target=-0.01, bi_multiplier=1.0)
    with pytest.raises(ValueError):
        mp_base.set_recruitment_preferences(knee_target=1.1, bi_multiplier=1.0)
    with pytest.raises(ValueError):
        mp_base.set_recruitment_preferences(knee_target=0.0, bi_multiplier=0.0)


def test_v44_recruitment_checkpoint_reload_override_and_cli_precedence(tmp_path):
    """v44 recruitment fields round-trip in checkpoints, default to (0, 1) on legacy ckpts, override cleanly post-load, and parse via CLI."""
    from pathlib import Path
    import sys

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from test_mtp_physics import _write_periodic_treadmill_clip

    m_bare = get_spec(locomotion=True).compile()
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m_bare).indep_names))
    env_cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    env_cfg.scene.num_envs = 2
    env_cfg.commands["motion"].motion_file = str(clip)
    env_cfg.commands["motion"].compile = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"))
    try:
        rl_v44 = asdict(SuperMimicRunnerCfg(
            wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,),
            compile=False, amp="none",
            impedance_action=True, impedance_tau_act=0.02, impedance_omega_n=10.0, impedance_zeta=0.9,
            impedance_tau_cap_frac=0.25, impedance_act_aware=True,
            impedance_metabolic_reg=True, impedance_metabolic_reg_clip=(0.5, 2.5),
            impedance_pgd_iters=16, impedance_reg=1e-2, impedance_cocontract_scale=0.0,
            recruitment_knee_target=0.10, recruitment_bi_multiplier=2.0,
        ))
        r_v44 = SuperMimicRunner(env, rl_v44, device="cpu")
        assert r_v44.impedance.recruitment_knee_target == pytest.approx(0.10)
        assert r_v44.impedance.recruitment_bi_multiplier == pytest.approx(2.0)
        ck_v44 = tmp_path / "v44.pt"
        r_v44.save(str(ck_v44))

        # Reload into default runner -> restores (0.10, 2.0).
        r_eval = SuperMimicRunner(
            env,
            asdict(SuperMimicRunnerCfg(wm_hidden=(32,), enc_hidden=(32,), dec_hidden=(32,), critic_hidden=(16,), compile=False, amp="none")),
            device="cpu",
        )
        r_eval.load(str(ck_v44), load_cfg={"actor": True})
        assert r_eval.impedance.recruitment_knee_target == pytest.approx(0.10)
        assert r_eval.impedance.recruitment_bi_multiplier == pytest.approx(2.0)

        # Legacy v43 checkpoint without recruitment keys defaults cleanly to (0.0, 1.0).
        ck_raw = torch.load(str(ck_v44), map_location="cpu", weights_only=False)
        ck_raw["cfg"].pop("recruitment_knee_target", None)
        ck_raw["cfg"].pop("recruitment_bi_multiplier", None)
        ck_legacy = tmp_path / "v43_legacy.pt"
        torch.save(ck_raw, str(ck_legacy))
        r_eval.load(str(ck_legacy), load_cfg={"actor": True})
        assert r_eval.impedance.recruitment_knee_target == pytest.approx(0.0)
        assert r_eval.impedance.recruitment_bi_multiplier == pytest.approx(1.0)

        # Post-load explicit eval override applies cleanly and does not compound across repeated calls.
        info1 = r_eval.apply_recruitment_overrides(knee_target=0.10, bi_multiplier=1.0)
        assert info1["recruitment_knee_target"] == pytest.approx(0.10)
        assert info1["recruitment_bi_multiplier"] == pytest.approx(1.0)
        assert info1["knee_mask_count"] == 16 and info1["bi_mask_count"] == 12
        info2 = r_eval.apply_recruitment_overrides(knee_target=0.0, bi_multiplier=2.0)
        assert info2["recruitment_knee_target"] == pytest.approx(0.0)
        assert info2["recruitment_bi_multiplier"] == pytest.approx(2.0)
        torch.testing.assert_close(
            r_eval.impedance.reg_vec[r_eval.impedance.bi_mask > 0.5],
            2.0 * r_eval.impedance.base_reg_vec[r_eval.impedance.bi_mask > 0.5],
            atol=0.0, rtol=0.0,
        )
    finally:
        env.close()

    # CLI precedence in train_multi_shoe.py.
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_multi_shoe as tms

    args_default = tms.parse_args(["--out", "tmp_out", "--preset", "v43_corridor"])
    assert args_default.recruitment_knee_target is None
    assert args_default.recruitment_bi_multiplier is None
    args_k10 = tms.parse_args(["--out", "tmp_out", "--eval-checkpoint", "ckpt.pt", "--recruitment-knee-target", "0.10", "--recruitment-bi-multiplier", "1.0"])
    assert args_k10.recruitment_knee_target == pytest.approx(0.10)
    assert args_k10.recruitment_bi_multiplier == pytest.approx(1.0)
    args_bi = tms.parse_args(["--out", "tmp_out", "--eval-checkpoint", "ckpt.pt", "--recruitment-bi-multiplier", "2.0"])
    assert args_bi.recruitment_knee_target is None
    assert args_bi.recruitment_bi_multiplier == pytest.approx(2.0)


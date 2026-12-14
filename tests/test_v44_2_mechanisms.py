"""Focused unit tests for all 4 v44.2 single-mechanism intervention rows and baseline bit-parity."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _build_locomotion_context():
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
    q[0, kin.info.indep_names.index("ankle_angle_r")] = 0.20
    qd[0, kin.info.indep_names.index("ankle_angle_r")] = -2.5
    p = torch.tensor([[0.0, 0.0, 0.92]])
    R = torch.eye(3).unsqueeze(0)
    v = torch.zeros((1, 3))
    w = torch.zeros((1, 3))
    if act is None:
        act = torch.full((1, len(muscle_names)), 0.15, dtype=torch.float32)
    touch = torch.zeros((1, 4), dtype=torch.float32)
    return (p, R, v, w, q, qd, act, touch)


def _achieved_torque(mapper, S, u: torch.Tensor) -> torch.Tensor:
    q, qd = S[4], S[5]
    L, Ld, J_L = mapper.geo.length_moment_arms(q, qd)
    act_cur = S[6] if (len(S) > 6 and S[6] is not None) else None
    f_act, f_pass = mapper.hill_gains(L, Ld, act_cur)
    R = -J_L[..., mapper.control].transpose(-1, -2)
    return torch.matmul(R, (f_act * u + f_pass).unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Row 1: Force onset / CoP / z-cal audit & training-only rebuild into new tag
# ---------------------------------------------------------------------------


def test_row1_zcal_audit_detects_predating_628033d_and_guards_v42(tmp_path):
    """Row 1: audit flags artifacts predating 628033d or leaking held-out clips, and rebuild refuses overwriting v42."""
    import run_v44_2_interventions as rv

    sdir = tmp_path / "F11"
    cal_dir = sdir / "shoe_calibrations_v42"
    cal_dir.mkdir(parents=True)
    (sdir / "subject_scale.json").write_text(json.dumps({"mass_kg": 68.0}), encoding="utf-8")
    (sdir / "multi-train-v42.txt").write_text(str(sdir / "calibrated_v42/FR3/train/FR3_1.npz") + "\n", encoding="utf-8")
    (sdir / "multi-held-out-v42.txt").write_text(
        str(sdir / "calibrated_v42/FR3/held-out/FR3_1.npz") + "\n", encoding="utf-8"
    )

    fix_ts = 1_765_523_655  # synthetic reference epoch for commit 628033d
    for shoe in ("FR3", "Dev3"):
        p = cal_dir / f"{shoe}_summary.json"
        p.write_text(
            json.dumps(
                {
                    "attachment_mode": "canonical_zero_warp_dynamic",
                    "motion_root_z_shift_m": -0.011,
                    "motion_root_z_shift_by_trial_m": {f"{shoe}_1": -0.011},
                    "fit_clips": [f"data/subjects/F11/calibrated_v42/{shoe}/train/00p5s/{shoe}_1.npz"],
                    "prescribed_replay_metrics": {"right": {"fz_rmse_after_n": 250.0, "td_err_ms": -4.0}},
                }
            ),
            encoding="utf-8",
        )
        os.utime(p, (fix_ts - 3600, fix_ts - 3600))

    rep_old = rv.audit_zcal_artifacts(sdir, cal_tag="v42", fix_timestamp_override=fix_ts)
    assert rep_old["any_predates_fix_commit"] is True
    assert rep_old["any_heldout_leak_in_fit"] is False
    assert rep_old["rebuild_recommended"] is True
    assert rep_old["shoes"]["FR3"]["predates_fix_commit"] is True
    assert rep_old["shoes"]["FR3"]["motion_root_z_shift_mm"] == pytest.approx(-11.0)

    # Touch artifacts AFTER commit 628033d -> no longer predates.
    for shoe in ("FR3", "Dev3"):
        p = cal_dir / f"{shoe}_summary.json"
        os.utime(p, (fix_ts + 3600, fix_ts + 3600))
    rep_new = rv.audit_zcal_artifacts(sdir, cal_tag="v42", fix_timestamp_override=fix_ts)
    assert rep_new["any_predates_fix_commit"] is False
    assert rep_new["rebuild_recommended"] is False

    # Injecting a held-out clip into fit_clips triggers leak flag even when newer than 628033d.
    fr3_p = cal_dir / "FR3_summary.json"
    d = json.loads(fr3_p.read_text(encoding="utf-8"))
    d["fit_clips"].append("data/subjects/F11/calibrated_v42/FR3/held-out/27p5s/FR3_2.npz")
    fr3_p.write_text(json.dumps(d), encoding="utf-8")
    os.utime(fr3_p, (fix_ts + 7200, fix_ts + 7200))
    rep_leak = rv.audit_zcal_artifacts(sdir, cal_tag="v42", fix_timestamp_override=fix_ts)
    assert rep_leak["any_heldout_leak_in_fit"] is True
    assert rep_leak["rebuild_recommended"] is True

    # Rebuilding into the same tag ("v42") is strictly forbidden.
    with pytest.raises(ValueError, match="never overwrite"):
        rv.rebuild_zcal_for_tag(sdir, source_tag="v42", new_tag="v42", dry_run=True)

    # Dry-run plan targets a separate tag with training-only alignment (allow_heldout_fallback=False).
    plan = rv.rebuild_zcal_for_tag(sdir, source_tag="v42", new_tag="v44_2_zcal", dry_run=True)
    assert plan["allow_heldout_fallback"] is False
    assert plan["dynamic_column_bed"] is True
    assert plan["new_tag"] == "v44_2_zcal"
    assert plan["dst_cal_dir"].endswith("shoe_calibrations_v44_2_zcal")
    assert not (sdir / "shoe_calibrations_v44_2_zcal").exists()


# ---------------------------------------------------------------------------
# Row 2: Forefoot lever / MTP / k_shoe verification & per-shoe override
# ---------------------------------------------------------------------------


def test_row2_mtp_k_shoe_override_units_sign_and_zero_double_counting():
    """Row 2: per-shoe k_shoe override never mutates input or double-counts human_mtp_stiffness, with exact sign/units."""
    import run_v44_2_interventions as rv
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        ShoeContactCfg,
        apply_shoe_mount,
        override_shoe_bending_stiffness,
        verify_mtp_spring_config,
    )

    base_mount = {
        "shoes": [
            {
                "name": "FR3",
                "right_artifact": "fr3_r.json",
                "left_artifact": "fr3_l.json",
                "right_toe_rest_deg": -21.0,
                "left_toe_rest_deg": -21.0,
                "human_mtp_stiffness_nm_rad": 15.0,
                "right_shoe_bending_stiffness_nm_rad": 0.0,
                "left_shoe_bending_stiffness_nm_rad": 0.0,
                "right_mtp_stiffness_nm_rad": 15.0,
                "left_mtp_stiffness_nm_rad": 15.0,
                "measured_bending_stiffness_nm_rad": 0.0,
            },
            {
                "name": "Dev3",
                "right_artifact": "dev3_r.json",
                "left_artifact": "dev3_l.json",
                "right_toe_rest_deg": -19.25,
                "left_toe_rest_deg": -19.25,
                "human_mtp_stiffness_nm_rad": 15.0,
                "right_shoe_bending_stiffness_nm_rad": 0.0,
                "left_shoe_bending_stiffness_nm_rad": 0.0,
                "right_mtp_stiffness_nm_rad": 15.0,
                "left_mtp_stiffness_nm_rad": 15.0,
                "measured_bending_stiffness_nm_rad": 0.0,
            },
        ]
    }

    # Baseline verification (k_shoe=0, k_human=15).
    base_audit = verify_mtp_spring_config(base_mount)
    assert base_audit["all_checks_passed"] is True
    fr3_r = base_audit["profiles"][0]["sides"]["right"]
    assert fr3_r["human_mtp_stiffness_nm_rad"] == pytest.approx(15.0)
    assert fr3_r["shoe_bending_stiffness_nm_rad"] == pytest.approx(0.0)
    assert fr3_r["effective_total_stiffness_nm_rad"] == pytest.approx(15.0)
    assert fr3_r["no_double_counting_residual_nm"] == pytest.approx(0.0, abs=1e-12)
    assert fr3_r["slope_dtau_dq_nm_rad"] == pytest.approx(-15.0, abs=1e-5)

    # Per-shoe override via CLI parser + helper leaves base_mount untouched and avoids double counting.
    parsed = rv.parse_k_shoe_overrides(["FR3=6.7", "Dev3=10.3"])
    assert parsed == {"FR3": 6.7, "Dev3": 10.3}
    ov_mount = override_shoe_bending_stiffness(base_mount, parsed)
    assert base_mount["shoes"][0]["right_shoe_bending_stiffness_nm_rad"] == 0.0  # immutable caller dict
    assert ov_mount["shoes"][0]["right_shoe_bending_stiffness_nm_rad"] == pytest.approx(6.7)
    assert ov_mount["shoes"][1]["right_shoe_bending_stiffness_nm_rad"] == pytest.approx(10.3)

    ov_audit = verify_mtp_spring_config(ov_mount)
    assert ov_audit["all_checks_passed"] is True
    for prof, exp_k_shoe in zip(ov_audit["profiles"], (6.7, 10.3), strict=True):
        s = prof["sides"]["right"]
        assert s["human_mtp_stiffness_nm_rad"] == pytest.approx(15.0)
        assert s["shoe_bending_stiffness_nm_rad"] == pytest.approx(exp_k_shoe)
        assert s["mujoco_jnt_stiffness_nm_rad"] == pytest.approx(exp_k_shoe)
        assert s["applied_human_spring_nm_rad"] == pytest.approx(15.0)
        assert s["effective_total_stiffness_nm_rad"] == pytest.approx(15.0 + exp_k_shoe)
        assert s["no_double_counting_residual_nm"] == pytest.approx(0.0, abs=1e-12)
        assert s["slope_dtau_dq_nm_rad"] == pytest.approx(-(15.0 + exp_k_shoe), abs=1e-5)
        # Dorsiflexion (-35 deg) produces positive plantarflexion restoring torque from both springs.
        c35 = s["torque_curve_nm"]["-35.0deg"]
        assert c35["tau_human_nm"] > 0.0 and c35["tau_shoe_nm"] > 0.0
        assert c35["tau_total_nm"] == pytest.approx(c35["tau_human_nm"] + c35["tau_shoe_nm"], abs=1e-5)

    # Explicit None on right_shoe_bending_stiffness_nm_rad falls back cleanly to measured_bending_stiffness_nm_rad.
    cfg = ShoeContactCfg()
    apply_shoe_mount(
        cfg,
        {
            "shoes": [
                {
                    "name": "FR3",
                    "right_artifact": "a.json",
                    "left_artifact": "b.json",
                    "right_shoe_bending_stiffness_nm_rad": None,
                    "left_shoe_bending_stiffness_nm_rad": None,
                    "measured_bending_stiffness_nm_rad": 7.5,
                }
            ]
        },
    )
    assert cfg.profiles()[0].right_shoe_bending_stiffness_nm_rad == pytest.approx(7.5)
    assert cfg.profiles()[0].left_shoe_bending_stiffness_nm_rad == pytest.approx(7.5)

    # Unknown shoe name or negative k_shoe raises ValueError.
    with pytest.raises(ValueError, match="Unknown shoe"):
        override_shoe_bending_stiffness(base_mount, {"NonExistent": 5.0})
    with pytest.raises(ValueError):
        override_shoe_bending_stiffness(base_mount, -1.0)


# ---------------------------------------------------------------------------
# Row 3: Ankle gain override, ZOH caps, telemetry, and phase-grid Delta P
# ---------------------------------------------------------------------------


def test_row3_ankle_gain_override_zoh_stability_telemetry_and_baseline_parity():
    """Row 3: default is bit-exact, telemetry is side-effect-free, ankle override preserves ZOH caps & gradients."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    m, kin, geo, muscle, _, passive, control_names, mnames = _build_locomotion_context()
    S = _stance_state(kin, mnames)
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)
    f0 = torch.tensor([0], dtype=torch.long)

    v43_kw = dict(
        ref_qd=ref_qd,
        muscle=muscle,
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
    mp_base = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", **v43_kw)
    mp_telem = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", ankle_telemetry=True, **v43_kw)

    assert set(mp_base.ankle_joint_names) == {"ankle_angle_r", "ankle_angle_l"}
    gen = torch.Generator().manual_seed(42)
    theta = 0.6 * torch.randn((1, 3 * mp_base.nq), generator=gen)

    # 1. Baseline parity: telemetry ON vs OFF produces bit-exact identical excitations.
    u_base = mp_base(S, f0, theta)
    u_telem = mp_telem(S, f0, theta)
    torch.testing.assert_close(u_telem, u_base, atol=0.0, rtol=0.0)

    # 2. Damping-cap occupancy telemetry accuracy: 2-row batch with 1 capped (+1.5) and 1 uncapped (-1.5) ankle raw_kd.
    ai_r = control_names.index("ankle_angle_r")
    ai_l = control_names.index("ankle_angle_l")
    nq = mp_telem.nq
    S2 = tuple(t.repeat(2, *([1] * (t.ndim - 1))) for t in S)
    f2 = torch.zeros(2, dtype=torch.long)
    th2 = torch.zeros((2, 3 * nq), dtype=torch.float32)
    th2[0, 2 * nq + ai_r] = 1.5   # exceeds kd_runtime_max -> capped
    th2[1, 2 * nq + ai_r] = -1.5  # strictly below kd_runtime_max -> uncapped
    th2[0, 2 * nq + ai_l] = 1.5
    th2[1, 2 * nq + ai_l] = 1.5
    mp_telem.reset_ankle_telemetry()
    _ = mp_telem(S2, f2, th2)
    tsum = mp_telem.ankle_telemetry_summary()
    assert tsum["n_samples"] == 2
    assert tsum["joints"]["ankle_angle_r"]["kd_cap_occupancy"] == pytest.approx(0.5, abs=1e-6)
    assert tsum["joints"]["ankle_angle_l"]["kd_cap_occupancy"] == pytest.approx(1.0, abs=1e-6)
    assert tsum["joints"]["ankle_angle_r"]["kd_max"] <= float(mp_telem.kd_runtime_max[ai_r]) + 1e-6

    # 3. Ankle gain override preserves ZOH stability caps even for extreme multiplier=10.0, affects ankle only,
    #    is non-compounding, keeps finite BPTT gradients, and restores bit-exact baseline at 1.0.
    mp_ov = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", ankle_telemetry=True, **v43_kw)
    mp_ov.set_ankle_gain_override(10.0)
    assert bool((mp_ov.kp0 * (mp_ov.step_dt ** 2) / mp_ov.I_diag <= 0.8 + 1e-4).all())
    assert bool((mp_ov.kd0 * mp_ov.step_dt / mp_ov.I_diag <= 0.8 + 1e-4).all())
    assert bool((mp_ov.kd_runtime_max * mp_ov.step_dt / mp_ov.I_diag < 1.0).all())
    th_grad = theta.clone().requires_grad_(True)
    u_hi = mp_ov(S, f0, th_grad)
    u_hi.square().sum().backward()
    assert torch.isfinite(th_grad.grad).all()
    hi_sum = mp_ov.ankle_telemetry_summary()
    assert hi_sum["joints"]["ankle_angle_r"]["kp_max"] <= float(mp_ov.kp_runtime_max[ai_r]) + 1e-4
    assert hi_sum["joints"]["ankle_angle_r"]["kd_max"] <= float(mp_ov.kd_runtime_max[ai_r]) + 1e-5

    # Moderate multiplier (0.75) lowers ankle kp cleanly and returns to bit-exact baseline at 1.0.
    mp_ov.set_ankle_gain_override(0.75)
    mp_ov.reset_ankle_telemetry()
    _ = mp_ov(S, f0, torch.zeros((1, 3 * nq)))
    low_kp = mp_ov.ankle_telemetry_summary()["joints"]["ankle_angle_r"]["kp_mean"]
    assert low_kp == pytest.approx(0.75 * float(mp_ov.kp0[ai_r]), rel=1e-5)

    mp_ov.set_ankle_gain_override(1.0)
    torch.testing.assert_close(mp_ov(S, f0, theta), u_base, atol=0.0, rtol=0.0)

    with pytest.raises(ValueError):
        mp_ov.set_ankle_gain_override(0.0)


def test_row3_phase_grid_power_delta_decomposition_exact_identities():
    """Row 3: Delta P = mean_omega*Delta M + mean_M*Delta omega and work-duration split hold to machine precision."""
    import run_v44_2_interventions as rv

    # 1. Pure moment-driven change on common 101-point grid.
    s_101 = np.linspace(0.0, 1.0, 101)
    m_101 = 2.0 * np.sin(np.pi * s_101)
    w_101 = -4.0 * np.cos(np.pi * s_101)
    dec_m = rv.decompose_power_delta(m_101, w_101, 1.25 * m_101, w_101, n_grid=101)
    assert dec_m["max_abs_identity_residual"] < 1e-12
    assert dec_m["full"]["moment_l1_share"] == pytest.approx(1.0, abs=1e-12)
    assert dec_m["full"]["omega_l1_share"] == pytest.approx(0.0, abs=1e-12)

    # 2. Pure angular-velocity-driven change on common 101-point grid.
    dec_w = rv.decompose_power_delta(m_101, w_101, m_101, 1.30 * w_101, n_grid=101)
    assert dec_w["max_abs_identity_residual"] < 1e-12
    assert dec_w["full"]["omega_l1_share"] == pytest.approx(1.0, abs=1e-12)
    assert dec_w["full"]["moment_l1_share"] == pytest.approx(0.0, abs=1e-12)

    # 3. Mismatched-length resampling (61 vs 85 frames) + combined moment/velocity/duration decomposition.
    s_a = np.linspace(0.0, 1.0, 61)
    s_b = np.linspace(0.0, 1.0, 85)
    m_base_a = 2.0 * np.sin(np.pi * s_a)
    w_base_a = -4.0 * np.cos(np.pi * s_a)
    m_mod_b = (2.0 + 0.3 * s_b) * np.sin(np.pi * s_b)
    w_mod_b = (-4.0 + 0.8 * s_b) * np.cos(np.pi * s_b)
    dec_all = rv.decompose_power_delta(
        m_base_a, w_base_a, m_mod_b, w_mod_b, n_grid=101, duration_a_s=0.220, duration_b_s=0.235
    )
    assert dec_all["max_abs_identity_residual"] < 1e-12
    assert abs(dec_all["full"]["identity_residual"]) < 1e-12
    for third in dec_all["thirds"].values():
        assert abs(third["identity_residual"]) < 1e-12
    ws = dec_all["work_duration_decomposition"]
    assert ws is not None
    assert abs(ws["identity_residual"]) < 1e-12
    assert ws["delta_duration_s"] == pytest.approx(0.015, abs=1e-12)


# ---------------------------------------------------------------------------
# Row 4: Plantarflexor tendon eps0 & soleus-vs-gastroc sharing
# ---------------------------------------------------------------------------


def test_row4_plantarflexor_eps0_synchronized_across_mapper_metabolics_and_physics():
    """Row 4A: pf eps0 override changes ONLY the 16 plantarflexors across mapper, TorchMetabolicCost, NumPy, and Warp."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        PLANTARFLEXOR_BASES,
        TENDON_STRAIN_AT_FMAX,
        TorchMetabolicCost,
        extract_muscle_params,
        muscle_states_from_qpos,
        resolve_tendon_strain_at_fmax,
        strip_side,
    )

    m, kin, geo, muscle, met_base, passive, _, mnames = _build_locomotion_context()
    pf_mask = np.array([strip_side(n) in set(PLANTARFLEXOR_BASES) for n in mnames], dtype=bool)
    assert int(pf_mask.sum()) == 16  # 8 bilateral plantarflexors

    # 1. Helper resolution & validation.
    eps_default = resolve_tendon_strain_at_fmax(mnames)
    assert np.all(eps_default == TENDON_STRAIN_AT_FMAX)
    eps_stiff = resolve_tendon_strain_at_fmax(mnames, plantarflexor_strain_at_fmax=0.033)
    assert np.all(eps_stiff[pf_mask] == pytest.approx(0.033))
    assert np.all(eps_stiff[~pf_mask] == pytest.approx(TENDON_STRAIN_AT_FMAX))
    with pytest.raises(ValueError):
        resolve_tendon_strain_at_fmax(mnames, plantarflexor_strain_at_fmax=0.0)

    # 2. ImpedanceMuscleMapper compliant hill_gains: bit-exact default, plantarflexor-only shift, non-compounding.
    S = _stance_state(kin, mnames, act=torch.full((1, len(mnames)), 0.5))
    ref_q = S[4].clone()
    ref_qd = torch.zeros_like(ref_q)
    f0 = torch.tensor([0], dtype=torch.long)
    mp_base = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle, passive_joints=passive)
    mp_ov = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", ref_qd=ref_qd, muscle=muscle, passive_joints=passive, plantarflexor_tendon_eps0=None
    )
    L, Ld = geo.length_velocity(S[4], S[5])
    fa_b, fp_b = mp_base.hill_gains(L, Ld, S[6])
    fa_o, fp_o = mp_ov.hill_gains(L, Ld, S[6])
    torch.testing.assert_close(fa_o, fa_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fp_o, fp_b, atol=0.0, rtol=0.0)

    mp_ov.set_plantarflexor_tendon_eps0(0.033)
    fa_s, fp_s = mp_ov.hill_gains(L, Ld, S[6])
    pf_t = torch.as_tensor(pf_mask, dtype=torch.bool)
    # Non-plantarflexor muscles stay bit-identical; plantarflexors change.
    torch.testing.assert_close(fa_s[:, ~pf_t], fa_b[:, ~pf_t], atol=0.0, rtol=0.0)
    torch.testing.assert_close(fp_s[:, ~pf_t], fp_b[:, ~pf_t], atol=0.0, rtol=0.0)
    assert float((fa_s[:, pf_t] - fa_b[:, pf_t]).abs().max()) > 1.0
    # Clearing back to None restores bit-exact baseline.
    mp_ov.set_plantarflexor_tendon_eps0(None)
    fa_r, fp_r = mp_ov.hill_gains(L, Ld, S[6])
    torch.testing.assert_close(fa_r, fa_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fp_r, fp_b, atol=0.0, rtol=0.0)

    # 3. TorchMetabolicCost: bit-exact default, updates with pf eps0, restores bit-exact baseline on None.
    met_ov = TorchMetabolicCost(m, "cpu", plantarflexor_strain_at_fmax=None)
    f_cap, _ = geo.hill_gains(L, Ld)
    act = torch.full((1, len(mnames)), 0.5)
    exc = torch.full((1, len(mnames)), 0.7)
    p_base = met_base.net_power_w_kg(L, Ld, f_cap, act, exc)
    torch.testing.assert_close(met_ov.net_power_w_kg(L, Ld, f_cap, act, exc), p_base, atol=0.0, rtol=0.0)
    met_ov.set_plantarflexor_strain_at_fmax(0.033)
    p_stiff = met_ov.net_power_w_kg(L, Ld, f_cap, act, exc)
    assert abs(float(p_stiff - p_base)) > 1e-3
    met_ov.set_plantarflexor_strain_at_fmax(None)
    torch.testing.assert_close(met_ov.net_power_w_kg(L, Ld, f_cap, act, exc), p_base, atol=0.0, rtol=0.0)

    # 4. NumPy analyzer (muscle_states_from_qpos): bit-exact default, plantarflexor-only change on override.
    params = extract_muscle_params(m)
    T = 12
    qpos_seq = np.tile(m.qpos0[None, :], (T, 1))
    ai_q = int(m.jnt_qposadr[m.joint("ankle_angle_r").id])
    qpos_seq[:, ai_q] = np.linspace(0.0, 0.25, T)
    act_seq = np.full((T, m.nu), 0.5, dtype=np.float64)
    st_base = muscle_states_from_qpos(m, qpos_seq, act_seq, 100.0, params, compliant_tendons=True)
    st_none = muscle_states_from_qpos(
        m, qpos_seq, act_seq, 100.0, params, compliant_tendons=True, plantarflexor_strain_at_fmax=None
    )
    np.testing.assert_array_equal(st_base["v_fiber"], st_none["v_fiber"])
    np.testing.assert_array_equal(st_base["f_act"], st_none["f_act"])
    st_stiff = muscle_states_from_qpos(
        m, qpos_seq, act_seq, 100.0, params, compliant_tendons=True, plantarflexor_strain_at_fmax=0.033
    )
    np.testing.assert_array_equal(st_stiff["v_fiber"][:, ~pf_mask], st_base["v_fiber"][:, ~pf_mask])
    np.testing.assert_array_equal(st_stiff["f_act"][:, ~pf_mask], st_base["f_act"][:, ~pf_mask])
    assert float(np.abs(st_stiff["v_fiber"][:, pf_mask] - st_base["v_fiber"][:, pf_mask]).max()) > 1e-3

    # 5. CompliantTendonPhysics Warp kernel (CUDA): bit-exact default & in-place plantarflexor-only shift.
    if torch.cuda.is_available():
        import mujoco_warp as mjwarp
        import warp as wp
        from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
        from muscle_supermimic.tasks.tracking.mdp.compliant_tendon import CompliantTendonPhysics

        m_sim = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
        m_sim.opt.timestep = 0.0005
        wm = mjwarp.put_model(m_sim)
        wd = mjwarp.make_data(m_sim, nworld=1)
        sim = SimpleNamespace(mj_model=m_sim, wp_model=wm, wp_data=wd, wp_device=wp.get_device("cuda:0"), device="cuda:0")
        ct = CompliantTendonPhysics(sim, m_sim, decimation=10, dt=0.0005)
        qpos_wp = wp.to_torch(wd.qpos)
        act_wp = wp.to_torch(wd.act)

        def _run_one(pf_val: float | None):
            ct.set_plantarflexor_strain_at_fmax(pf_val)
            qpos_wp[0] = torch.as_tensor(qpos_seq[-1], dtype=torch.float32, device="cuda:0")
            act_wp[0].fill_(0.6)
            mjwarp.kinematics(wm, wd)
            mjwarp.tendon(wm, wd)
            ct.reset(torch.tensor([0], device="cuda:0"), sync_tendons=False)
            ct.begin_step()
            for _ in range(10):
                ct.apply(scoped=False, sync_tendons=False, clear_qfrc=True)
            return ct.step_f_tendon[0].cpu().numpy().copy(), ct.step_v_fiber[0].cpu().numpy().copy()

        ft0, vf0 = _run_one(None)
        ft1, vf1 = _run_one(0.033)
        ft2, vf2 = _run_one(None)
        np.testing.assert_array_equal(ft0, ft2)
        np.testing.assert_array_equal(vf0, vf2)
        np.testing.assert_array_equal(ft1[~pf_mask], ft0[~pf_mask])
        np.testing.assert_array_equal(vf1[~pf_mask], vf0[~pf_mask])
        assert float(np.abs(ft1[pf_mask] - ft0[pf_mask]).max()) > 1.0


def test_row4_soleus_vs_gastroc_multipliers_non_compounding_and_baseline_parity():
    """Row 4B: bilateral soleus/gastroc multipliers derive from base_reg_vec, shift load cleanly, and never compound."""
    from muscle_supermimic.tasks.tracking.mdp.impedance import (
        GASTROC_RECRUITMENT_BASES,
        SOLEUS_RECRUITMENT_BASES,
        ImpedanceMuscleMapper,
    )

    m, kin, geo, _, _, passive, control_names, mnames = _build_locomotion_context()
    S = _stance_state(kin, mnames, act=torch.zeros((1, len(mnames))))
    ref_q = S[4].clone()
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
    mp_base = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", **v43_kw)
    mp_exp = ImpedanceMuscleMapper(
        m, kin, geo, ref_q, 0.01, "cpu", recruitment_soleus_multiplier=1.0, recruitment_gastroc_multiplier=1.0, **v43_kw
    )

    assert int(mp_base.soleus_mask.sum().item()) == 2
    assert int(mp_base.gastroc_mask.sum().item()) == 4
    assert set(mp_base.soleus_muscle_names) == {f"{b}_{s}" for b in SOLEUS_RECRUITMENT_BASES for s in ("r", "l")}
    assert set(mp_base.gastroc_muscle_names) == {f"{b}_{s}" for b in GASTROC_RECRUITMENT_BASES for s in ("r", "l")}

    ai = control_names.index("ankle_angle_r")
    theta_ank = torch.zeros((1, 3 * mp_base.nq), dtype=torch.float32)
    theta_ank[0, ai] = -1.0

    # Baseline parity at (1.0, 1.0).
    u_base = mp_base(S, f0, theta_ank)
    torch.testing.assert_close(mp_exp(S, f0, theta_ank), u_base, atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_exp.reg_vec, mp_base.base_reg_vec, atol=0.0, rtol=0.0)

    i_sol, i_gm, i_gl = mnames.index("soleus_r"), mnames.index("gasmed_r"), mnames.index("gaslat_r")
    sol_idx = mp_base.soleus_mask > 0.5
    gas_idx = mp_base.gastroc_mask > 0.5

    # Penalize gastroc (1.0, 2.5) -> shifts load to soleus, leaves other 96 muscles bit-identical.
    info_g = mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=1.0, gastroc_multiplier=2.5)
    assert info_g["soleus_mask_count"] == 2 and info_g["gastroc_mask_count"] == 4
    torch.testing.assert_close(mp_exp.reg_vec[gas_idx], 2.5 * mp_base.base_reg_vec[gas_idx], atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_exp.reg_vec[~gas_idx], mp_base.base_reg_vec[~gas_idx], atol=0.0, rtol=0.0)
    u_gas_pen = mp_exp(S, f0, theta_ank)
    assert float(u_gas_pen[0, i_sol]) > float(u_base[0, i_sol])
    assert float(u_gas_pen[0, i_gm] + u_gas_pen[0, i_gl]) < float(u_base[0, i_gm] + u_base[0, i_gl])
    assert abs(_achieved_torque(mp_exp, S, u_gas_pen)[0, ai].item() - _achieved_torque(mp_base, S, u_base)[0, ai].item()) < 3.0

    # Penalize soleus (2.5, 1.0) -> shifts load to gastroc, leaves other 98 muscles bit-identical.
    mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=2.5, gastroc_multiplier=1.0)
    torch.testing.assert_close(mp_exp.reg_vec[sol_idx], 2.5 * mp_base.base_reg_vec[sol_idx], atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_exp.reg_vec[~sol_idx], mp_base.base_reg_vec[~sol_idx], atol=0.0, rtol=0.0)
    u_sol_pen = mp_exp(S, f0, theta_ank)
    assert float(u_sol_pen[0, i_sol]) < float(u_base[0, i_sol])
    assert float(u_sol_pen[0, i_gm] + u_sol_pen[0, i_gl]) > float(u_base[0, i_gm] + u_base[0, i_gl])

    # Non-compounding across repeated calls and clean reset to baseline.
    reg_once = mp_exp.reg_vec.clone()
    mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=2.5, gastroc_multiplier=1.0)
    torch.testing.assert_close(mp_exp.reg_vec, reg_once, atol=0.0, rtol=0.0)
    mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=1.0, gastroc_multiplier=1.0)
    torch.testing.assert_close(mp_exp.reg_vec, mp_base.base_reg_vec, atol=0.0, rtol=0.0)
    torch.testing.assert_close(mp_exp(S, f0, theta_ank), u_base, atol=0.0, rtol=0.0)

    with pytest.raises(ValueError):
        mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=0.0, gastroc_multiplier=1.0)
    with pytest.raises(ValueError):
        mp_exp.set_soleus_gastroc_multipliers(soleus_multiplier=1.0, gastroc_multiplier=-0.5)


# ---------------------------------------------------------------------------
# Harness layout, screening stages, single-factor discipline, and runtime wiring
# ---------------------------------------------------------------------------


def test_v44_2_runner_layout_screening_single_factor_guard_and_runtime_dispatch(tmp_path):
    """Verify variant directory layout, 8k->7k/7.5k screening, single-factor enforcement, diffs, and runtime dispatch."""
    import run_v44_2_interventions as rv
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    # 1. Canonical variant output path.
    out = rv.variant_out_dir(tmp_path / "logs", "f11", "pf_eps0", "0p033")
    assert out == tmp_path / "logs" / "subjects" / "F11" / "v44.2-pf_eps0-0p033"

    # 2. Screening stage checkpoint selection (8k screen -> 7k/7.5k confirm -> all3).
    run_dir = tmp_path / "v43-corridor-8k"
    run_dir.mkdir()
    for it in (7000, 7500, 8000):
        (run_dir / f"model_{it:06d}.pt").write_bytes(b"")
    assert [p.name for p in rv.resolve_stage_checkpoints(run_dir, "screen")] == ["model_008000.pt"]
    assert [p.name for p in rv.resolve_stage_checkpoints(run_dir, "confirm")] == ["model_007000.pt", "model_007500.pt"]
    assert [p.name for p in rv.resolve_stage_checkpoints(run_dir, "all3")] == [
        "model_007000.pt",
        "model_007500.pt",
        "model_008000.pt",
    ]

    # 3. Single-mechanism guard rejects mixing unrelated factors.
    with pytest.raises(ValueError, match="single-mechanism discipline"):
        rv.build_effective_settings(
            runner="F11",
            factor="pf_eps0",
            level="bad",
            plantarflexor_eps0=0.033,
            soleus_multiplier=1.5,
        )
    with pytest.raises(ValueError, match="single-mechanism discipline"):
        rv.build_effective_settings(
            runner="F11",
            factor="baseline",
            level="bad",
            ankle_gain_multiplier=1.2,
        )

    # 4. Settings diff and metrics diff.
    s_base = rv.build_effective_settings(runner="F11", factor="baseline", level="control")
    s_pf = rv.build_effective_settings(runner="F11", factor="pf_eps0", level="0p033", plantarflexor_eps0=0.033)
    sdiff = rv.compute_settings_diff(s_base, s_pf)
    assert list(sdiff.keys()) == ["tendon.plantarflexor_eps0"]
    assert sdiff["tendon.plantarflexor_eps0"] == {"baseline": None, "variant": 0.033}

    mdiff = rv.compute_metrics_diff(
        {
            "norm_return_mean": 0.80,
            "mpjpe_mm_mean": 40.0,
            "fz_rmse_n_mean": 210.0,
            "n_failed_total": 0,
            "checkpoints_detail": {
                "model_008000": {"norm_return": 0.80, "mpjpe_mm": 40.0, "fz_rmse_n": 210.0, "n_failed": 0, "n_speed_drift_flagged": 0}
            },
        },
        {
            "norm_return_mean": 0.81,
            "mpjpe_mm_mean": 39.2,
            "fz_rmse_n_mean": 205.0,
            "n_failed_total": 0,
            "checkpoints_detail": {
                "model_008000": {"norm_return": 0.81, "mpjpe_mm": 39.2, "fz_rmse_n": 205.0, "n_failed": 0, "n_speed_drift_flagged": 0}
            },
        },
    )
    assert mdiff["safety_checks"]["no_added_failures"] is True
    assert mdiff["safety_checks"]["no_added_speed_flags"] is True
    assert mdiff["scalar_deltas"]["fz_rmse_n_mean"]["delta"] == pytest.approx(-5.0)

    # 5. apply_v44_2_runtime_overrides cleanly wires mapper + metabolics + compliant_tendons.
    m, kin, geo, muscle, met, passive, _, mnames = _build_locomotion_context()
    ref_q = torch.zeros((1, kin.num_q), dtype=torch.float32)
    imp = ImpedanceMuscleMapper(m, kin, geo, ref_q, 0.01, "cpu", muscle=muscle, passive_joints=passive)
    ct_calls: list[float | None] = []
    fake_ct = SimpleNamespace(
        set_plantarflexor_strain_at_fmax=lambda val: (ct_calls.append(val) or {"plantarflexor_eps0": val})
    )
    fake_runner = SimpleNamespace(
        impedance=imp,
        cmd=SimpleNamespace(compliant_tendons=fake_ct, heads=SimpleNamespace(metabolics=met)),
    )
    assert rv.apply_v44_2_runtime_overrides(fake_runner, s_base) == {}
    applied_pf = rv.apply_v44_2_runtime_overrides(fake_runner, s_pf)
    assert "plantarflexor_eps0" in applied_pf
    assert ct_calls == [0.033]
    assert imp.plantarflexor_tendon_eps0 == pytest.approx(0.033)
    assert met.plantarflexor_strain_at_fmax == pytest.approx(0.033)

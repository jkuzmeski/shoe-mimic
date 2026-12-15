"""Focused unit tests for treadmill metabolic evaluation, eval_swap datum alignment, v30 presets, and audit tracking."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from muscle_supermimic.tasks.tracking.mdp.metabolics import (
    CONCENTRIC_EFFICIENCY,
    ECCENTRIC_EFFICIENCY,
    GRAVITY_MPS2,
    O2_ENERGY_EQUIV_J_PER_ML,
    MuscleMetabolicParams,
    summarize_running_economy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_metabolics  # noqa: E402
import monitor_training  # noqa: E402
import train_multi_shoe  # noqa: E402


def _dummy_params(body_mass: float = 70.0) -> MuscleMetabolicParams:
    return MuscleMetabolicParams(
        names=("soleus_r", "vaslat_r"),
        f_max=np.array([2000.0, 2500.0]),
        l_opt=np.array([0.044, 0.099]),
        l_t_slack=np.array([0.28, 0.13]),
        mass=np.array([0.4, 0.6]),
        f_slow=np.array([0.88, 0.42]),
        vmax=np.array([10.0, 10.0]),
        tau_act=np.array([0.01, 0.01]),
        tau_deact=np.array([0.04, 0.04]),
        body_mass_kg=body_mass,
        lr0=np.array([0.2, 0.2]),
        lr1=np.array([0.3, 0.3]),
        range0=np.array([0.75, 0.75]),
        range1=np.array([1.05, 1.05]),
        lmin=np.array([0.5, 0.5]),
        lmax=np.array([1.6, 1.6]),
        mj_vmax=np.array([1.5, 1.5]),
        fvmax=np.array([1.4, 1.4]),
    )


def _const_metab(T: int, gross_w_kg: float = 15.0, body_mass: float = 70.0) -> dict[str, np.ndarray]:
    basal_w = 1.2 * body_mass
    net_w = (gross_w_kg - 1.2) * body_mass
    return {
        "muscle_w": np.full((T, 2), 0.5 * net_w),
        "am_w": np.full((T, 2), 0.25 * net_w),
        "sl_w": np.full((T, 2), 0.10 * net_w),
        "work_w": np.full((T, 2), 0.15 * net_w),
        "basal_w": np.full(T, basal_w),
        "net_w": np.full(T, net_w),
        "gross_w": np.full(T, gross_w_kg * body_mass),
    }


def test_treadmill_ref_speed_cot_eliminates_sim_speed_denominator_artifact():
    params = _dummy_params(body_mass=70.0)
    T, fps = 401, 100.0
    t = np.arange(T) / fps
    v_belt = 3.5

    ref_root = np.stack([v_belt * t, np.zeros(T), np.ones(T)], axis=-1)
    # Identical metabolic power (15 W/kg), but FR3 drifts -1.1% slower and Dev3 drifts +1.1% faster.
    root_slow = np.stack([v_belt * 0.989 * t, np.zeros(T), np.ones(T)], axis=-1)
    root_fast = np.stack([v_belt * 1.011 * t, np.zeros(T), np.ones(T)], axis=-1)
    metab = _const_metab(T, gross_w_kg=15.0, body_mass=70.0)

    s_slow = summarize_running_economy(metab, root_slow, fps, params, ref_root_pos=ref_root, n_strides=5)
    s_fast = summarize_running_economy(metab, root_fast, fps, params, ref_root_pos=ref_root, n_strides=5)

    assert s_slow["has_ref_speed"] and s_fast["has_ref_speed"]
    assert s_slow["ref_speed_mps"] == pytest.approx(v_belt, rel=1e-6)
    assert s_fast["ref_speed_mps"] == pytest.approx(v_belt, rel=1e-6)
    assert s_slow["speed_drift_pct"] == pytest.approx(-1.1, abs=1e-4)
    assert s_fast["speed_drift_pct"] == pytest.approx(+1.1, abs=1e-4)
    assert s_slow["speed_drift_flagged"] is True
    assert s_fast["speed_drift_flagged"] is True

    # Raw sim-speed CoT suffers a fake ~2.2% drop purely from the speed denominator.
    raw_pct = 100.0 * (s_fast["cot_gross_j_kg_m"] - s_slow["cot_gross_j_kg_m"]) / s_slow["cot_gross_j_kg_m"]
    assert raw_pct == pytest.approx(-2.176, abs=0.02)

    # Treadmill belt / reference-speed CoT and gross power have 0.0% spurious delta.
    assert s_slow["cot_gross_ref_speed_j_kg_m"] == pytest.approx(15.0 / v_belt, rel=1e-6)
    assert s_fast["cot_gross_ref_speed_j_kg_m"] == pytest.approx(15.0 / v_belt, rel=1e-6)
    assert s_fast["running_economy_gross_ref_speed_ml_o2_kg_km"] == pytest.approx(
        (15.0 / v_belt) * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML, rel=1e-6
    )

    comp = analyze_metabolics._compare_shoe_models(s_slow, s_fast)
    assert comp["pct_gross_power_dev3_vs_fr3"] == pytest.approx(0.0, abs=1e-9)
    assert comp["pct_cot_gross_ref_speed_dev3_vs_fr3"] == pytest.approx(0.0, abs=1e-9)
    assert comp["speed_denominator_artifact_pct"] == pytest.approx(raw_pct, abs=1e-6)


def test_ke_and_pe_drift_diagnostics_and_correction_exact_under_stride_oscillation():
    params = _dummy_params(body_mass=70.0)
    fps = 100.0
    n_strides = 5
    stride_frames = 80  # 0.8s stride, 4.0s total window
    T = n_strides * stride_frames + 1
    t = np.arange(T) / fps
    duration = (T - 1) / fps

    # Constant horizontal acceleration a = +0.05 m/s^2 + intra-stride sinusoidal velocity ripple,
    # plus linear vertical climb dz/dt = +0.004 m/s + intra-stride vertical bounce.
    v0 = 3.4
    accel = 0.05
    v_mean = v0 + 0.5 * accel * duration
    omega = 2.0 * np.pi / (stride_frames / fps)
    x = v0 * t + 0.5 * accel * t * t + 0.02 * np.sin(omega * t)
    vz = 0.004
    z = 1.0 + vz * t + 0.03 * np.sin(omega * t)
    root_pos = np.stack([x, np.zeros(T), z], axis=-1)
    metab = _const_metab(T, gross_w_kg=16.0, body_mass=70.0)

    res = summarize_running_economy(metab, root_pos, fps, params, n_strides=n_strides, ref_speed_mps=3.5)
    expected_ke = accel * v_mean  # exact (v_end^2 - v_start^2) / (2 * T)
    expected_pe = GRAVITY_MPS2 * vz
    expected_mech = expected_ke + expected_pe
    assert res["ke_drift_w_kg"] == pytest.approx(expected_ke, rel=1e-3)
    assert res["pe_drift_w_kg"] == pytest.approx(expected_pe, rel=1e-2)
    assert res["mech_drift_w_kg"] == pytest.approx(expected_mech, rel=2e-3)
    assert res["mech_drift_metab_w_kg"] == pytest.approx(expected_mech / CONCENTRIC_EFFICIENCY, rel=2e-3)
    assert res["gross_power_drift_corrected_w_kg"] == pytest.approx(
        16.0 - res["mech_drift_metab_w_kg"], rel=1e-9
    )

    # Deceleration uses eccentric efficiency (1.20) so subtracting negative drift increases steady power.
    x_dec = v0 * t - 0.5 * accel * t * t
    root_dec = np.stack([x_dec, np.zeros(T), np.ones(T)], axis=-1)
    res_dec = summarize_running_economy(metab, root_dec, fps, params, n_strides=n_strides, ref_speed_mps=3.5)
    assert res_dec["ke_drift_w_kg"] < 0.0
    assert res_dec["mech_drift_metab_w_kg"] == pytest.approx(res_dec["mech_drift_w_kg"] / ECCENTRIC_EFFICIENCY, rel=1e-6)
    assert res_dec["gross_power_drift_corrected_w_kg"] > res_dec["gross_power_w_kg"]


def _synthetic_shoe_report(
    fr3_power: float,
    dev3_power: float,
    fr3_speed: float = 3.5,
    dev3_speed: float = 3.5,
    ref_speed: float = 3.5,
    rollout_name: str = "ckpt.npz",
) -> dict:
    def _model_entry(power: float, sim_v: float, ref_v: float) -> dict:
        return {
            "speed_mps": sim_v,
            "ref_speed_mps": ref_v,
            "speed_drift_mps": sim_v - ref_v,
            "speed_drift_pct": 100.0 * (sim_v - ref_v) / ref_v,
            "max_abs_speed_drift_pct": abs(100.0 * (sim_v - ref_v) / ref_v),
            "n_speed_drift_flagged": int(abs(100.0 * (sim_v - ref_v) / ref_v) >= 1.0),
            "ke_drift_w_kg": 0.01,
            "pe_drift_w_kg": 0.0,
            "mech_drift_w_kg": 0.01,
            "mech_drift_metab_w_kg": 0.04,
            "gross_power_w_kg": power,
            "net_power_w_kg": power - 1.2,
            "gross_power_drift_corrected_w_kg": power - 0.04,
            "net_power_drift_corrected_w_kg": power - 1.24,
            "cot_gross_j_kg_m": power / sim_v,
            "cot_net_j_kg_m": (power - 1.2) / sim_v,
            "cot_gross_ref_speed_j_kg_m": power / ref_v,
            "cot_net_ref_speed_j_kg_m": (power - 1.2) / ref_v,
            "cot_gross_drift_corrected_j_kg_m": (power - 0.04) / ref_v,
            "cot_net_drift_corrected_j_kg_m": (power - 1.24) / ref_v,
            "vo2_gross_ml_kg_min": power * 60.0 / O2_ENERGY_EQUIV_J_PER_ML,
            "running_economy_gross_ml_o2_kg_km": (power / sim_v) * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML,
            "running_economy_gross_ref_speed_ml_o2_kg_km": (power / ref_v) * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML,
            "components_w_kg": {"basal": 1.2, "activation_maintenance": 5.0, "shortening_lengthening": 2.0, "mechanical_work": 3.0},
            "by_group_w_kg": {"quadriceps": 3.5, "hamstrings": 1.0, "plantarflexors": 2.5},
        }

    fr3_m = _model_entry(fr3_power, fr3_speed, ref_speed)
    dev3_m = _model_entry(dev3_power, dev3_speed, ref_speed)
    by_shoe = {
        "FR3": {
            "clips": ["FR3/c1"],
            "mean_activation": 0.20,
            "rms_activation": 0.30,
            **{mk: dict(fr3_m) for mk in analyze_metabolics.MODEL_KEYS},
        },
        "Dev3": {
            "clips": ["Dev3/c1"],
            "mean_activation": 0.21,
            "rms_activation": 0.31,
            **{mk: dict(dev3_m) for mk in analyze_metabolics.MODEL_KEYS},
        },
    }
    comp = {mk: analyze_metabolics._compare_shoe_models(by_shoe["FR3"][mk], by_shoe["Dev3"][mk]) for mk in analyze_metabolics.MODEL_KEYS}
    return {
        "rollout": rollout_name,
        "compliant_tendons": True,
        "body_mass_kg": 70.0,
        "total_lower_limb_muscle_mass_kg": 15.0,
        "n_muscles": 100,
        "fps": 100.0,
        "by_shoe": by_shoe,
        "comparison_dev3_vs_fr3": comp,
    }


def test_counterfactual_2x2_and_multi_ckpt_averaging_and_audit_summary(tmp_path: Path):
    # Pure +2.0% mechanical effect (shoe) and +1.0% kinematic effect (clip), plus speed drift artifact.
    normal = _synthetic_shoe_report(fr3_power=16.0, dev3_power=16.48, fr3_speed=3.50, dev3_speed=3.50, ref_speed=3.50)
    # Swap: FR3 clips on Dev3 shoe -> 16.32 (+2.0%), Dev3 clips on FR3 shoe -> 16.16 (+1.0%),
    # but simulate F07-like speed drift (-1.1% on FR3-on-Dev3, +1.0% on Dev3-on-FR3).
    swap = _synthetic_shoe_report(fr3_power=16.32, dev3_power=16.16, fr3_speed=3.4615, dev3_speed=3.5350, ref_speed=3.50)

    cf_pow = analyze_metabolics.decompose_counterfactual_2x2(normal, swap, metric="gross_power_w_kg")
    assert cf_pow["mech_pct"] == pytest.approx(2.0, abs=1e-6)
    assert cf_pow["kin_pct"] == pytest.approx(1.0, abs=1e-6)
    assert cf_pow["mech_pct"] + cf_pow["kin_pct"] == pytest.approx(cf_pow["total_pct"], abs=1e-9)
    assert cf_pow["interaction_pct"] == pytest.approx(0.0, abs=1e-6)

    # Raw sim-speed CoT counterfactual is distorted by ~1.05% from the speed drift, whereas ref-speed CoT matches power.
    cf_cot_ref = analyze_metabolics.decompose_counterfactual_2x2(normal, swap, metric="cot_gross_ref_speed_j_kg_m")
    cf_cot_sim = analyze_metabolics.decompose_counterfactual_2x2(normal, swap, metric="cot_gross_j_kg_m")
    assert cf_cot_ref["mech_pct"] == pytest.approx(2.0, abs=1e-6)
    assert cf_cot_ref["kin_pct"] == pytest.approx(1.0, abs=1e-6)
    assert abs(cf_cot_sim["mech_pct"] - 2.0) > 1.0
    assert abs(cf_cot_sim["kin_pct"] - 1.0) > 1.0

    # Multi-checkpoint averaging computes exact mean and nonzero std across 3 checkpoints.
    r1 = _synthetic_shoe_report(16.0, 16.32, rollout_name="model_007000.npz")  # +2.0%
    r2 = _synthetic_shoe_report(16.0, 16.48, rollout_name="model_007500.npz")  # +3.0%
    r3 = _synthetic_shoe_report(16.0, 16.16, rollout_name="model_008000.npz")  # +1.0%
    avg = analyze_metabolics.average_metabolics_reports([r1, r2, r3], out_dir=tmp_path / "avg")
    assert avg["n_checkpoints"] == 3
    assert avg["comparison_dev3_vs_fr3"]["umberger2010_uchida2016"]["pct_gross_power_dev3_vs_fr3"] == pytest.approx(2.0, abs=1e-6)
    assert avg["comparison_dev3_vs_fr3_std"]["umberger2010_uchida2016"]["pct_gross_power_dev3_vs_fr3"] == pytest.approx(
        np.std([2.0, 3.0, 1.0]), abs=1e-6
    )
    assert (tmp_path / "avg" / "metabolics.json").is_file()

    # Build audit_summary.json and verify both power_delta_pct and cot_delta_pct are tracked cleanly.
    parvo = {
        "sessions": {
            "PRE": {
                "summary": {
                    "power_peronnet_w_kg": {"FR3": 14.5, "Dev3": 14.8, "pct_dev3_vs_fr3": 2.069},
                }
            }
        }
    }
    audit_path = tmp_path / "audit_summary.json"
    audit = analyze_metabolics.build_audit_summary(
        subject="F07",
        run="v30-test",
        all_report=normal,
        all_metrics={"evaluation": {"norm_return": 0.72, "mpjpe_mm": 52.0, "fz_rmse_n": 240.0, "n_failed": 0, "per_clip": {"a": 0.7, "b": 0.74}}},
        swap_report=swap,
        parvo_json=parvo,
        out_path=audit_path,
    )
    assert audit_path.is_file()
    assert audit["power_delta_pct"]["all_uu"] == pytest.approx(3.0, abs=1e-6)
    assert audit["cot_ref_speed_delta_pct"]["all_uu"] == pytest.approx(3.0, abs=1e-6)
    assert audit["cot_delta_pct"]["all_uu"] == pytest.approx(3.0, abs=1e-6)
    assert audit["counterfactual"]["power"]["mech_pct"] == pytest.approx(2.0, abs=1e-6)
    assert audit["counterfactual"]["cot_sim_speed"]["mech_pct"] != pytest.approx(2.0, abs=0.5)


def test_eval_swap_adjusts_root_z_datum_without_mutating_originals(tmp_path: Path):
    src_root = tmp_path / "calibrated"
    fr3_clip = src_root / "FR3" / "train" / "03p5s" / "FR3_1.npz"
    dev3_clip = src_root / "Dev3" / "train" / "03p5s" / "Dev3_1.npz"
    fr3_clip.parent.mkdir(parents=True)
    dev3_clip.parent.mkdir(parents=True)

    fr3_z0 = np.full((10, 3), [0.0, 0.0, 0.950], dtype=np.float32)
    dev3_z0 = np.full((10, 3), [0.0, 0.0, 0.955], dtype=np.float32)
    np.savez_compressed(fr3_clip, root_pos=fr3_z0, canonical_root_z_shift_m=np.float32(-0.010176))
    np.savez_compressed(dev3_clip, root_pos=dev3_z0, canonical_root_z_shift_m=np.float32(-0.007821))

    fr3_cal = {"motion_root_z_shift_m": -0.010176, "shoe_mount": {"right_artifact": "FR3_r.json"}}
    dev3_cal = {"motion_root_z_shift_m": -0.007821, "shoe_mount": {"right_artifact": "Dev3_r.json"}}

    mount = train_multi_shoe.swapped_mount(fr3_cal, dev3_cal)
    assert mount["shoes"][0]["clip_pattern"] == "/fr3"
    assert mount["shoes"][0]["right_artifact"] == "Dev3_r.json"
    assert mount["shoes"][1]["clip_pattern"] == "/dev3"
    assert mount["shoes"][1]["right_artifact"] == "FR3_r.json"

    out_dir = tmp_path / "eval_swap"
    swapped_list, shifts = train_multi_shoe.prepare_swapped_clips([fr3_clip, dev3_clip], out_dir, fr3_cal, dev3_cal)
    expected_delta = -0.007821 - (-0.010176)  # +2.355 mm
    assert shifts["fr3_to_dev3_z_shift_m"] == pytest.approx(expected_delta, abs=1e-9)
    assert shifts["dev3_to_fr3_z_shift_m"] == pytest.approx(-expected_delta, abs=1e-9)

    listed = [Path(line.strip()) for line in swapped_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(listed) == 2
    assert "/fr3/" in str(listed[0]).replace("\\", "/").lower()
    assert "/dev3/" in str(listed[1]).replace("\\", "/").lower()

    with np.load(listed[0]) as d_fr3:
        assert np.allclose(d_fr3["root_pos"][:, 2], 0.950 + expected_delta, atol=1e-6)
        assert float(d_fr3["canonical_root_z_shift_m"]) == pytest.approx(-0.007821, abs=1e-6)
        assert float(d_fr3["swap_root_z_delta_m"]) == pytest.approx(expected_delta, abs=1e-6)
    with np.load(listed[1]) as d_dev3:
        assert np.allclose(d_dev3["root_pos"][:, 2], 0.955 - expected_delta, atol=1e-6)
        assert float(d_dev3["canonical_root_z_shift_m"]) == pytest.approx(-0.010176, abs=1e-6)
        assert float(d_dev3["swap_root_z_delta_m"]) == pytest.approx(-expected_delta, abs=1e-6)

    # Originals must remain untouched.
    with np.load(fr3_clip) as orig_f, np.load(dev3_clip) as orig_d:
        assert np.allclose(orig_f["root_pos"][:, 2], 0.950, atol=1e-7)
        assert np.allclose(orig_d["root_pos"][:, 2], 0.955, atol=1e-7)


def test_v30_preset_balance_cli_overrides_and_last_k_checkpoints(tmp_path: Path):
    # Without --preset, legacy defaults remain unchanged.
    legacy = train_multi_shoe.parse_args(["--out", str(tmp_path)])
    assert legacy.metabolic_weight == pytest.approx(3.5)
    assert legacy.root_pos_z_weight is None
    assert legacy.balance_shoes is False

    v28 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v28"])
    v29 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v29"])
    v30 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v30"])

    # v30 strictly sits between v28 (pelvis sink) and v29 (over-stiff co-contraction).
    assert v28.root_pos_z_weight < v30.root_pos_z_weight < v29.root_pos_z_weight
    assert 20.0 <= v30.root_pos_z_weight <= 45.0
    assert v28.rquat_weight < v30.rquat_weight < v29.rquat_weight
    assert v28.rquat_wexp < v30.rquat_wexp < v29.rquat_wexp
    assert v28.rquat_foot_weight < v30.rquat_foot_weight < v29.rquat_foot_weight
    assert v30.balance_shoes is True
    assert v30.metabolic_cot is True

    # Explicit CLI flags override preset values.
    custom = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v30", "--root-pos-z-weight", "40", "--no-balance-shoes",
    ])
    assert custom.root_pos_z_weight == pytest.approx(40.0)
    assert custom.balance_shoes is False
    assert custom.rquat_foot_weight == pytest.approx(v30.rquat_foot_weight)

    # Checkpoint selector picks last K checkpoints sorted by iteration.
    for it in (6500, 7000, 7500, 8000, 8500):
        (tmp_path / f"model_{it:06d}.pt").write_bytes(b"")
    last3_all = train_multi_shoe.select_last_k_checkpoints(tmp_path, 3)
    assert [p.name for p in last3_all] == ["model_007500.pt", "model_008000.pt", "model_008500.pt"]
    last3_at_8k = train_multi_shoe.select_last_k_checkpoints(tmp_path / "model_008000.pt", 3)
    assert [p.name for p in last3_at_8k] == ["model_007000.pt", "model_007500.pt", "model_008000.pt"]


def test_monitor_training_tracks_power_and_cot_audit_metrics(tmp_path: Path):
    run_dir = tmp_path / "subjects" / "F07" / "v30-balanced-8k"
    run_dir.mkdir(parents=True)
    (run_dir / "model_008000.pt").write_bytes(b"")
    summary = {
        "subject": "F07",
        "run": "v30-balanced-8k",
        "norm_return": 0.71,
        "mpjpe_mm": 58.0,
        "fz_rmse_n": 245.0,
        "power_w_kg": {"fr3": 15.0, "dev3": 15.3, "mean": 15.15, "parvo_mean": 12.73},
        "power_delta_pct": {"all_uu": 2.0, "all_bh": 1.9, "all_uu_drift_corrected": 1.95, "parvo": 2.05},
        "cot_ref_speed_delta_pct": {"all_uu": 2.02, "all_bh": 1.92, "parvo": 2.05},
        "cot_delta_pct": {"all_uu": 1.15, "all_bh": 1.10, "parvo": 2.05},
        "speed_drift": {"fr3_pct": 0.1, "dev3_pct": 0.96, "delta_pct": 0.86, "artifact_pct": -0.87},
        "counterfactual": {
            "power": {"mech_pct": 1.8, "kin_pct": 0.2, "total_pct": 2.0},
            "cot_ref_speed": {"mech_pct": 1.82, "kin_pct": 0.2, "total_pct": 2.02},
            "cot_sim_speed": {"mech_pct": 0.95, "kin_pct": 0.2, "total_pct": 1.15},
        },
    }
    (run_dir / "audit_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    scalars = monitor_training.extract_audit_scalars(summary)
    assert scalars["audit/power_delta_pct"] == pytest.approx(2.0)
    assert scalars["audit/cot_ref_speed_delta_pct"] == pytest.approx(2.02)
    assert scalars["audit/cot_delta_pct"] == pytest.approx(1.15)
    assert scalars["audit/power_err_vs_parvo_pct"] == pytest.approx(-0.05)
    assert scalars["audit/cot_err_vs_parvo_pct"] == pytest.approx(-0.90)
    assert scalars["audit/counterfactual_power_mech_pct"] == pytest.approx(1.8)
    assert scalars["audit/counterfactual_cot_mech_pct"] == pytest.approx(0.95)

    # Legacy v28 audit_summary.json fallback computes power_delta_pct from power_w_kg cleanly.
    legacy = {
        "subject": "F01",
        "run": "v28-opensim-8k",
        "power_w_kg": {"fr3": 16.0, "dev3": 16.48, "mean": 16.24, "parvo_mean": 14.52},
        "shoe_delta_pct": {"all_uu": 2.41, "all_bh": 2.39, "parvo": 0.22},
        "counterfactual": {"mech_pct": 2.48, "kin_pct": -0.07, "total_pct": 2.41},
    }
    leg_scalars = monitor_training.extract_audit_scalars(legacy)
    assert leg_scalars["audit/power_delta_pct"] == pytest.approx(3.0, abs=1e-6)
    assert leg_scalars["audit/cot_delta_pct"] == pytest.approx(2.41, abs=1e-6)

    # Export to TensorBoard events and verify collect_audit_rows + sync_run_names.
    audits = monitor_training.AuditMetrics(tmp_path, run_filter="v30-balanced-8k")
    audits.sync()
    audits.sync()  # idempotent second pass
    view = tmp_path / "tensorboard" / "runs"
    monitor_training.sync_run_names(tmp_path, view, run_filter="v30-balanced-8k")
    linked = list((view / "F07 - v30-balanced-8k").glob("events.out.tfevents.*"))
    assert len(linked) == 1

    rows = monitor_training.collect_audit_rows(tmp_path, run_filter="v30-balanced-8k")
    assert len(rows) == 1
    assert rows[0]["power_delta_pct"] == pytest.approx(2.0)
    assert rows[0]["cot_delta_pct"] == pytest.approx(1.15)
    table = monitor_training.format_audit_table(rows)
    assert "F07" in table and "+2.00" in table and "+1.15" in table


@pytest.mark.skipif(
    not (REPO_ROOT / "logs/subjects/F07/v28-opensim-8k/eval_all/holdout-rollout.npz").is_file()
    or not (REPO_ROOT / "logs/subjects/F07/v28-opensim-8k/eval_swap/holdout-rollout.npz").is_file(),
    reason="F07 v28 rollouts not present on disk",
)
def test_f07_v28_rollout_exposes_and_removes_speed_denominator_artifact():
    eval_all = REPO_ROOT / "logs/subjects/F07/v28-opensim-8k/eval_all/holdout-rollout.npz"
    eval_swap = REPO_ROOT / "logs/subjects/F07/v28-opensim-8k/eval_swap/holdout-rollout.npz"
    scale_path = REPO_ROOT / "data/subjects/F07/subject_scale.json"
    scale = analyze_metabolics._load_subject_scale(eval_all, scale_path if scale_path.is_file() else None)

    r_all = analyze_metabolics.analyze_rollout(eval_all, subject_scale=scale, out_dir=None)
    r_swap = analyze_metabolics.analyze_rollout(eval_swap, subject_scale=scale, out_dir=None)

    cf_pow = analyze_metabolics.decompose_counterfactual_2x2(r_all, r_swap, metric="gross_power_w_kg")
    cf_cot_ref = analyze_metabolics.decompose_counterfactual_2x2(r_all, r_swap, metric="cot_gross_ref_speed_j_kg_m")
    cf_cot_sim = analyze_metabolics.decompose_counterfactual_2x2(r_all, r_swap, metric="cot_gross_j_kg_m")

    # On F07 v28, raw sim-speed CoT suffers a ~+/-1% speed-denominator artifact in MECH & KIN,
    # whereas ref-speed CoT matches gross power closely (< 0.1% gap).
    assert abs(cf_cot_ref["mech_pct"] - cf_pow["mech_pct"]) < 0.1
    assert abs(cf_cot_ref["kin_pct"] - cf_pow["kin_pct"]) < 0.1
    assert abs(cf_cot_sim["mech_pct"] - cf_pow["mech_pct"]) > 0.7
    assert abs(cf_cot_sim["kin_pct"] - cf_pow["kin_pct"]) > 0.7


def test_long_clip_cli_flags_subject_paths_and_swap_datum(tmp_path: Path):
    # Default preserves episode_length_s=None (env.yaml 300.0) and include_phase=True.
    base = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v30"])
    assert base.episode_length_s is None
    assert base.disable_clip_phase is False
    assert base.long_clips is False

    # Long-clip flags parse cleanly without clobbering v30 preset values.
    long_args = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v30",
        "--episode-length-s", "12.0", "--disable-clip-phase", "--long-clips",
    ])
    assert long_args.episode_length_s == pytest.approx(12.0)
    assert long_args.disable_clip_phase is True
    assert long_args.long_clips is True
    assert long_args.root_pos_z_weight == pytest.approx(30.0)

    # Subject path resolution prefers long-specific calibrations and falls back cleanly.
    sdir = tmp_path / "F07"
    (sdir / "shoe_calibrations").mkdir(parents=True)
    short_fr3 = sdir / "shoe_calibrations" / "FR3_summary.json"
    short_dev3 = sdir / "shoe_calibrations" / "Dev3_summary.json"
    short_fr3.write_text("{}", encoding="utf-8")
    short_dev3.write_text("{}", encoding="utf-8")

    tr_s, ho_s, c_fr3_s, c_dev3_s = train_multi_shoe.resolve_subject_paths(sdir, long_clips=False)
    assert tr_s.name == "multi-train.txt" and ho_s.name == "multi-held-out.txt"
    assert c_fr3_s == short_fr3 and c_dev3_s == short_dev3

    # Fallback when shoe_calibrations_long does not exist yet.
    tr_l, ho_l, c_fr3_l, c_dev3_l = train_multi_shoe.resolve_subject_paths(sdir, long_clips=True)
    assert tr_l.name == "multi-train-long.txt" and ho_l.name == "multi-held-out-long.txt"
    assert c_fr3_l == short_fr3 and c_dev3_l == short_dev3

    # Dedicated shoe_calibrations_long takes precedence when present.
    (sdir / "shoe_calibrations_long").mkdir(parents=True)
    long_fr3 = sdir / "shoe_calibrations_long" / "FR3_summary.json"
    long_dev3 = sdir / "shoe_calibrations_long" / "Dev3_summary.json"
    long_fr3.write_text("{}", encoding="utf-8")
    long_dev3.write_text("{}", encoding="utf-8")
    _, _, c_fr3_l2, c_dev3_l2 = train_multi_shoe.resolve_subject_paths(sdir, long_clips=True)
    assert c_fr3_l2 == long_fr3 and c_dev3_l2 == long_dev3
    assert train_multi_shoe._infer_long_clips_from_motion_file(sdir / "multi-held-out-long.txt") is True
    assert train_multi_shoe._infer_long_clips_from_motion_file(sdir / "multi-held-out.txt") is False

    # env.yaml include_phase reader respects false and defaults to true.
    env_yaml = tmp_path / "env.yaml"
    env_yaml.write_text("commands:\n  motion:\n    include_phase: false\n", encoding="utf-8")
    assert train_multi_shoe._read_env_yaml_include_phase(env_yaml) is False
    assert train_multi_shoe._read_env_yaml_include_phase(tmp_path / "missing.yaml") is True

    # 20 s long clips under calibrated_long swap cleanly with exact z-datum adjustment.
    cal_long = sdir / "calibrated_long"
    fr3_clip = cal_long / "FR3" / "held-out" / "FR3_1_seg0.npz"
    dev3_clip = cal_long / "Dev3" / "held-out" / "Dev3_1_seg0.npz"
    fr3_clip.parent.mkdir(parents=True)
    dev3_clip.parent.mkdir(parents=True)
    np.savez_compressed(fr3_clip, root_pos=np.full((2000, 3), [0.0, 0.0, 1.06], dtype=np.float32))
    np.savez_compressed(dev3_clip, root_pos=np.full((1800, 3), [0.0, 0.0, 1.06], dtype=np.float32))
    fr3_cal = {"motion_root_z_shift_m": -0.0060, "shoe_mount": {"right_artifact": "FR3_r.json"}}
    dev3_cal = {"motion_root_z_shift_m": -0.0045, "shoe_mount": {"right_artifact": "Dev3_r.json"}}

    swapped_list, shifts = train_multi_shoe.prepare_swapped_clips(
        [fr3_clip, dev3_clip], tmp_path / "eval_swap_long", fr3_cal, dev3_cal
    )
    assert shifts["fr3_to_dev3_z_shift_m"] == pytest.approx(+0.0015, abs=1e-9)
    listed = [Path(p) for p in swapped_list.read_text(encoding="utf-8").splitlines() if p.strip()]
    with np.load(listed[0]) as d_f, np.load(listed[1]) as d_d:
        assert d_f["root_pos"].shape == (2000, 3)
        assert d_d["root_pos"].shape == (1800, 3)
        assert np.allclose(d_f["root_pos"][:, 2], 1.0615, atol=1e-6)
        assert np.allclose(d_d["root_pos"][:, 2], 1.0585, atol=1e-6)

    # balance_shoe_clips matches trial IDs even with _seg0 suffixes.
    tr_txt = tmp_path / "long-train.txt"
    tr_txt.write_text(f"{fr3_clip}\n{dev3_clip}\n", encoding="utf-8")
    bal = train_multi_shoe.balance_shoe_clips(tr_txt, tmp_path / "bal_out")
    assert len([l for l in bal.read_text(encoding="utf-8").splitlines() if l.strip()]) == 2


def test_long_clip_startup_trim_and_unequal_clip_len_survival(tmp_path: Path):
    assert analyze_metabolics.compute_startup_trim_frames(250, 100.0) == 0
    assert analyze_metabolics.compute_startup_trim_frames(600, 100.0) == 100
    assert analyze_metabolics.compute_startup_trim_frames(1199, 100.0) == 100
    assert analyze_metabolics.compute_startup_trim_frames(1200, 100.0) == 300
    assert analyze_metabolics.compute_startup_trim_frames(2000, 100.0) == 300

    # End-to-end analyze_rollout with unequal-length long clips (20 s FR3 vs 16 s Dev3 at 10 Hz).
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg

    model = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=SubjectScale()).spec_fn().compile()
    fps = 10.0
    n_fr3, n_dev3 = 200, 160  # 20.0 s and 16.0 s
    T_max = n_fr3 - 1
    qpos = np.tile(model.qpos0[None, None, :], (T_max, 2, 1)).astype(np.float32)
    t_arr = np.arange(T_max, dtype=np.float32) / fps
    qpos[:, 0, 0] = 3.5 * t_arr
    qpos[:, 1, 0] = 3.5 * t_arr
    ref_fr3 = qpos[:, 0].copy()
    ref_dev3 = qpos[: n_dev3 - 1, 1].copy()
    ref_qpos = np.concatenate([ref_fr3, ref_dev3], axis=0)
    f_idx = np.zeros((T_max, 2), dtype=np.int64)
    f_idx[:, 0] = np.arange(T_max)
    f_idx[: n_dev3 - 1, 1] = T_max + np.arange(n_dev3 - 1)
    alive = np.zeros((T_max, 2), dtype=bool)
    alive[:, 0] = True
    alive[: n_dev3 - 1, 1] = True
    act = np.full((T_max, 2, model.nu), 0.15, dtype=np.float32)

    rollout = tmp_path / "long-rollout.npz"
    np.savez_compressed(
        rollout,
        names=np.array(["FR3/held-out/FR3_1", "Dev3/held-out/Dev3_1"]),
        qpos=qpos,
        act=act,
        alive=alive,
        f=f_idx,
        ref_qpos=ref_qpos,
        clip_start=np.array([0, T_max], dtype=np.int64),
        clip_len=np.array([n_fr3, n_dev3], dtype=np.int64),
        fps=np.float32(fps),
    )

    rep = analyze_metabolics.analyze_rollout(rollout, subject_scale=SubjectScale(), out_dir=None, use_stride_window=False)
    with np.load(rollout) as archive:
        energy = np.zeros((T_max, 2, 2), dtype=np.float32)
        energy[:, :, 0] = [10., 11.]
        energy[:, :, 1] = [0.1, 0.5]
        energy[:30] = 100  # outside accepted startup trim
        np.savez(tmp_path / "human.npz", **archive, human_energy=energy)
    calibrated = analyze_metabolics.analyze_rollout(
        tmp_path / "human.npz", subject_scale=SubjectScale(), out_dir=None, use_stride_window=False
    )
    h = calibrated["human_power"]
    assert h["R"]["delta_pct"] == 10.
    assert not h["complete"]
    for shoe, offset in (("Dev3", 0.5), ("FR3", 0.1)):
        true_raw = rep["by_shoe"][shoe]["umberger2010_uchida2016"]["gross_power_w_kg"]
        assert h["S"][shoe] == true_raw
        assert np.isclose(h["C_S"][shoe], true_raw + offset)
    # Both unequal-length long clips survived 100% of their clip_len and must be kept (not dropped!).
    assert set(rep["per_clip"].keys()) == {"FR3/held-out/FR3_1", "Dev3/held-out/Dev3_1"}
    # Both clips >= 12 s must use the 3.0 s startup trim (30 frames at 10 Hz).
    assert rep["per_clip"]["FR3/held-out/FR3_1"]["umberger2010_uchida2016"]["window_frames"] == [30, 199]
    assert rep["per_clip"]["Dev3/held-out/Dev3_1"]["umberger2010_uchida2016"]["window_frames"] == [30, 159]


def test_v32_preset_and_physiological_impedance_cli_overrides(tmp_path: Path):
    from types import SimpleNamespace

    # Legacy & v30 presets leave impedance_* overrides unset (None) so agent.yaml behavior stays untouched.
    v30 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v30"])
    for key in (
        "impedance_metabolic_reg",
        "impedance_pgd_iters",
        "impedance_reg",
        "impedance_cocontract_scale",
        "impedance_tau_cap_frac",
        "impedance_zeta",
        "impedance_tau_act",
    ):
        assert getattr(v30, key) is None

    dummy_cfg = SimpleNamespace(
        impedance_metabolic_reg=False,
        impedance_pgd_iters=8,
        impedance_reg=1e-2,
        impedance_cocontract_scale=0.0,
        impedance_tau_cap_frac=0.35,
        impedance_zeta=0.7,
        impedance_tau_act=0.0,
    )
    train_multi_shoe.apply_impedance_args(dummy_cfg, v30)
    assert dummy_cfg.impedance_tau_cap_frac == pytest.approx(0.35)
    assert dummy_cfg.impedance_metabolic_reg is False
    assert dummy_cfg.impedance_pgd_iters == 8

    # v32 preset enables long clips + v30 rewards + physiological impedance defaults.
    v32 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v32"])
    assert v32.long_clips is True
    assert v32.disable_clip_phase is True
    assert v32.episode_length_s == pytest.approx(12.0)
    assert v32.root_pos_z_weight == pytest.approx(30.0)
    assert v32.rquat_foot_weight == pytest.approx(1.75)
    assert v32.balance_shoes is True
    assert v32.impedance_metabolic_reg is True
    assert v32.impedance_pgd_iters == 16
    assert v32.impedance_reg == pytest.approx(5e-3)
    assert v32.impedance_cocontract_scale == pytest.approx(0.15)
    assert v32.impedance_tau_cap_frac == pytest.approx(0.12)
    assert v32.impedance_zeta == pytest.approx(0.9)
    assert v32.impedance_tau_act == pytest.approx(0.02)

    train_multi_shoe.apply_impedance_args(dummy_cfg, v32)
    assert dummy_cfg.impedance_metabolic_reg is True
    assert dummy_cfg.impedance_pgd_iters == 16
    assert dummy_cfg.impedance_reg == pytest.approx(5e-3)
    assert dummy_cfg.impedance_cocontract_scale == pytest.approx(0.15)
    assert dummy_cfg.impedance_tau_cap_frac == pytest.approx(0.12)
    assert dummy_cfg.impedance_zeta == pytest.approx(0.9)
    assert dummy_cfg.impedance_tau_act == pytest.approx(0.02)

    # Explicit CLI overrides win over v32 preset values.
    over = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v32",
        "--no-impedance-metabolic-reg",
        "--impedance-pgd-iters", "12",
        "--impedance-reg", "0.01",
        "--impedance-cocontract-scale", "0.0",
        "--impedance-tau-cap-frac", "0.20",
        "--impedance-zeta", "0.8",
        "--impedance-tau-act", "0.0",
        "--episode-length-s", "15.0",
        "--no-long-clips",
        "--no-disable-clip-phase",
    ])
    assert over.impedance_metabolic_reg is False
    assert over.impedance_pgd_iters == 12
    assert over.impedance_reg == pytest.approx(0.01)
    assert over.impedance_cocontract_scale == pytest.approx(0.0)
    assert over.impedance_tau_cap_frac == pytest.approx(0.20)
    assert over.impedance_zeta == pytest.approx(0.8)
    assert over.impedance_tau_act == pytest.approx(0.0)
    assert over.episode_length_s == pytest.approx(15.0)
    assert over.long_clips is False
    assert over.disable_clip_phase is False


def test_paired_counterfactual_2x2_eliminates_unpaired_clip_bias():
    # Suppose true MECH = +1.0%, true KIN = 0.0%, and Dev3_hot clip is +10% hotter in both conditions,
    # but Dev3_hot fails in swap_report! Unpaired averaging creates a fake MECH bias, while paired=True recovers exact +1.0%.
    def _clip(shoe: str, power: float) -> dict:
        return {"shoe": shoe, "umberger2010_uchida2016": {"gross_power_w_kg": power}}

    normal = {
        "by_shoe": {
            "FR3": {"umberger2010_uchida2016": {"gross_power_w_kg": 15.0}},
            "Dev3": {"umberger2010_uchida2016": {"gross_power_w_kg": 0.5 * (15.15 + 16.665)}},
        },
        "per_clip": {
            "FR3/c1": _clip("FR3", 15.0),
            "Dev3/c1": _clip("Dev3", 15.15),
            "Dev3/c2_hot": _clip("Dev3", 16.665),
        },
    }
    swap = {
        "by_shoe": {
            "FR3": {"umberger2010_uchida2016": {"gross_power_w_kg": 15.15}},
            "Dev3": {"umberger2010_uchida2016": {"gross_power_w_kg": 15.0}},
        },
        "per_clip": {
            "FR3/c1": _clip("FR3", 15.15),
            "Dev3/c1": _clip("Dev3", 15.0),
            # Dev3/c2_hot failed in eval_swap!
        },
    }

    cf_unpaired = analyze_metabolics.decompose_counterfactual_2x2(normal, swap, paired=False)
    assert cf_unpaired["paired"] is False
    assert abs(cf_unpaired["mech_pct"] - 1.0) > 2.0  # badly biased by unpaired hot clip

    cf_paired = analyze_metabolics.decompose_counterfactual_2x2(normal, swap, paired=True)
    assert cf_paired["paired"] is True
    assert cf_paired["n_paired_fr3"] == 1
    assert cf_paired["n_paired_dev3"] == 1
    assert cf_paired["mech_pct"] == pytest.approx(1.0, abs=1e-6)
    assert cf_paired["kin_pct"] == pytest.approx(0.0, abs=1e-6)
    assert cf_paired["mech_pct"] + cf_paired["kin_pct"] == pytest.approx(cf_paired["total_pct"], abs=1e-9)


def test_v33_preset_impedance_fields_and_runner_cfg_wiring(tmp_path: Path):
    from muscle_supermimic.tasks.tracking.config.mshuman700.rl_cfg import SuperMimicRunnerCfg

    v33 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v33"])
    assert v33.long_clips is True
    assert v33.disable_clip_phase is True
    assert v33.episode_length_s == pytest.approx(12.0)
    assert v33.balance_shoes is True
    assert v33.root_pos_z_weight == pytest.approx(30.0)
    assert v33.impedance_metabolic_reg is True
    assert tuple(v33.impedance_metabolic_reg_clip) == pytest.approx((0.5, 2.5))
    assert v33.impedance_pgd_iters == 16
    assert v33.impedance_reg == pytest.approx(0.01)
    assert v33.impedance_cocontract_scale == pytest.approx(0.0)
    assert v33.impedance_tau_cap_frac == pytest.approx(0.25)
    assert v33.impedance_omega_n == pytest.approx(10.0)
    assert v33.impedance_zeta == pytest.approx(0.9)
    assert v33.impedance_tau_act == pytest.approx(0.02)

    cfg = SuperMimicRunnerCfg()
    train_multi_shoe.apply_impedance_args(cfg, v33)
    assert cfg.impedance_metabolic_reg is True
    assert cfg.impedance_metabolic_reg_clip == pytest.approx((0.5, 2.5))
    assert cfg.impedance_pgd_iters == 16
    assert cfg.impedance_reg == pytest.approx(0.01)
    assert cfg.impedance_cocontract_scale == pytest.approx(0.0)
    assert cfg.impedance_tau_cap_frac == pytest.approx(0.25)
    assert cfg.impedance_omega_n == pytest.approx(10.0)
    assert cfg.impedance_zeta == pytest.approx(0.9)
    assert cfg.impedance_tau_act == pytest.approx(0.02)

    # Explicit CLI flags override v33 preset values cleanly.
    over = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v33",
        "--impedance-omega-n", "12.0",
        "--impedance-metabolic-reg-clip", "0.4", "3.0",
    ])
    cfg_over = SuperMimicRunnerCfg()
    train_multi_shoe.apply_impedance_args(cfg_over, over)
    assert cfg_over.impedance_omega_n == pytest.approx(12.0)
    assert cfg_over.impedance_metabolic_reg_clip == pytest.approx((0.4, 3.0))

    # v32 leaves v33-only fields untouched at backward-compatible SuperMimicRunnerCfg defaults.
    v32 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v32"])
    cfg_v32 = SuperMimicRunnerCfg()
    train_multi_shoe.apply_impedance_args(cfg_v32, v32)
    assert cfg_v32.impedance_omega_n == pytest.approx(15.0)
    assert cfg_v32.impedance_metabolic_reg_clip == pytest.approx((0.2, 6.0))


def test_build_audit_summary_records_paired_counterfactual_with_swap_normal_report(tmp_path: Path):
    def _model_block(power: float) -> dict:
        cot = power / 3.0
        cot_net = (power - 1.2) / 3.0
        return {
            "gross_power_w_kg": power,
            "gross_power_drift_corrected_w_kg": power,
            "cot_gross_ref_speed_j_kg_m": cot,
            "cot_net_ref_speed_j_kg_m": cot_net,
            "cot_gross_drift_corrected_j_kg_m": cot,
            "cot_gross_j_kg_m": cot,
            "cot_net_j_kg_m": cot_net,
            "running_economy_gross_ref_speed_ml_o2_kg_km": cot * 47.8,
            "running_economy_gross_ml_o2_kg_km": cot * 47.8,
            "speed_mps": 3.0,
            "ref_speed_mps": 3.0,
            "speed_drift_pct": 0.0,
            "ke_drift_w_kg": 0.0,
            "pe_drift_w_kg": 0.0,
            "n_speed_drift_flagged": 0,
            "by_group_w_kg": {"hamstrings": 1.2},
        }

    def _shoe_block(power: float) -> dict:
        blk = _model_block(power)
        return {
            "mean_activation": 0.21,
            "umberger2010_uchida2016": blk,
            "umberger2010": blk,
            "bhargava2004": blk,
        }

    def _clip(shoe: str, power: float) -> dict:
        blk = _model_block(power)
        return {"shoe": shoe, "umberger2010_uchida2016": blk, "umberger2010": blk, "bhargava2004": blk}

    # Simulate last-3 averaged report (no per_clip) alongside matching 8k normal + swap reports (with per_clip).
    normal_8k = {
        "by_shoe": {"FR3": _shoe_block(15.0), "Dev3": _shoe_block(0.5 * (15.15 + 16.665))},
        "comparison_dev3_vs_fr3": {
            mk: analyze_metabolics._compare_shoe_models(_model_block(15.0), _model_block(0.5 * (15.15 + 16.665)))
            for mk in ("umberger2010_uchida2016", "umberger2010", "bhargava2004")
        },
        "per_clip": {"FR3/c1": _clip("FR3", 15.0), "Dev3/c1": _clip("Dev3", 15.15), "Dev3/c2_hot": _clip("Dev3", 16.665)},
    }
    swap_8k = {
        "by_shoe": {"FR3": _shoe_block(15.15), "Dev3": _shoe_block(15.0)},
        "per_clip": {"FR3/c1": _clip("FR3", 15.15), "Dev3/c1": _clip("Dev3", 15.0)},
    }
    avg_report = analyze_metabolics.average_metabolics_reports([normal_8k, normal_8k])
    assert "per_clip" not in avg_report

    out_json = tmp_path / "audit_summary.json"
    summary = analyze_metabolics.build_audit_summary(
        subject="F08",
        run="v33-long-8k",
        all_report=avg_report,
        swap_report=swap_8k,
        swap_normal_report=normal_8k,
        out_path=out_json,
    )
    cf = summary["counterfactual"]
    assert cf["paired"] is True
    assert cf["n_paired_fr3"] == 1
    assert cf["n_paired_dev3"] == 1
    assert cf["mech_pct"] == pytest.approx(1.0, abs=1e-6)
    assert cf["kin_pct"] == pytest.approx(0.0, abs=1e-6)
    assert json.loads(out_json.read_text(encoding="utf-8"))["counterfactual"]["paired"] is True


def test_v34_preset_foot_pitch_and_controlled_qpos_wiring(tmp_path: Path):
    import inspect
    from muscle_supermimic.tasks.tracking.config.mshuman700.rl_cfg import SuperMimicRunnerCfg
    from muscle_supermimic.tasks.tracking.mdp import rewards as mdp_rewards

    v34 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v34"])
    # Foot-pitch & controlled-qpos tracking upgrades
    assert v34.qpos_weight == pytest.approx(3.0)
    assert v34.qpos_wexp == pytest.approx(10.0)
    assert v34.qpos_controlled_only is True
    assert v34.rpos_weight == pytest.approx(4.0)
    assert v34.rpos_wexp == pytest.approx(100.0)
    assert v34.rpos_calcn_forefoot_offset_m == pytest.approx(0.18)
    assert v34.rquat_weight == pytest.approx(3.0)
    assert v34.rquat_wexp == pytest.approx(15.0)
    assert v34.rquat_foot_weight == pytest.approx(6.0)
    assert v34.flight_scale_bw == pytest.approx(0.08)
    assert v34.flight_scale_bw * 0.75 == pytest.approx(0.06)

    # Inherits v33 long-clips & impedance config
    assert v34.long_clips is True
    assert v34.disable_clip_phase is True
    assert v34.episode_length_s == pytest.approx(12.0)
    cfg = SuperMimicRunnerCfg()
    train_multi_shoe.apply_impedance_args(cfg, v34)
    assert cfg.impedance_omega_n == pytest.approx(10.0)
    assert cfg.impedance_tau_cap_frac == pytest.approx(0.25)
    assert cfg.impedance_metabolic_reg_clip == pytest.approx((0.5, 2.5))
    assert cfg.impedance_reg == pytest.approx(0.01)
    assert cfg.impedance_cocontract_scale == pytest.approx(0.0)

    # Verify reward function signatures accept exact v34 param names.
    assert "controlled_only" in inspect.signature(mdp_rewards.mimic_qpos).parameters
    assert "calcn_forefoot_offset_m" in inspect.signature(mdp_rewards.mimic_rpos).parameters
    assert "foot_weight" in inspect.signature(mdp_rewards.mimic_rquat).parameters
    assert "flight_scale_bw" in inspect.signature(mdp_rewards.mimic_grf).parameters
    assert "flight_scale_bw" in inspect.signature(mdp_rewards.mimic_grf_xy).parameters

    # Explicit CLI overrides win and v33 stays backward-compatible.
    over = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v34",
        "--no-qpos-controlled-only",
        "--rpos-calcn-forefoot-offset-m", "0.0",
        "--flight-scale-bw", "0.05",
    ])
    assert over.qpos_controlled_only is False
    assert over.rpos_calcn_forefoot_offset_m == pytest.approx(0.0)
    assert over.flight_scale_bw == pytest.approx(0.05)

    v33 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v33"])
    assert v33.qpos_controlled_only is None
    assert v33.rpos_calcn_forefoot_offset_m is None
    assert v33.flight_scale_bw == pytest.approx(0.04)


def test_v35_preset_inherits_v34_and_preserves_mounted_bristle_and_k_shoe(tmp_path: Path):
    v34 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v34"])
    v35 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v35"])
    for key in train_multi_shoe.TRAINING_PRESETS["v34"]:
        assert getattr(v35, key) == getattr(v34, key), f"mismatch on {key}"
    # v35 must NOT override per-shoe mounted bristle_shear_fraction or shoe_bending_stiffness.
    assert v35.bristle_shear_fraction is None
    assert not hasattr(v35, "shoe_bending_stiffness")

    # Verify combined_mount preserves shoe-specific equalized bsf and explicit k_shoe=0.0 cleanly.
    fr3_cal = {"shoe_mount": {"bristle_shear_fraction": 0.9995, "right_shoe_bending_stiffness_nm_rad": 0.0, "left_shoe_bending_stiffness_nm_rad": 0.0}}
    dev3_cal = {"shoe_mount": {"bristle_shear_fraction": 0.8071, "right_shoe_bending_stiffness_nm_rad": 0.0, "left_shoe_bending_stiffness_nm_rad": 0.0}}
    mount = train_multi_shoe.combined_mount(fr3_cal, dev3_cal)
    assert mount["shoes"][0]["bristle_shear_fraction"] == pytest.approx(0.9995)
    assert mount["shoes"][1]["bristle_shear_fraction"] == pytest.approx(0.8071)
    assert mount["shoes"][0]["right_shoe_bending_stiffness_nm_rad"] == 0.0
    assert mount["shoes"][1]["right_shoe_bending_stiffness_nm_rad"] == 0.0


def test_v38_preset_and_reward_signatures(tmp_path: Path):
    import inspect
    from muscle_supermimic.tasks.tracking.mdp import rewards as mdp_rewards

    v35 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v35"])
    v38 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v38"])
    legacy = train_multi_shoe.parse_args(["--out", str(tmp_path)])

    # Backward compatibility: legacy and v35 keep v38 terms disabled.
    assert legacy.root_pos_flight_z_weight is None
    assert legacy.foot_ori_weight == pytest.approx(0.0)
    assert v35.root_pos_flight_z_weight is None
    assert v35.foot_ori_weight == pytest.approx(0.0)

    # v38 preset exact values from #191.
    assert v38.root_pos_weight == pytest.approx(2.0)
    assert v38.root_pos_z_weight == pytest.approx(30.0)
    assert v38.root_pos_flight_z_weight == pytest.approx(180.0)
    assert v38.foot_ori_weight == pytest.approx(2.0)
    assert v38.foot_ori_wexp == pytest.approx(15.0)
    assert v38.rquat_foot_weight == pytest.approx(4.0)
    assert v38.metabolic_weight == pytest.approx(2.2)
    assert v38.muscle_effort_weight == pytest.approx(1.0)
    assert v38.qpos_controlled_only is True
    assert v38.rpos_calcn_forefoot_offset_m == pytest.approx(0.18)
    assert v38.impedance_omega_n == pytest.approx(10.0)
    assert v38.bristle_shear_fraction is None

    # Explicit CLI overrides win over preset v38.
    over = train_multi_shoe.parse_args([
        "--out", str(tmp_path), "--preset", "v38",
        "--root-pos-flight-z-weight", "120.0",
        "--foot-ori-weight", "1.5",
        "--foot-ori-wexp", "20.0",
    ])
    assert over.root_pos_flight_z_weight == pytest.approx(120.0)
    assert over.foot_ori_weight == pytest.approx(1.5)
    assert over.foot_ori_wexp == pytest.approx(20.0)

    # Verify reward function signatures match wired param names.
    assert "flight_z_weight" in inspect.signature(mdp_rewards.mimic_root_pos).parameters
    assert "w_exp" in inspect.signature(mdp_rewards.mimic_foot_ori).parameters


def test_v39_c3_muscle_overrides_rajagopal_curves_torch_cost_and_preset(tmp_path: Path):
    import torch
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        MSHUMAN700_NEUTRAL_LM_OVERRIDE,
        RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M,
        TorchMetabolicCost,
        _coupled_neutral_tendon_lengths,
        _mujoco_fl,
        extract_muscle_params,
        rajagopal_fp,
        strip_side,
    )

    # 1. Exact C3 MSHUMAN700_NEUTRAL_LM_OVERRIDE values and Ps_* l_opt anchoring.
    expected_overrides = {
        "vaslat": 0.72, "vasmed": 0.72, "vasint": 0.72, "recfem": 0.72,
        "gasmed": 1.08, "addmagDist": 0.80, "addmagMid": 0.90, "addmagProx": 0.90, "addmagIsch": 0.90,
    }
    for k, v in expected_overrides.items():
        assert MSHUMAN700_NEUTRAL_LM_OVERRIDE[k] == pytest.approx(v)

    m = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=SubjectScale()).spec_fn().compile()
    params = extract_muscle_params(m, body_mass_kg=66.5)
    ten_l0 = _coupled_neutral_tendon_lengths(m)
    assert ten_l0 is not None
    trn_ids = m.actuator_trnid[:, 0]
    psoas_checked = 0
    for i, name in enumerate(params.names):
        base = strip_side(name)
        cos_a0 = float(np.cos(params.pennation_angle_rad[i]))
        if base in expected_overrides:
            lm0 = (float(ten_l0[trn_ids[i]]) - params.l_t_slack[i]) / (params.l_opt[i] * cos_a0)
            assert lm0 == pytest.approx(expected_overrides[base], abs=1e-4), f"{name}: lm0={lm0}"
        if base.startswith("Ps_"):
            assert params.l_opt[i] == pytest.approx(RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M, rel=1e-4)
            psoas_checked += 1
    assert psoas_checked >= 10

    # 2. Exact continuity & parity of _mujoco_fl(0.5, 1.6) and rajagopal_fp vs compliant_tendon.py.
    ln_grid = np.array([0.4, 0.5, 0.75, 1.0, 1.15, 1.30, 1.45, 1.60, 1.80, 1.95])
    fl = _mujoco_fl(ln_grid, 0.5, 1.6)
    assert fl[0] == 0.0 and fl[1] == 0.0 and fl[2] == pytest.approx(0.5) and fl[3] == pytest.approx(1.0)
    # Continuity at b = 1.30 (old bug returned 0.28 from left vs 0.50 from right).
    assert fl[5] == pytest.approx(0.5, abs=1e-12)
    assert _mujoco_fl(np.array([1.299999, 1.300001]), 0.5, 1.6) == pytest.approx([0.5, 0.5], abs=1e-4)
    assert fl[-1] == 0.0

    fp = rajagopal_fp(np.array([0.8, 1.0, 1.35, 1.6, 1.8]))
    assert fp[0] == 0.0 and fp[1] == 0.0
    assert fp[2] == pytest.approx((np.exp(4.0 * 0.35 / 0.6) - 1.0) / np.expm1(4.0), rel=1e-12)
    assert fp[3] == pytest.approx(1.0, rel=1e-12)
    assert fp[4] == pytest.approx(1.0 + 6.791038 * 0.2, abs=1e-5)

    # 3. TorchMetabolicCost compliant_tendons uses true physiological (L - l_t_slack) / l_opt with finite grads.
    tmc = TorchMetabolicCost(m, device="cpu", body_mass_kg=66.5)
    L_stretched = torch.tensor(params.l_t_slack + 1.35 * params.l_opt * np.cos(params.pennation_angle_rad), dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    Ld = torch.full((1, m.nu), -0.04, dtype=torch.float32, requires_grad=True)
    f_cap = torch.tensor(params.f_max, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    act = torch.full((1, m.nu), 0.30, dtype=torch.float32, requires_grad=True)
    exc = torch.full((1, m.nu), 0.25, dtype=torch.float32, requires_grad=True)
    p_comp = tmc.net_power_w_kg(L_stretched, Ld, f_cap, act, exc, compliant_tendons=True)
    assert torch.isfinite(p_comp).all() and float(p_comp.item()) > 0.0
    p_comp.sum().backward()
    for t_in in (L_stretched, Ld, f_cap, act, exc):
        assert t_in.grad is not None and torch.isfinite(t_in.grad).all()
    # Stretched fibers (lm=1.35 -> fl < 1) must have strictly lower AM+SL heat than optimal fibers (lm=0.95 -> fl=1).
    L_opt = torch.tensor(params.l_t_slack + 0.95 * params.l_opt * np.cos(params.pennation_angle_rad), dtype=torch.float32).unsqueeze(0)
    p_opt = tmc.net_power_w_kg(L_opt, Ld.detach(), f_cap.detach(), act.detach(), exc.detach(), compliant_tendons=True)
    assert float(p_comp.detach().item()) < float(p_opt.detach().item())

    # 4. analyze_metabolics uses exact rajagopal_fp + sim_l_m_norm fl/f_iso (no stale MuJoCo quadratic fp_norm).
    T = 12
    qpos = np.repeat(m.qpos0[None, :], T, axis=0)
    qpos[:, 0] = np.linspace(0.0, 0.36, T)
    act_np = np.full((T, 1, m.nu), 0.25, dtype=np.float32)
    lm_const = np.full((T, 1, m.nu), 1.35, dtype=np.float32)
    f_ten = (0.35 * params.f_max[None, None, :] * np.cos(params.pennation_angle_rad)[None, None, :]).astype(np.float32)
    v_fib = np.full((T, 1, m.nu), -0.05, dtype=np.float32)
    rollout = tmp_path / "sim_tendon_rollout.npz"
    np.savez(
        rollout,
        names=np.array(["FR3_1"]),
        qpos=qpos[:, None, :].astype(np.float32),
        act=act_np,
        alive=np.ones((T, 1), dtype=np.float32),
        fps=np.array(100.0),
        sim_v_fiber=v_fib,
        sim_f_tendon=f_ten,
        sim_l_m_norm=lm_const,
    )
    rep = analyze_metabolics.analyze_rollout(rollout, subject_scale=SubjectScale(mass_kg=66.5), use_stride_window=False, compliant_tendons=True)
    # With true rajagopal_fp(1.35)=0.174 < 0.35, f_ce > 0 so mechanical work is strictly positive!
    # (Under the old quadratic fp_norm(1.35)=0.667 > 0.35, f_ce was wrongly clipped to 0.0 -> mech work = 0!)
    mech_w = rep["by_shoe"]["FR3"]["umberger2010_uchida2016"]["components_w_kg"]["mechanical_work"]
    assert mech_w > 0.5, f"Expected positive mechanical work with exact rajagopal_fp(1.35), got {mech_w}"

    # 5. v39 preset inherits exact v38 reward weights.
    v38 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v38"])
    v39 = train_multi_shoe.parse_args(["--out", str(tmp_path), "--preset", "v39"])
    for key in train_multi_shoe.TRAINING_PRESETS["v38"]:
        assert getattr(v39, key) == getattr(v38, key), f"v39/v38 mismatch on {key}"

    # 6. v39b/v45 TorchMetabolicCost regression: bounded under bang-bang u != a (no 108 W/kg spike),
    # matches NumPy Umberger (include_negative_mechanical_work=True) on eccentric lengthening, and
    # stateful step_compliant_tendon / rollout_compliant_tendon_power agree across time_dim & autograd.
    u_bang = torch.zeros_like(act)
    u_bang[:, ::2] = 1.0
    p_bang = tmc.net_power_w_kg(L_opt, Ld.detach(), f_cap.detach(), act.detach(), u_bang, compliant_tendons=True)
    assert torch.isfinite(p_bang).all()
    assert float(p_bang.item()) < 50.0, f"Bang-bang TorchMetabolicCost spiked to {p_bang.item():.1f} W/kg"
    # Rigid-tendon lengthening must include signed negative mechanical work (include_negative_mechanical_work=True).
    Ld_len = torch.full_like(Ld, 0.08)
    L_mid = torch.tensor(0.5 * (params.lr0 + params.lr1), dtype=torch.float32).unsqueeze(0)
    p_len = tmc.net_power_w_kg(L_mid, Ld_len, f_cap.detach(), act.detach(), act.detach(), compliant_tendons=False)
    a_np = act.detach().numpy()
    vf_len_np = Ld_len.detach().numpy()
    ref_len_inc = analyze_metabolics.umberger2010_uchida2016(
        {"act": a_np, "exc": a_np, "v_fiber": vf_len_np, "v_norm": vf_len_np / params.l_opt[None, :], "l_norm": np.full_like(a_np, 0.9), "fl": np.ones_like(a_np), "f_act": (f_cap * act).detach().numpy()},
        params, use_uchida_recruitment=True, include_negative_mechanical_work=True,
    )["net_w"] / params.body_mass_kg
    assert float(p_len.item()) == pytest.approx(float(ref_len_inc[0]), rel=1e-3, abs=1e-3)
    # Steady compliant shortening with u == a stays positive and strictly below rigid-tendon shortening cost.
    p_steady = tmc.net_power_w_kg(L_opt, Ld.detach(), f_cap.detach(), act.detach(), act.detach(), compliant_tendons=True)
    p_rigid_short = tmc.net_power_w_kg(L_mid, Ld.detach(), f_cap.detach(), act.detach(), act.detach(), compliant_tendons=False)
    assert 0.0 < float(p_steady.item()) < float(p_rigid_short.item())









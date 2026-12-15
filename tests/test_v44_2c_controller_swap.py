"""Focused unit, CUDA parity, corridor-occupancy, swap-reconciliation, and scorecard tests for v44.2C."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_v44_2c_controller_swap as v44_2c

REAL_LOGS_ROOT = Path("D:/Biomotions/shoemimic/logs")


def _make_synthetic_swap_rollout(
    path: Path,
    *,
    is_swap: bool,
    n_steps: int = 300,
    fps: float = 100.0,
) -> None:
    """Create a synthetic 2-clip (FR3 held-out, Dev3 held-out) rollout pair with exact known shifts."""
    names = np.array(["FR3\\held-out\\00p5s_03p0s\\FR3_1", "Dev3\\held-out\\00p5s_03p0s\\Dev3_1"])
    nq = 37
    t = np.arange(n_steps, dtype=np.float64)
    qpos = np.zeros((n_steps, 2, nq), dtype=np.float32)
    ref_qpos = np.zeros((n_steps * 2, nq), dtype=np.float32)
    alive = np.ones((n_steps, 2), dtype=bool)
    grf = np.zeros((n_steps, 2, 2), dtype=np.float32)

    qidx = v44_2c.resolve_mujoco_qpos_indices(nq)
    joints = qidx["joints"]

    for ci in range(2):
        # Which physical shoe is worn on clip ci?
        # Normal: clip 0 = FR3_shoe, clip 1 = Dev3_shoe.
        # Swap:   clip 0 = Dev3_shoe, clip 1 = FR3_shoe.
        dev3_shoe = (ci == 0 and is_swap) or (ci == 1 and not is_swap)
        # Forward speed: 3.50 m/s in FR3_shoe, 3.45 m/s in Dev3_shoe => Dev3 - FR3 = -0.05 m/s.
        v_x = 3.45 if dev3_shoe else 3.50
        qpos[:, ci, 0] = (t / fps) * v_x
        # Root z: 0.900 m in FR3_shoe, 0.896 m in Dev3_shoe => Dev3 - FR3 = -4.0 mm.
        qpos[:, ci, 2] = 0.896 if dev3_shoe else 0.900

        # Periodic stance windows every 50 frames (after t=50): FR3_shoe loads [10..30], Dev3_shoe loads [12..32].
        # Shifting the window slightly makes own-stance mean differ from jointly-loaded mean when knee ramps!
        for base in range(0, n_steps, 50):
            s0 = base + (12 if dev3_shoe else 10)
            s1 = min(s0 + 20, n_steps)
            grf[s0:s1, ci, 0] = 900.0
            grf[s0:s1, ci, 1] = 900.0

        # Ramp angle inside each 50-frame cycle + exact constant Dev3_shoe shift after trim (t >= 50).
        phase = (t % 50) / 50.0
        for si in range(2):
            knee_base_deg = 20.0 + 10.0 * phase
            ankle_base_deg = 5.0 + 4.0 * np.sin(2.0 * np.pi * phase)
            hip_base_deg = 15.0 + 5.0 * phase
            # Inject huge startup transient for t < 50 to prove 0.5 s trim removes it.
            startup = np.where(t < 50, 40.0 if dev3_shoe else -40.0, 0.0)
            # Known true matched shifts (Dev3_shoe - FR3_shoe): knee +1.5 deg, ankle -0.6 deg, hip +0.8 deg.
            qpos[:, ci, joints["knee_angle"][si]] = np.deg2rad(knee_base_deg + (1.5 if dev3_shoe else 0.0) + startup)
            qpos[:, ci, joints["ankle_angle"][si]] = np.deg2rad(ankle_base_deg + (-0.6 if dev3_shoe else 0.0) + startup)
            qpos[:, ci, joints["hip_flexion"][si]] = np.deg2rad(hip_base_deg + (0.8 if dev3_shoe else 0.0) + startup)
            qpos[:, ci, joints["mtp_angle"][si]] = np.deg2rad(-10.0 + (0.4 if dev3_shoe else 0.0))

    np.savez_compressed(
        path,
        names=names,
        qpos=qpos,
        ref_qpos=ref_qpos,
        alive=alive,
        sim_grf_z_n=grf,
        fps=np.array(fps),
    )


def _write_synthetic_metab_json(path: Path, *, is_swap: bool) -> None:
    clips = ["FR3\\held-out\\00p5s_03p0s\\FR3_1", "Dev3\\held-out\\00p5s_03p0s\\Dev3_1"]
    per_clip = {}
    for ci, name in enumerate(clips):
        dev3_shoe = (ci == 0 and is_swap) or (ci == 1 and not is_swap)
        gp = 12.50 if dev3_shoe else 12.00  # Dev3 - FR3 = +0.50 W/kg (+4.167%)
        pf = 2.80 if dev3_shoe else 2.50  # Dev3 - FR3 = +0.30 W/kg
        per_clip[name] = {
            "umberger2010_uchida2016": {
                "n_strides": 4,
                "gross_power_w_kg": gp,
                "net_power_w_kg": gp - 1.2,
                "gross_power_drift_corrected_w_kg": gp,
                "cot_gross_j_kg_m": gp / 3.5,
                "cot_gross_ref_speed_j_kg_m": gp / 3.5,
                "cot_gross_drift_corrected_j_kg_m": gp / 3.5,
                "speed_mps": 3.45 if dev3_shoe else 3.50,
                "by_group_w_kg": {g: (pf if g == "plantarflexors" else 1.0) for g in v44_2c.METAB_GROUPS},
                "components_w_kg": {
                    "activation_maintenance": 4.0 if dev3_shoe else 3.8,
                    "shortening_lengthening": 2.1 if dev3_shoe else 1.9,
                    "mechanical_work": 1.2 if dev3_shoe else 1.1,
                },
            }
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"per_clip": per_clip}), encoding="utf-8")


def test_reconciled_swap_synthetic_both_stance_defs_trim_and_metabolics(tmp_path):
    """Verify Dev3_shoe - FR3_shoe sign, startup trim, own vs jointly-loaded stance difference, root_z, speed & metabolics."""
    norm_npz = tmp_path / "eval_all" / "holdout-rollout.npz"
    swap_npz = tmp_path / "eval_swap" / "holdout-rollout.npz"
    norm_npz.parent.mkdir(parents=True)
    swap_npz.parent.mkdir(parents=True)
    _make_synthetic_swap_rollout(norm_npz, is_swap=False)
    _make_synthetic_swap_rollout(swap_npz, is_swap=True)
    _write_synthetic_metab_json(norm_npz.parent / "metabolics" / "metabolics.json", is_swap=False)
    _write_synthetic_metab_json(swap_npz.parent / "metabolics" / "metabolics.json", is_swap=True)

    rep = v44_2c.run_swap_reconciliation(
        normal_npz=norm_npz,
        swap_npz=swap_npz,
        subjects=("S01",),
        checkpoints=("008000",),
        thresholds_n=(100.0, 200.0),
        out_dir=tmp_path / "out_swap",
    )
    rows = [
        r
        for r in rep["summary_rows"]
        if r["split"] == "held-out" and r["side"] == "both" and r["threshold_n"] == 100.0
    ]
    assert len(rows) == 1
    r = rows[0]
    # Matched (jointly-loaded) shifts recover exact injected constants despite huge startup transient (<50 frames).
    assert r["matched_knee_angle_deg"] == pytest.approx(1.5, abs=1e-4)
    assert r["matched_ankle_angle_deg"] == pytest.approx(-0.6, abs=1e-4)
    assert r["matched_hip_flexion_deg"] == pytest.approx(0.8, abs=1e-4)
    assert r["rms_knee_angle_deg"] == pytest.approx(1.5, abs=1e-4)
    assert r["rms_ankle_angle_deg"] == pytest.approx(0.6, abs=1e-4)
    # Own-stance mean differs from jointly-loaded mean because Dev3_shoe stance is shifted 2 frames later along a +0.2 deg/frame ramp (+0.4 deg extra)!
    assert r["own_knee_angle_deg"] == pytest.approx(1.5 + 0.4, abs=1e-3)
    assert abs(r["own_knee_angle_deg"] - r["matched_knee_angle_deg"]) > 0.3
    # Root_z sag and forward speed.
    assert r["matched_root_z_mm"] == pytest.approx(-4.0, abs=1e-3)
    assert r["delta_speed_own_mps"] == pytest.approx(-0.05, abs=1e-3)
    # Metabolic swap breakdown.
    m_ho = [m for m in rep["metabolic_summary"] if m["split"] == "held-out"][0]
    assert m_ho["delta_gross_power_w_kg"] == pytest.approx(0.50, abs=1e-6)
    assert m_ho["delta_grp_plantarflexors_w_kg"] == pytest.approx(0.30, abs=1e-6)
    assert (tmp_path / "out_swap" / "swap_reconciliation.png").is_file()


@pytest.mark.skipif(
    not (REAL_LOGS_ROOT / "subjects" / "F06" / "v43-corridor-8k" / "eval_all" / "model_008000" / "holdout-rollout.npz").is_file(),
    reason="Real F06/F11 v43-corridor-8k eval_{all,swap} archives not present",
)
def test_reconciled_swap_reproduces_codex_swap_csv_on_real_archives(tmp_path):
    """Reproduce Codex's swap.csv numbers on F06/F11 eval_{all,swap} (F06 +0.18/+0.82 deg, F11 +0.85/+1.28 deg)."""
    rep = v44_2c.run_swap_reconciliation(
        logs_root=REAL_LOGS_ROOT,
        subjects=("F06", "F11"),
        checkpoints=("007000", "007500", "008000"),
        thresholds_n=(100.0, 200.0),
        out_dir=tmp_path / "real_swap",
    )

    def _pick(subj: str, ck: str, split: str, th: float = 100.0) -> dict:
        hits = [
            r
            for r in rep["summary_rows"]
            if r["subject"] == subj
            and r["checkpoint"] == ck
            and r["split"] == split
            and r["side"] == "both"
            and r["threshold_n"] == th
        ]
        assert len(hits) == 1
        return hits[0]

    f06_ho = _pick("F06", "008000", "held-out", 100.0)
    f06_all = _pick("F06", "008000", "all", 100.0)
    f11_ho = _pick("F11", "008000", "held-out", 100.0)
    f11_all = _pick("F11", "008000", "all", 100.0)

    # Exact parity with docs/shoemimic-digital-twin-review.md lines 1267-1273 & swap.csv.
    assert f06_ho["own_knee_angle_deg"] == pytest.approx(0.182, abs=0.005)
    assert f06_ho["matched_knee_angle_deg"] == pytest.approx(0.824, abs=0.005)
    assert f06_ho["rms_ankle_angle_deg"] == pytest.approx(1.111, abs=0.005)
    assert f06_all["own_knee_angle_deg"] == pytest.approx(0.218, abs=0.005)

    assert f11_ho["own_knee_angle_deg"] == pytest.approx(0.845, abs=0.005)
    assert f11_ho["matched_knee_angle_deg"] == pytest.approx(1.281, abs=0.005)
    assert f11_ho["rms_ankle_angle_deg"] == pytest.approx(1.263, abs=0.005)
    assert f11_all["own_knee_angle_deg"] == pytest.approx(0.893, abs=0.005)

    # 200 N threshold, root_z, hip, speed, and metabolics all populated cleanly.
    f06_200 = _pick("F06", "008000", "held-out", 200.0)
    assert math.isfinite(f06_200["matched_hip_flexion_deg"])
    assert math.isfinite(f06_200["matched_root_z_mm"])
    assert math.isfinite(f06_200["delta_speed_own_mps"])
    assert len(rep["metabolic_summary"]) > 0


def _write_synthetic_ankle_trace_npz(
    path: Path,
    *,
    midstance_df_err_deg: float,
    delta_dev3_q_deg: float,
    corrective_qeq_late: bool,
    kd_cap_active: bool = True,
) -> None:
    """Create a synthetic --record-ankle-control NPZ with clean stance cycles for corridor & overlay tests."""
    fps = 100.0
    n_steps = 320
    C = 2  # FR3_1, Dev3_1 (held-out)
    names = np.array(["FR3\\held-out\\00p5s_03p2s\\FR3_1", "Dev3\\held-out\\00p5s_03p2s\\Dev3_1"])
    alive = np.ones((n_steps, C), dtype=bool)
    tol_rad = math.radians(4.0)
    mass_kg = 70.0
    kp0 = np.array([120.0, 120.0], dtype=np.float64)
    kd_max = np.array([12.0, 12.0], dtype=np.float64)

    q_ref = np.zeros((n_steps, C, 2), dtype=np.float32)
    qd_ref = np.zeros((n_steps, C, 2), dtype=np.float32)
    q_sim = np.zeros((n_steps, C, 2), dtype=np.float32)
    qd_sim = np.zeros((n_steps, C, 2), dtype=np.float32)
    q_eq = np.zeros((n_steps, C, 2), dtype=np.float32)
    delta_q = np.zeros((n_steps, C, 2), dtype=np.float32)
    kp = np.full((n_steps, C, 2), 130.0, dtype=np.float32)
    kd = np.full((n_steps, C, 2), 12.0 if kd_cap_active else 6.0, dtype=np.float32)
    kd_cap = np.full((n_steps, C, 2), kd_cap_active, dtype=bool)
    kp_zoh = np.zeros((n_steps, C, 2), dtype=bool)
    kp_cap = np.zeros((n_steps, C, 2), dtype=bool)
    tau_des = np.zeros((n_steps, C, 2), dtype=np.float32)
    tau_mus = np.zeros((n_steps, C, 2), dtype=np.float32)
    tau_pas = np.zeros((n_steps, C, 2), dtype=np.float32)
    tau_net = np.zeros((n_steps, C, 2), dtype=np.float32)
    ext_mom = np.zeros((n_steps, C, 2), dtype=np.float32)
    grf_xyz = np.zeros((n_steps, C, 2, 3), dtype=np.float32)
    p_net = np.zeros((n_steps, C, 2), dtype=np.float32)
    p_mus = np.zeros((n_steps, C, 2), dtype=np.float32)

    for ci in range(C):
        shoe_shift = delta_dev3_q_deg if ci == 1 else 0.0
        for base in range(60, 260, 50):
            s0, s1 = base, base + 22  # 220 ms stance
            u = np.linspace(0.0, 1.0, s1 - s0)
            bump = np.sin(np.pi * u)
            grf_xyz[s0:s1, ci, :, 2] = (1500.0 * bump)[:, None]
            qr_deg = 12.0 * bump + shoe_shift
            err_deg = midstance_df_err_deg * (np.sin(np.pi * u) ** 2)
            qs_deg = qr_deg + err_deg
            # Corrective plantarflexion equilibrium offset: activates late (>70%) or early (>20%).
            dq_deg = np.where(u >= (0.72 if corrective_qeq_late else 0.20), -3.5, 0.2)
            for si in range(2):
                q_ref[s0:s1, ci, si] = np.deg2rad(qr_deg)
                q_sim[s0:s1, ci, si] = np.deg2rad(qs_deg)
                delta_q[s0:s1, ci, si] = np.deg2rad(dq_deg)
                q_eq[s0:s1, ci, si] = np.deg2rad(qr_deg + dq_deg)
                qd_ref[s0:s1, ci, si] = np.gradient(q_ref[s0:s1, ci, si], 1.0 / fps)
                qd_sim[s0:s1, ci, si] = np.gradient(q_sim[s0:s1, ci, si], 1.0 / fps)
                tau_des[s0:s1, ci, si] = -140.0 * bump
                tau_mus[s0:s1, ci, si] = -125.0 * bump
                tau_net[s0:s1, ci, si] = -125.0 * bump
                ext_mom[s0:s1, ci, si] = +125.0 * bump
                p_net[s0:s1, ci, si] = tau_net[s0:s1, ci, si] * qd_sim[s0:s1, ci, si]
                p_mus[s0:s1, ci, si] = p_net[s0:s1, ci, si]

    q_err = q_sim - q_ref
    q_abs = np.abs(q_err)
    np.savez_compressed(
        path,
        names=names,
        alive=alive,
        fps=np.array(fps),
        ank_body_mass_kg=np.array(mass_kg),
        ank_corridor_tol_rad=np.array(tol_rad),
        ank_kp0_nm_rad=kp0,
        ank_kp_zoh_max_nm_rad=np.array([250.0, 250.0]),
        ank_kd_runtime_max_nms_rad=kd_max,
        ank_q_ref_rad=q_ref,
        ank_qd_ref_rad_s=qd_ref,
        ank_q_sim_rad=q_sim,
        ank_qd_sim_rad_s=qd_sim,
        ank_q_eq_rad=q_eq,
        ank_delta_q_rad=delta_q,
        ank_q_err_rad=q_err,
        ank_q_abs_err_rad=q_abs,
        ank_corridor_excess_rad=np.maximum(q_abs - tol_rad, 0.0),
        ank_in_corridor=(q_abs <= tol_rad),
        ank_kp_nm_rad=kp,
        ank_kd_nms_rad=kd,
        ank_kd_cap_hit=kd_cap,
        ank_kp_zoh_hit=kp_zoh,
        ank_kp_cap_hit=kp_cap,
        ank_tau_des_nm=tau_des,
        ank_tau_des_stiff_nm=tau_des * 0.8,
        ank_tau_des_damp_nm=tau_des * 0.2,
        ank_tau_muscle_nm=tau_mus,
        ank_tau_passive_nm=tau_pas,
        ank_tau_net_nm=tau_net,
        ank_ext_moment_nm=ext_mom,
        ank_grf_xyz_n=grf_xyz,
        ank_power_net_w=p_net,
        ank_power_muscle_w=p_mus,
    )


def test_corridor_occupancy_and_trace_ankle_overlay(tmp_path):
    """Verify 4-deg corridor midstance dorsiflexion audit, damping-cap occupancy, and F06 vs F11 D overlay."""
    f06_npz = tmp_path / "f06_ank.npz"
    f11_npz = tmp_path / "f11_ank.npz"
    # F06: tightly tracked (< 0.4 deg), early correction, no kd cap hit.
    _write_synthetic_ankle_trace_npz(
        f06_npz, midstance_df_err_deg=0.4, delta_dev3_q_deg=+0.5, corrective_qeq_late=False, kd_cap_active=False
    )
    # F11: 3.4 deg midstance DF drift inside 4-deg corridor with late corrective q_eq and 100% kd cap occupancy!
    _write_synthetic_ankle_trace_npz(
        f11_npz, midstance_df_err_deg=3.4, delta_dev3_q_deg=+3.0, corrective_qeq_late=True, kd_cap_active=True
    )

    out_dir = tmp_path / "trace_out"
    rep = v44_2c.run_trace_ankle(f06_npz=f06_npz, f11_npz=f11_npz, out_dir=out_dir)

    c_f06 = rep["runners"]["F06"]["sides"]["right"]["corridor"]["FR3"]
    c_f11 = rep["runners"]["F11"]["sides"]["right"]["corridor"]["FR3"]

    assert c_f06["corridor_permits_excess_midstance_df"] is False
    assert c_f06["midstance_kd_cap_occupancy"] == pytest.approx(0.0, abs=1e-6)

    assert c_f11["corridor_permits_excess_midstance_df"] is True
    assert c_f11["in_corridor_frac_midstance"] == pytest.approx(1.0, abs=1e-6)
    assert c_f11["corridor_uncorrected_midstance_df_deg"] > 2.5
    assert c_f11["midstance_kd_cap_occupancy"] == pytest.approx(1.0, abs=1e-6)
    assert c_f11["qeq_response_lag_vs_peak_df_pct"] > 15.0

    # F11 - F06 overlay D = Delta_F11 - Delta_F06 = (+3.0) - (+0.5) = +2.5 deg at 50% stance!
    d_p50 = rep["comparison_f11_minus_f06"]["right"]["phase_checkpoints"]["p050"]["D_q_sim_deg"]
    assert d_p50 == pytest.approx(2.5, abs=0.05)

    for fname in (
        "corridor_audit.csv",
        "ankle_control_phase_curves.npz",
        "ankle_control_summary.json",
        "ankle_control_F06_right.png",
        "ankle_control_F11_right.png",
        "ankle_control_f06_vs_f11_right.png",
    ):
        p = out_dir / fname
        assert p.is_file() and p.stat().st_size > 0


def _write_synthetic_checkpoint_summary(path: Path, *, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def test_interaction_scorecard_synthetic_and_pluggable_v44_2ab_targets(tmp_path):
    """Verify Delta_F06, Delta_F11, D, signed D_err, shared excess, checkpoint consistency, and target overrides."""
    def _row(ck: str, ank_fr3: float, ank_dev3: float, knee_d: float, cop_d_m: float) -> dict:
        return {
            "split": "held-out",
            "side": "right",
            "threshold_n": 100.0,
            "checkpoint": ck,
            "ankle_angle_stance_pos_j_kg__FR3": ank_fr3,
            "ankle_angle_stance_pos_j_kg__Dev3": ank_dev3,
            "ankle_angle_stance_pos_j_kg__delta": ank_dev3 - ank_fr3,
            "ankle_angle_stance_t3_pos_j_kg__FR3": ank_fr3 * 0.8,
            "ankle_angle_stance_t3_pos_j_kg__Dev3": ank_dev3 * 0.8,
            "ankle_angle_stance_t3_pos_j_kg__delta": (ank_dev3 - ank_fr3) * 0.8,
            "ankle_angle_stance_t2_pos_j_kg__FR3": ank_fr3 * 0.2,
            "ankle_angle_stance_t2_pos_j_kg__Dev3": ank_dev3 * 0.2,
            "ankle_angle_stance_t2_pos_j_kg__delta": (ank_dev3 - ank_fr3) * 0.2,
            "knee_angle_stance_pos_j_kg__FR3": 0.40,
            "knee_angle_stance_pos_j_kg__Dev3": 0.40 + knee_d,
            "knee_angle_stance_pos_j_kg__delta": knee_d,
            "cop_ankle_ap_mean_m__FR3": 0.080,
            "cop_ankle_ap_mean_m__Dev3": 0.080 + cop_d_m,
            "cop_ankle_ap_mean_m__delta": cop_d_m,
        }

    f06_base = tmp_path / "f06_base.csv"
    f11_base = tmp_path / "f11_base.csv"
    _write_synthetic_checkpoint_summary(
        f06_base,
        rows=[
            _row("human", 0.40, 0.44, -0.01, -0.002),
            _row("model_007000", 0.70, 0.69, 0.02, -0.001),
            _row("model_007500", 0.70, 0.68, 0.02, -0.001),
            _row("model_008000", 0.70, 0.67, 0.02, -0.001),
            _row("checkpoint_mean", 0.70, 0.68, 0.02, -0.001),
        ],
    )
    _write_synthetic_checkpoint_summary(
        f11_base,
        rows=[
            _row("human", 0.50, 0.36, +0.13, -0.052),
            _row("model_007000", 1.00, 0.98, 0.03, -0.001),
            _row("model_007500", 1.00, 0.98, 0.03, -0.001),
            _row("model_008000", 1.00, 1.00, 0.03, -0.001),
            _row("checkpoint_mean", 1.00, 0.9866666667, 0.03, -0.001),
        ],
    )

    # 1. Default human rows from CSV.
    rep = v44_2c.run_scorecard(
        variants={"baseline": (f06_base, f11_base)},
        out_dir=tmp_path / "sc_default",
        splits=("held-out",),
        sides=("right",),
        thresholds_n=(100.0,),
    )
    ank = [
        r
        for r in rep["scorecard_rows"]
        if r["checkpoint"] == "checkpoint_mean" and r["metric"] == "ankle_angle_stance_pos_j_kg"
    ][0]
    assert ank["delta_f06_meas"] == pytest.approx(+0.04, abs=1e-9)
    assert ank["delta_f11_meas"] == pytest.approx(-0.14, abs=1e-9)
    assert ank["D_meas"] == pytest.approx(-0.18, abs=1e-9)
    assert ank["delta_f06_sim"] == pytest.approx(-0.02, abs=1e-9)
    assert ank["delta_f11_sim"] == pytest.approx(-0.0133333333, abs=1e-6)
    assert ank["D_sim"] == pytest.approx(+0.0066666667, abs=1e-6)
    assert ank["D_err"] == pytest.approx(ank["D_sim"] - ank["D_meas"], abs=1e-9)
    assert ank["err_f06"] == pytest.approx(-0.06, abs=1e-9)
    assert ank["err_f11"] == pytest.approx(+0.1266666667, abs=1e-6)
    assert ank["shared_excess_mean"] > 0.40  # large positive excess work scored separately

    # Across 7k (-0.01), 7.5k (0.00), 8k (+0.03) => sign NOT consistent!
    cons_ank = [c for c in rep["checkpoint_consistency"] if c["metric"] == "ankle_angle_stance_pos_j_kg"][0]
    assert cons_ank["sign_consistent"] is False

    # 2. Pluggable validated v44.2A/B target override with credible D_range!
    targets_path = tmp_path / "v44_2ab_targets.json"
    targets_path.write_text(
        json.dumps(
            {
                "targets": {
                    "cop_ankle_ap_mean_m": {
                        "in_display_units": True,
                        "F06_delta": -2.1,
                        "F11_delta": -6.1,
                        "D_range": [-8.0, -1.0],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_ov = v44_2c.run_scorecard(
        variants={"baseline": (f06_base, f11_base)},
        targets_json=targets_path,
        out_dir=tmp_path / "sc_override",
        splits=("held-out",),
        sides=("right",),
        thresholds_n=(100.0,),
    )
    cop = [
        r
        for r in rep_ov["scorecard_rows"]
        if r["checkpoint"] == "checkpoint_mean" and r["metric"] == "cop_ankle_ap_mean_m"
    ][0]
    assert cop["target_source"] == "override"
    assert cop["D_meas"] == pytest.approx(-4.0, abs=1e-9)
    assert cop["D_sim"] == pytest.approx(0.0, abs=1e-9)
    assert cop["D_err"] == pytest.approx(+4.0, abs=1e-9)
    assert cop["in_target_range"] is False
    assert (tmp_path / "sc_override" / "interaction_scorecard.md").is_file()
    assert (tmp_path / "sc_override" / "interaction_scorecard.png").is_file()


@pytest.mark.skipif(
    not (REAL_LOGS_ROOT / "subjects" / "F06" / "v44.1-work" / "checkpoint_summary.csv").is_file(),
    reason="Real F06/F11 v44.1-work checkpoint_summary.csv files not present",
)
def test_interaction_scorecard_reproduces_review_table_on_real_archives(tmp_path):
    """Reproduce docs/shoemimic-digital-twin-review.md lines 1192-1197 exact baseline interaction table."""
    rep = v44_2c.run_scorecard(logs_root=REAL_LOGS_ROOT, out_dir=tmp_path / "real_sc")
    by_m = {
        r["metric"]: r
        for r in rep["scorecard_rows"]
        if r["variant"] == "baseline_v44_1"
        and r["split"] == "held-out"
        and r["side"] == "right"
        and r["threshold_n"] == 100.0
        and r["checkpoint"] == "checkpoint_mean"
    }
    assert by_m["ankle_angle_stance_pos_j_kg"]["D_meas"] == pytest.approx(-0.171, abs=0.002)
    assert by_m["ankle_angle_stance_pos_j_kg"]["D_sim"] == pytest.approx(-0.003, abs=0.002)
    assert by_m["ankle_angle_stance_t3_pos_j_kg"]["D_meas"] == pytest.approx(-0.155, abs=0.002)
    assert by_m["ankle_angle_stance_t3_pos_j_kg"]["D_sim"] == pytest.approx(+0.006, abs=0.002)
    assert by_m["knee_angle_stance_pos_j_kg"]["D_meas"] == pytest.approx(+0.148, abs=0.002)
    assert by_m["knee_angle_stance_pos_j_kg"]["D_sim"] == pytest.approx(+0.012, abs=0.002)
    assert by_m["cop_ankle_ap_mean_m"]["D_meas"] == pytest.approx(-51.9, abs=0.2)
    assert by_m["cop_ankle_ap_mean_m"]["D_sim"] == pytest.approx(0.0, abs=0.2)

    cons_ank = [
        c
        for c in rep["checkpoint_consistency"]
        if c["variant"] == "baseline_v44_1"
        and c["split"] == "held-out"
        and c["side"] == "right"
        and c["threshold_n"] == 100.0
        and c["metric"] == "ankle_angle_stance_pos_j_kg"
    ][0]
    assert cons_ank["sign_consistent"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp evaluate.py parity test")
def test_evaluate_ankle_control_trace_cuda_graphed_vs_eager_and_trace_off_parity(tmp_path):
    """Verify record_ankle_control=True graphed vs eager parity, trace-off parity, impedance math, and bio parity."""
    from dataclasses import asdict
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from test_passive_mtp_reset import _make_pose_frames, _write_synthetic_plantar_mesh, _write_synthetic_shoe

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeProfileCfg
    from muscle_supermimic.tasks.tracking.scripts.evaluate import evaluate

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", model)

    root_pos_raw, root_quat_raw, joint_pos_raw, joint_names = _make_pose_frames(model, shoe_r)
    n_f = 12
    root_pos = np.repeat(root_pos_raw[1:2], n_f, axis=0)
    root_quat = np.repeat(root_quat_raw[1:2], n_f, axis=0)
    joint_pos = np.repeat(joint_pos_raw[1:2], n_f, axis=0)
    clip_fr3 = tmp_path / "FR3_1.npz"
    clip_dev3 = tmp_path / "Dev3_1.npz"
    for p in (clip_fr3, clip_dev3):
        np.savez(p, fps=np.array(100.0), root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos, joint_names=joint_names)
    clip_list = tmp_path / "clips.txt"
    clip_list.write_text(f"{clip_fr3}\n{clip_dev3}\n", encoding="utf-8")

    task = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP"
    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, muscle_obs=False)
    cfg.scene.num_envs = 2
    cfg.auto_reset = False
    cfg.episode_length_s = 1e9
    cfg.terminations.pop("time_out", None)
    cfg.rewards["mimic_qpos"].params["q_tol_rad"] = math.radians(4.0)
    cmd_cfg = cfg.commands["motion"]
    cmd_cfg.motion_file = str(clip_list)
    cmd_cfg.sampling_mode = "start"
    cmd_cfg.compile = False
    cmd_cfg.compliant_tendons = True
    cmd_cfg.shoes.shoes = (
        ShoeProfileCfg(
            name="FR3", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-23.75, left_toe_rest_deg=-23.75,
            human_mtp_stiffness_nm_rad=15.0,
            right_shoe_bending_stiffness_nm_rad=6.7, left_shoe_bending_stiffness_nm_rad=6.7,
        ),
        ShoeProfileCfg(
            name="Dev3", right_artifact=str(shoe_r), left_artifact=str(shoe_l),
            right_plantar_mesh=str(mesh_r), left_plantar_mesh=str(mesh_l),
            right_toe_rest_deg=-19.25, left_toe_rest_deg=-19.25,
            human_mtp_stiffness_nm_rad=15.0,
            right_shoe_bending_stiffness_nm_rad=10.3, left_shoe_bending_stiffness_nm_rad=10.3,
        ),
    )

    rl_cfg = load_rl_cfg(task)
    rl_cfg.impedance_action = True
    rl_cfg.impedance_tau_act = 0.02

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
    runner = load_runner_cls(task)(env, asdict(rl_cfg), device="cuda:0")
    try:
        with pytest.raises(ValueError, match="record_ankle_control=True requires"):
            evaluate(env, runner, record=None, record_ankle_control=True)

        npz_off = tmp_path / "off.npz"
        npz_ank_g = tmp_path / "ank_graph.npz"
        npz_ank_e = tmp_path / "ank_eager.npz"
        npz_both_g = tmp_path / "both_graph.npz"

        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_off = evaluate(env, runner, record=str(npz_off), use_graph=True, record_ankle_control=False)
        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_ank_g = evaluate(env, runner, record=str(npz_ank_g), use_graph=True, record_ankle_control=True)
        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_ank_e = evaluate(env, runner, record=str(npz_ank_e), use_graph=False, record_ankle_control=True)
        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_both_g = evaluate(
            env, runner, record=str(npz_both_g), use_graph=True, record_biomechanics=True, record_ankle_control=True
        )

        # Trace-off vs trace-on & graphed vs eager scalar parity.
        assert res_off["n_failed"] == res_ank_g["n_failed"] == res_ank_e["n_failed"] == res_both_g["n_failed"] == 0
        assert res_off["norm_return"] == pytest.approx(res_ank_g["norm_return"], abs=1e-4)
        assert res_off["joint_rmse_deg"] == pytest.approx(res_ank_g["joint_rmse_deg"], abs=1e-3)
        assert res_ank_g["norm_return"] == pytest.approx(res_ank_e["norm_return"], abs=1e-4)
        assert res_ank_g["norm_return"] == pytest.approx(res_both_g["norm_return"], abs=1e-4)

        with (
            np.load(npz_off, allow_pickle=True) as d_off,
            np.load(npz_ank_g, allow_pickle=True) as d_g,
            np.load(npz_ank_e, allow_pickle=True) as d_e,
            np.load(npz_both_g, allow_pickle=True) as d_b,
        ):
            assert "ank_q_eq_rad" not in d_off.files
            assert bool(d_g["ank_has_impedance"]) is True
            assert float(d_g["ank_corridor_tol_rad"]) == pytest.approx(math.radians(4.0), abs=1e-9)
            assert str(d_g["ank_corridor_tol_source"]) == "env_reward"

            np.testing.assert_allclose(d_off["qpos"], d_g["qpos"], atol=1e-3)
            np.testing.assert_allclose(d_off["act"], d_g["act"], atol=1e-3)
            np.testing.assert_allclose(d_off["sim_grf_z_n"], d_g["sim_grf_z_n"], atol=1.0)

            alive = d_g["alive"]
            for key, atol in (
                ("ank_q_ref_rad", 1e-6),
                ("ank_q_sim_rad", 1e-3),
                ("ank_qd_sim_rad_s", 5e-2),
                ("ank_q_eq_rad", 5e-3),
                ("ank_delta_q_rad", 5e-3),
                ("ank_kp_nm_rad", 0.5),
                ("ank_kd_nms_rad", 0.2),
                ("ank_tau_des_nm", 0.5),
                ("ank_tau_muscle_nm", 0.2),
                ("ank_tau_passive_nm", 0.2),
                ("ank_ext_moment_nm", 0.5),
                ("ank_grf_xyz_n", 0.5),
                ("ank_power_net_w", 0.5),
                ("ank_corridor_excess_rad", 1e-3),
            ):
                np.testing.assert_allclose(d_g[key][alive], d_e[key][alive], atol=atol, rtol=2e-2)
            np.testing.assert_array_equal(d_g["ank_kd_cap_hit"][alive], d_e["ank_kd_cap_hit"][alive])

            # Exact algebraic identities on synchronized ankle control trace.
            tol = float(d_g["ank_corridor_tol_rad"])
            q_err = d_g["ank_q_sim_rad"][alive] - d_g["ank_q_ref_rad"][alive]
            np.testing.assert_allclose(d_g["ank_q_err_rad"][alive], q_err, atol=1e-6)
            np.testing.assert_allclose(d_g["ank_corridor_excess_rad"][alive], np.maximum(np.abs(q_err) - tol, 0.0), atol=1e-6)
            np.testing.assert_array_equal(d_g["ank_in_corridor"][alive], np.abs(q_err) <= tol)
            np.testing.assert_allclose(
                d_g["ank_tau_des_nm"][alive],
                d_g["ank_tau_des_stiff_nm"][alive] + d_g["ank_tau_des_damp_nm"][alive],
                atol=1e-4,
            )
            np.testing.assert_allclose(
                d_g["ank_tau_des_stiff_nm"][alive],
                d_g["ank_kp_nm_rad"][alive] * (d_g["ank_q_eq_rad"][alive] - d_g["ank_q_mid_rad"][alive]),
                atol=1e-3,
            )
            dt_step = float(d_g["ank_step_dt"])
            np.testing.assert_allclose(
                d_g["ank_work_pos_j"][alive] + d_g["ank_work_neg_j"][alive],
                d_g["ank_power_net_w"][alive] * dt_step,
                atol=1e-5,
            )

            # When both record_biomechanics=True and record_ankle_control=True, ank_* matches bio_* ankle slice identically!
            al_b = d_b["alive"]
            np.testing.assert_allclose(d_b["ank_tau_net_nm"][al_b], d_b["bio_tau_net_nm"][al_b][..., 2], atol=1e-6)
            np.testing.assert_allclose(d_b["ank_tau_muscle_nm"][al_b], d_b["bio_tau_muscle_nm"][al_b][..., 2], atol=1e-6)
            np.testing.assert_allclose(d_b["ank_ext_moment_nm"][al_b], d_b["bio_ext_ankle_moment_full_nm"][al_b], atol=1e-6)
            np.testing.assert_allclose(d_b["ank_grf_xyz_n"][al_b], d_b["bio_grf_xyz_n"][al_b], atol=1e-6)
            np.testing.assert_allclose(d_b["ank_power_net_w"][al_b], d_b["bio_power_net_w"][al_b][..., 2], atol=1e-6)
    finally:
        env.close()

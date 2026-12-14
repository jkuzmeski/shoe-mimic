"""Focused unit, hand-integrated stride, inverse-dynamics, and trace-parity tests for v44.1."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_v44_1_work as audit
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
from muscle_supermimic.tasks.tracking.scripts.evaluate import (
    BIO_COP_MIN_FZ_N,
    BIO_JOINT_NAMES,
    _torch_tendon_energy,
    verify_inverse_dynamics_balance,
)


def test_hand_integrated_stride_identities_and_sample_rate():
    """Exact closed-form hand-integrated stride verifying pos+neg=net, stance thirds additivity, and rate invariance."""
    # Continuous piecewise-linear power P(t) [W/kg] over T_stride = 0.72 s, stance = [0.0, 0.24 s]:
    #   [0.00, 0.08]: 0 -> -6 W/kg   => exact area = -0.24 J/kg (100% negative, stance_t1)
    #   [0.08, 0.16]: -6 -> +6 W/kg  => zero at 0.12 s => neg = -0.12 J/kg, pos = +0.12 J/kg (stance_t2)
    #   [0.16, 0.24]: +6 -> 0 W/kg   => exact area = +0.24 J/kg (100% positive, stance_t3)
    #   [0.24, 0.72]: 0 -> +2 -> 0   => swing peak +2 at 0.48 s => exact area = +0.48 J/kg (positive)
    def p_exact(t: np.ndarray) -> np.ndarray:
        out = np.zeros_like(t, dtype=np.float64)
        m1 = (t >= 0.0) & (t <= 0.08)
        m2 = (t > 0.08) & (t <= 0.16)
        m3 = (t > 0.16) & (t <= 0.24)
        m4 = (t > 0.24) & (t <= 0.48)
        m5 = (t > 0.48) & (t <= 0.72)
        out[m1] = -75.0 * t[m1]
        out[m2] = -6.0 + 150.0 * (t[m2] - 0.08)
        out[m3] = 6.0 - 75.0 * (t[m3] - 0.16)
        out[m4] = (2.0 / 0.24) * (t[m4] - 0.24)
        out[m5] = 2.0 - (2.0 / 0.24) * (t[m5] - 0.48)
        return out

    # Check exact agreement across 100 Hz, 200 Hz, and 400 Hz (knots 0.08, 0.16, 0.24, 0.48, 0.72 are exact grid points).
    for fps in (100.0, 200.0, 400.0):
        dt = 1.0 / fps
        n = int(round(0.72 * fps)) + 1
        t = np.arange(n, dtype=np.float64) * dt
        p = p_exact(t)
        st_end = int(round(0.24 * fps)) + 1  # inclusive of t = 0.24 s

        wins = audit.integrate_stride_windows(p, dt, st_end)
        # Exact hand-integrated values:
        assert wins["stance_t1"] == pytest.approx((0.0, -0.24, -0.24), abs=1e-12)
        assert wins["stance_t2"] == pytest.approx((0.12, -0.12, 0.0), abs=1e-12)
        assert wins["stance_t3"] == pytest.approx((0.24, 0.0, 0.24), abs=1e-12)
        assert wins["stance"] == pytest.approx((0.36, -0.36, 0.0), abs=1e-12)
        assert wins["whole"] == pytest.approx((0.84, -0.36, 0.48), abs=1e-12)

        # Identities: positive + negative == net AND t1 + t2 + t3 == stance.
        for wname, (wp, wn, wnet) in wins.items():
            assert wp >= 0.0
            assert wn <= 0.0
            assert wp + wn == pytest.approx(wnet, abs=1e-12), wname
        for idx in (0, 1, 2):
            third_sum = wins["stance_t1"][idx] + wins["stance_t2"][idx] + wins["stance_t3"][idx]
            assert third_sum == pytest.approx(wins["stance"][idx], abs=1e-12)

    # Zero-crossing strictly between samples (odd grid spacing where root is not a sample point).
    p_cross = np.array([-2.0, +6.0], dtype=np.float64)
    wp, wn, wnet = audit.integrate_power_realtime(p_cross, dt=0.04)
    # Root at frac = 2/8 = 0.25 => t_z = 0.01 s: neg = 0.5*(-2)*0.01 = -0.01, pos = 0.5*(+6)*0.03 = +0.09, net = +0.08.
    assert wp == pytest.approx(0.09, abs=1e-12)
    assert wn == pytest.approx(-0.01, abs=1e-12)
    assert wp + wn == pytest.approx(wnet, abs=1e-12)
    assert wnet == pytest.approx(0.5 * (-2.0 + 6.0) * 0.04, abs=1e-12)


def test_sum_step_work_windows_additivity():
    """Per-step substep-integrated work summation preserves pos+neg=net and t1+t2+t3=stance even when st_end % 3 != 0."""
    rng = np.random.default_rng(7)
    wp = rng.uniform(0.0, 0.05, size=73)
    wn = -rng.uniform(0.0, 0.04, size=73)
    wins = audit.sum_step_work_windows(wp, wn, stance_end=25)
    for wp_v, wn_v, wnet_v in wins.values():
        assert wp_v >= 0.0
        assert wn_v <= 0.0
        assert wp_v + wn_v == pytest.approx(wnet_v, abs=1e-12)
    for i in (0, 1, 2):
        assert (wins["stance_t1"][i] + wins["stance_t2"][i] + wins["stance_t3"][i]) == pytest.approx(
            wins["stance"][i], abs=1e-12
        )


def test_coupled_knee_inverse_dynamics_balance():
    """Equivalent internal net moment accounting for coupled knee coords matches MuJoCo inverse dynamics to <1e-9 Nm."""
    m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    info = ModelInfo(m)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    rng = np.random.default_rng(123)

    q_indep = np.zeros(len(info.indep_ids))
    qd_indep = np.zeros(len(info.indep_ids))
    for suf, sgn in (("r", 1.0), ("l", -1.0)):
        q_indep[info.indep_names.index(f"hip_flexion_{suf}")] = 0.35 * sgn
        q_indep[info.indep_names.index(f"knee_angle_{suf}")] = 0.65
        q_indep[info.indep_names.index(f"ankle_angle_{suf}")] = 0.12 * sgn
        q_indep[info.indep_names.index(f"mtp_angle_{suf}")] = -0.30
        qd_indep[info.indep_names.index(f"hip_flexion_{suf}")] = -1.2
        qd_indep[info.indep_names.index(f"knee_angle_{suf}")] = 2.4
        qd_indep[info.indep_names.index(f"ankle_angle_{suf}")] = -1.8
        qd_indep[info.indep_names.index(f"mtp_angle_{suf}")] = -0.8

    fq, fqd = info.full_joint_pos(q_indep, qd_indep)
    d.qpos[7:] = fq
    d.qvel[6:] = fqd
    d.act[:] = rng.uniform(0.05, 0.6, size=m.na)
    d.ctrl[:] = d.act[:]
    calcn_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{s}") for s in ("r", "l")]
    xfrc = np.array(
        [[140.0, -25.0, 1550.0, 10.0, -75.0, 4.0], [-40.0, 15.0, 400.0, -3.0, 12.0, -2.0]],
        dtype=np.float64,
    )
    for si, bid in enumerate(calcn_ids):
        d.xfrc_applied[bid] = xfrc[si]
    mujoco.mj_forward(m, d)

    # Compute projected equivalent internal net moment G^T (qfrc_passive + qfrc_actuator + qfrc_applied + qfrc_constraint).
    qfrc_int = d.qfrc_passive + d.qfrc_actuator + d.qfrc_applied + d.qfrc_constraint
    tau_net = np.zeros((2, 4), dtype=np.float64)
    knee_jids = [m.joint(f"knee_angle_{s}").id for s in ("r", "l")]
    for si, suf in enumerate(("r", "l")):
        for ji, jbase in enumerate(BIO_JOINT_NAMES):
            v = m.jnt_dofadr[m.joint(f"{jbase}_{suf}").id]
            tau_net[si, ji] = qfrc_int[v]
        dq = d.qpos[m.jnt_qposadr[knee_jids[si]]] - info.qpos0[m.jnt_qposadr[knee_jids[si]]]
        for j1, (j2, c) in info.coupled.items():
            if j2 == knee_jids[si]:
                g_c = c[1] + dq * (2.0 * c[2] + dq * (3.0 * c[3] + dq * 4.0 * c[4]))
                tau_net[si, 1] += g_c * qfrc_int[m.jnt_dofadr[j1]]

    # Sanity check: naive unprojected knee actuator torque is off by >10 Nm!
    raw_knee_r = d.qfrc_actuator[m.jnt_dofadr[knee_jids[0]]]
    assert abs(raw_knee_r - tau_net[0, 1]) > 5.0

    bal = verify_inverse_dynamics_balance(m, d.qpos, d.qvel, d.qacc, xfrc, tau_net)
    assert float(np.max(np.abs(bal["residual_nm"]))) < 1e-9


def test_synchronous_substep_tendon_energy_balance_and_no_mean_product_bias():
    """Synchronous substep integration obeys elastic energy balance and avoids step-mean multiplication bias."""
    f_max = torch.tensor([4000.0], dtype=torch.float64)
    l_t_slack = torch.tensor([0.28], dtype=torch.float64)
    eps0, beta = 0.049, 0.20
    ln_inv_beta = math.log1p(1.0 / beta)

    # 1. Verify exact analytical derivative dU/dl_t == F_T(l_t) via autograd across slack, toe, and capped regimes.
    l_test = torch.linspace(0.275, 0.305, 200, dtype=torch.float64, requires_grad=True)
    eps = ((l_test - l_t_slack) / l_t_slack).clamp(min=0.0)
    arg = ((eps / eps0) * ln_inv_beta).clamp(max=3.5)
    f_exact = torch.where(eps > 0.0, f_max * (beta * (torch.exp(arg) - 1.0)).clamp(max=2.5), 0.0)
    u_val = _torch_tendon_energy(l_test, l_t_slack, f_max, eps0, beta, ln_inv_beta)
    (du_dl,) = torch.autograd.grad(u_val.sum(), l_test)
    torch.testing.assert_close(du_dl, f_exact, atol=1e-9, rtol=1e-9)

    # 2. Closed cyclic stretch-recoil at 0.5 ms physics substep: store - return == U(end) - U(start) == 0.
    n_sub = 1400
    phase = torch.linspace(0.0, 2.0 * math.pi, n_sub, dtype=torch.float64)
    l_cyc = 0.280 + 0.012 * torch.sin(phase).clamp(min=0.0) ** 2
    eps_c = ((l_cyc - l_t_slack) / l_t_slack).clamp(min=0.0)
    f_cyc = torch.where(eps_c > 0.0, f_max * (beta * (torch.exp(((eps_c / eps0) * ln_inv_beta).clamp(max=3.5)) - 1.0)).clamp(max=2.5), 0.0)
    dw = 0.5 * (f_cyc[:-1] + f_cyc[1:]) * (l_cyc[1:] - l_cyc[:-1])
    store = float(dw.clamp(min=0.0).sum())
    ret = float((-dw).clamp(min=0.0).sum())
    u_c = _torch_tendon_energy(l_cyc, l_t_slack, f_max, eps0, beta, ln_inv_beta)
    assert store > 10.0
    assert ret > 10.0
    assert abs((store - ret) - float(u_c[-1] - u_c[0])) < 1e-4

    # 3. Synchronous substep fiber product != naive step-mean product when F and v vary within a control step.
    dt = 0.0005
    t_sub = np.arange(10) * dt
    f_sub = 1000.0 + 800.0 * np.sin(2.0 * np.pi * t_sub / 0.005)
    v_sub = -0.20 * np.sin(2.0 * np.pi * t_sub / 0.005)  # shortening in phase with high force -> positive work
    w_sync = float(np.sum(-f_sub * v_sub * dt))
    w_naive = float(-np.mean(f_sub) * np.mean(v_sub) * (10 * dt))
    assert w_sync > 0.35
    assert abs(w_naive) < 1e-9
    assert abs(w_sync - w_naive) > 0.35


def test_audit_muscle_group_partition():
    """All 7 Codex muscle groups are disjoint and map canonical MS-Human-700 actuator names cleanly."""
    expected = {
        "soleus_r": "soleus",
        "soleus_l": "soleus",
        "gasmed_r": "gasmed",
        "gaslat_l": "gaslat",
        "tibpost_r": "other_plantarflexors",
        "fdl_l": "other_plantarflexors",
        "fhl_r": "other_plantarflexors",
        "perlong_r": "other_plantarflexors",
        "perbrev_l": "other_plantarflexors",
        "tibant_r": "dorsiflexors",
        "edl_l": "dorsiflexors",
        "ehl_r": "dorsiflexors",
        "vaslat_r": "quadriceps",
        "vasmed_l": "quadriceps",
        "vasint_r": "quadriceps",
        "recfem_l": "quadriceps",
        "bflh_r": "hamstrings",
        "bfsh_l": "hamstrings",
        "semimem_r": "hamstrings",
        "semiten_l": "hamstrings",
        "glmax1_r": "other",
    }
    for mname, grp in expected.items():
        assert audit.audit_muscle_group(mname) == grp


def _write_synthetic_v3d_trial(
    v3d_dir: Path,
    clip_path: Path,
    *,
    n_strides: int,
    stride_len: int = 140,
    offset_k: int = 100,
    ankle_moment_scale: float = 1.0,
    corrupt_stride_idx: dict[tuple[int, int], str] | None = None,
) -> None:
    """Create matched synthetic Visual3D exports and calibrated NPZ clip with known kinematics/kinetics."""
    v3d_dir.mkdir(parents=True, exist_ok=True)
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 200.0
    dt = 1.0 / fps
    n_clip = (n_strides + 1) * stride_len + 40
    n_v3d = offset_k + n_clip + 60
    corrupt = corrupt_stride_idx or {}

    t_v = np.arange(n_v3d, dtype=np.float64) * dt
    # Right and left vertical GRFs shifted by half a stride.
    fz_r_v = np.zeros(n_v3d, dtype=np.float64)
    fz_l_v = np.zeros(n_v3d, dtype=np.float64)
    stance_len = int(round(0.35 * stride_len))
    st_wave = 1600.0 * np.sin(np.linspace(0.0, np.pi, stance_len))

    for s in range(n_strides + 1):
        i0_r = offset_k + 20 + s * stride_len
        i0_l = i0_r + stride_len // 2
        if i0_r + stance_len < n_v3d:
            fz_r_v[i0_r : i0_r + stance_len] = st_wave
        if i0_l + stance_len < n_v3d:
            fz_l_v[i0_l : i0_l + stance_len] = st_wave

    fp1_z = fz_r_v + fz_l_v
    fz_clip = np.column_stack([fz_r_v[offset_k : offset_k + n_clip], fz_l_v[offset_k : offset_k + n_clip]]).astype(np.float32)

    # Joint kinematics & moments: smooth sinusoids so power == d(ang)/dt * (mom * sign) identically!
    omega_freq = 2.0 * np.pi / (stride_len * dt)
    j_cols: list[tuple[str, str, np.ndarray]] = []
    for side_i, sp in enumerate(("R", "L")):
        ph = omega_freq * t_v + side_i * np.pi
        for jname, jb, amp_deg, amp_mom in (
            ("hip_flexion", "Hip", 25.0, 1.4),
            ("knee_angle", "Knee", 35.0, 2.0),
            ("ankle_angle", "Ankle", 18.0, 1.8 * ankle_moment_scale),
        ):
            ang_deg = amp_deg * np.sin(ph)
            ang_dot = np.gradient(np.deg2rad(ang_deg), dt)
            # Signed internal moment matching omega so positive & negative work are both nonzero.
            tau_signed = amp_mom * (0.6 * np.cos(ph) + 0.4 * np.sin(ph))
            v3d_mom_x = tau_signed * audit.V3D_MOMENT_SIGN[jname]
            v3d_pow_x = ang_dot * tau_signed

            # Apply requested stride corruptions for filter testing.
            for (c_side, c_idx), mode in corrupt.items():
                if c_side != side_i:
                    continue
                x0 = offset_k + 20 + side_i * (stride_len // 2) + c_idx * stride_len
                sl = slice(x0, x0 + stride_len)
                if mode == "moment_gt_5" and jname == "knee_angle":
                    v3d_mom_x[sl] = 6.5
                elif mode == "bad_power_corr" and jname == "ankle_angle":
                    v3d_pow_x[sl] = -v3d_pow_x[sl]
                elif mode == "nan" and jname == "hip_flexion":
                    v3d_mom_x[x0 + 5] = np.nan

            for sig, arr in (
                (f"{sp}{jb}Angle", ang_deg),
                (f"{sp}{jb}MomentNorm", v3d_mom_x),
                (f"{sp}{jb}Power", v3d_pow_x * 70.0),
                (f"{sp}{jb}PowerNorm", v3d_pow_x),
            ):
                j_cols.append((sig, "X", arr))
                j_cols.append((sig, "Y", np.zeros(n_v3d)))
                j_cols.append((sig, "Z", np.zeros(n_v3d)))

    # Apply force RMS corruption on clip GRF if requested.
    for (c_side, c_idx), mode in corrupt.items():
        if mode == "force_rms":
            x0 = 20 + c_idx * stride_len
            fz_clip[x0 : x0 + stance_len, c_side] += 250.0

    # Write Visual3D joint_xyz.txt and ground_reaction_force_xyz.txt.
    def _write_v3d_txt(path: Path, cols: list[tuple[str, str, np.ndarray]]) -> None:
        n_rows = len(cols[0][2])
        hdr0 = "\t".join(["", *(["synthetic.c3d"] * len(cols))])
        hdr1 = "\t".join(["", *[c[0] for c in cols]])
        hdr2 = "\t".join(["", *(["LINK_MODEL_BASED"] * len(cols))])
        hdr3 = "\t".join(["", *(["ORIGINAL"] * len(cols))])
        hdr4 = "\t".join(["ITEM", *[c[1] for c in cols]])
        mat = np.column_stack([np.arange(1, n_rows + 1, dtype=np.float64), *[c[2] for c in cols]])
        with path.open("w", encoding="utf-8") as fh:
            fh.write("\n".join((hdr0, hdr1, hdr2, hdr3, hdr4)) + "\n")
            np.savetxt(fh, mat, delimiter="\t", fmt="%.6f")

    _write_v3d_txt(v3d_dir / "joint_xyz.txt", j_cols)
    g_cols = [
        ("QC_RASSIGNED_FORCE", "X", np.zeros(n_v3d)),
        ("QC_RASSIGNED_FORCE", "Y", np.zeros(n_v3d)),
        ("QC_RASSIGNED_FORCE", "Z", fz_r_v),
        ("QC_LASSIGNED_FORCE", "X", np.zeros(n_v3d)),
        ("QC_LASSIGNED_FORCE", "Y", np.zeros(n_v3d)),
        ("QC_LASSIGNED_FORCE", "Z", fz_l_v),
        ("FP1", "X", np.zeros(n_v3d)),
        ("FP1", "Y", np.zeros(n_v3d)),
        ("FP1", "Z", fp1_z),
    ]
    _write_v3d_txt(v3d_dir / "ground_reaction_force_xyz.txt", g_cols)

    cop_xy = np.zeros((n_clip, 2, 2), dtype=np.float32)
    cop_xy[:, :, 0] = 0.08
    cop_valid = fz_clip >= 50.0
    np.savez_compressed(
        clip_path,
        fps=np.array(fps),
        grf_z_n=fz_clip,
        grf_z_valid=np.ones_like(fz_clip, dtype=bool),
        cop_xy_m=cop_xy,
        cop_valid=cop_valid,
    )


def test_human_v3d_pipeline_filters_signs_unavailability_and_errors(tmp_path):
    """End-to-end human V3D validation: alignment, knee sign, pilot filters, <3 unavailable, LOTO, and sim-human error."""
    v3d_root = tmp_path / "v3d"
    repo_root = tmp_path / "repo"
    sdir = repo_root / "data" / "subjects" / "S01"

    # Build 3 held-out clips mimicking F11's layout: FR3_2 (left side has <3 valid strides!), Dev3_1, Dev3_2.
    fr3_2 = sdir / "calibrated_v42" / "FR3" / "held-out" / "00p5s_05p0s" / "FR3_2.npz"
    dev3_1 = sdir / "calibrated_v42" / "Dev3" / "held-out" / "00p5s_05p0s" / "Dev3_1.npz"
    dev3_2 = sdir / "calibrated_v42" / "Dev3" / "held-out" / "00p5s_05p0s" / "Dev3_2.npz"

    # FR3_2: 5 strides total; corrupt 3 left strides so left retains 2 (<3 -> unavailable!), right has 4 (>=3 -> ok).
    _write_synthetic_v3d_trial(
        v3d_root / "S01" / "FR3_metabolic2",
        fr3_2,
        n_strides=5,
        offset_k=103,
        ankle_moment_scale=1.20,
        corrupt_stride_idx={
            (0, 0): "force_rms",
            (1, 0): "moment_gt_5",
            (1, 1): "bad_power_corr",
            (1, 2): "nan",
        },
    )
    _write_synthetic_v3d_trial(v3d_root / "S01" / "dev_metabolic1", dev3_1, n_strides=5, offset_k=97, ankle_moment_scale=1.00)
    _write_synthetic_v3d_trial(v3d_root / "S01" / "Dev_metabolic2", dev3_2, n_strides=5, offset_k=100, ankle_moment_scale=0.90)

    (sdir / "multi-held-out-v42.txt").write_text(f"{fr3_2}\n{dev3_1}\n{dev3_2}\n", encoding="utf-8")

    # Run audit (human only first) and check every filter, unavailability, LOTO, and Dev3 - FR3 sign!
    out_dir = tmp_path / "out"
    res = audit.run_audit(
        subject="S01",
        repo_root=repo_root,
        v3d_root=v3d_root,
        out_dir=out_dir,
        splits=("held-out",),
        thresholds_n=(100.0, 200.0),
        verify_id=False,
        compute_metabolics=False,
    )
    manifest = res["manifest"]
    ho_m = {e["trial"]: e for e in manifest["human"]["held-out"]}
    assert ho_m["FR3_2"]["sample_offset_k"] == 103
    assert ho_m["Dev3_1"]["sample_offset_k"] == 97
    assert ho_m["Dev3_2"]["sample_offset_k"] == 100
    assert ho_m["FR3_2"]["align_corr_total"] > 0.99
    assert ho_m["Dev3_1"]["align_corr_total"] > 0.999
    assert ho_m["Dev3_2"]["align_corr_total"] > 0.999
    assert ho_m["FR3_2"]["n_accepted_right"] == 4
    assert ho_m["FR3_2"]["n_accepted_left"] == 2  # < 3 -> must be marked unavailable!

    # Check rejection reasons recorded cleanly.
    rej_text = (out_dir / "rejection_table.csv").read_text(encoding="utf-8")
    for expected_tag in ("force_rms_gt_50N", "moment_gt_5Nm_kg", "power_corr_lt_0.85", "nonfinite_joint_signal"):
        assert expected_tag in rej_text

    # Check per-trial & summary rows: right side ok (negative ankle delta since Dev3 < FR3), left side unavailable!
    summary_rows = res["summary"]["checkpoint_summary"]
    right_100 = [r for r in summary_rows if r["side"] == "right" and r["threshold_n"] == 100.0][0]
    left_100 = [r for r in summary_rows if r["side"] == "left" and r["threshold_n"] == 100.0][0]
    assert right_100["available"] is True
    assert right_100["dev3_trials"] == "Dev3_1|Dev3_2"
    assert right_100["fr3_trials"] == "FR3_2"
    assert right_100["ankle_angle_whole_pos_j_kg__delta"] < -0.05  # FR3 has higher ankle work than Dev3
    assert left_100["available"] is False
    assert left_100["status"] == "unavailable"

    # LOTO sensitivity must test dropping Dev3_1 and Dev3_2 separately against FR3_2.
    loto = [r for r in res["summary"]["trial_sensitivity_loto"] if r["side"] == "right" and r["threshold_n"] == 100.0]
    assert {r["dropped_trial"] for r in loto} == {"Dev3_1", "Dev3_2"}

    # Check error = (Dev3 - FR3)_sim - (Dev3 - FR3)_human calculation using synthetic trial rows.
    hum_trials = [
        {"source": "human", "split": "held-out", "checkpoint": "human", "shoe": "FR3", "trial": "FR3_2", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.60},
        {"source": "human", "split": "held-out", "checkpoint": "human", "shoe": "Dev3", "trial": "Dev3_1", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.50},
        {"source": "human", "split": "held-out", "checkpoint": "human", "shoe": "Dev3", "trial": "Dev3_2", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.46},
        {"source": "sim", "split": "held-out", "checkpoint": "model_007500", "shoe": "FR3", "trial": "FR3_2", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.55, "grp_soleus_tendon_store_j_kg": 0.25, "mtp_angle_sim_only_whole_neg_j_kg": -0.08},
        {"source": "sim", "split": "held-out", "checkpoint": "model_007500", "shoe": "Dev3", "trial": "Dev3_1", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.57, "grp_soleus_tendon_store_j_kg": 0.21, "mtp_angle_sim_only_whole_neg_j_kg": -0.10},
        {"source": "sim", "split": "held-out", "checkpoint": "model_008000", "shoe": "FR3", "trial": "FR3_2", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.54, "grp_soleus_tendon_store_j_kg": 0.24, "mtp_angle_sim_only_whole_neg_j_kg": -0.07},
        {"source": "sim", "split": "held-out", "checkpoint": "model_008000", "shoe": "Dev3", "trial": "Dev3_1", "side": "right", "threshold_n": 100.0, "available": True, "n_candidates": 5, "n_strides": 5, "ankle_angle_whole_pos_j_kg": 0.54, "grp_soleus_tendon_store_j_kg": 0.22, "mtp_angle_sim_only_whole_neg_j_kg": -0.09},
    ]
    c_rows, _ = audit.compute_shoe_contrasts_and_errors(hum_trials)
    by_ck = {r["checkpoint"]: r for r in c_rows}
    # Human delta = mean(0.50, 0.46) - 0.60 = -0.12.
    assert by_ck["human"]["ankle_angle_whole_pos_j_kg__delta"] == pytest.approx(-0.12, abs=1e-12)
    # model_007500 sim delta = +0.02 -> error = +0.02 - (-0.12) = +0.14.
    assert by_ck["model_007500"]["ankle_angle_whole_pos_j_kg__error"] == pytest.approx(+0.14, abs=1e-12)
    # Sim-only keys (tendon & MTP) must survive when human rows appear first!
    assert by_ck["model_007500"]["grp_soleus_tendon_store_j_kg__delta"] == pytest.approx(-0.04, abs=1e-12)
    assert by_ck["model_007500"]["mtp_angle_sim_only_whole_neg_j_kg__delta"] == pytest.approx(-0.02, abs=1e-12)
    # model_008000 sim delta = 0.00 -> error = 0.00 - (-0.12) = +0.12.
    assert by_ck["model_008000"]["ankle_angle_whole_pos_j_kg__error"] == pytest.approx(+0.12, abs=1e-12)
    # Multi-checkpoint mean error = +0.13, std = 0.01.
    assert by_ck["checkpoint_mean"]["ankle_angle_whole_pos_j_kg__error"] == pytest.approx(+0.13, abs=1e-12)
    assert by_ck["checkpoint_std"]["ankle_angle_whole_pos_j_kg__error"] == pytest.approx(0.01, abs=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MuJoCo-Warp evaluate.py parity test")
def test_evaluate_biomechanics_trace_parity_graphed_vs_eager_and_id_balance(tmp_path):
    """Verify trace-on vs trace-off parity, graphed vs eager parity, ID balance, CoP, and substep tendon balance."""
    from dataclasses import asdict
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from test_passive_mtp_reset import _make_pose_frames, _write_synthetic_plantar_mesh, _write_synthetic_shoe

    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeProfileCfg
    from muscle_supermimic.tasks.tracking.scripts.evaluate import evaluate

    model = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
    shoe_r = _write_synthetic_shoe(tmp_path / "shoe_r.json", "r")
    shoe_l = _write_synthetic_shoe(tmp_path / "shoe_l.json", "l")
    mesh_r = _write_synthetic_plantar_mesh(tmp_path / "plantar_r.npz", shoe_r, "r", model)
    mesh_l = _write_synthetic_plantar_mesh(tmp_path / "plantar_l.npz", shoe_l, "l", model)

    root_pos_raw, root_quat_raw, joint_pos_raw, joint_names = _make_pose_frames(model, shoe_r)
    # Build a smooth 12-frame flat-stance standing clip (frame 1 = sole 4 mm in midsole) so contact is active and clean.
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

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cuda:0")
    try:
        # 1. Trace-off vs trace-on parity (graphed path) and graphed vs eager parity.
        npz_off = tmp_path / "off.npz"
        npz_on_graph = tmp_path / "on_graph.npz"
        npz_on_eager = tmp_path / "on_eager.npz"

        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_off = evaluate(env, runner, record=str(npz_off), use_graph=True, record_biomechanics=False)
        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_on_g = evaluate(env, runner, record=str(npz_on_graph), use_graph=True, record_biomechanics=True)
        env.unwrapped.sim.data.qacc_warmstart.zero_()
        res_on_e = evaluate(env, runner, record=str(npz_on_eager), use_graph=False, record_biomechanics=True)

        assert res_off["n_failed"] == res_on_g["n_failed"] == res_on_e["n_failed"] == 0
        assert res_off["norm_return"] == pytest.approx(res_on_g["norm_return"], abs=1e-4)
        assert res_off["joint_rmse_deg"] == pytest.approx(res_on_g["joint_rmse_deg"], abs=1e-3)
        assert res_off["body_vel_mps"] == pytest.approx(res_on_g["body_vel_mps"], abs=1e-3)
        assert res_on_g["norm_return"] == pytest.approx(res_on_e["norm_return"], abs=1e-4)

        with np.load(npz_off, allow_pickle=True) as d_off, np.load(npz_on_graph, allow_pickle=True) as d_g, np.load(npz_on_eager, allow_pickle=True) as d_e:
            assert "bio_tau_net_nm" not in d_off.files
            assert "bio_tau_net_nm" in d_g.files
            assert "bio_tau_net_nm" in d_e.files
            # Tolerance covers GPU float32 atomic_add non-determinism across runs (~2e-4 rad).
            np.testing.assert_allclose(d_off["qpos"], d_g["qpos"], atol=1e-3)
            np.testing.assert_allclose(d_off["act"], d_g["act"], atol=1e-3)
            np.testing.assert_allclose(d_off["sim_grf_z_n"], d_g["sim_grf_z_n"], atol=1.0)

            # Graphed vs eager biomechanics trace parity on alive steps.
            alive_g = d_g["bio_step_valid"]
            for key, atol in (
                ("bio_tau_net_nm", 0.2),
                ("bio_tau_muscle_nm", 0.2),
                ("bio_work_pos_j", 1e-2),
                ("bio_work_neg_j", 1e-2),
                ("bio_grf_xyz_n", 0.5),
                ("bio_fiber_work_pos_j", 1e-2),
                ("bio_tendon_store_j", 1e-2),
                ("bio_tendon_return_j", 1e-2),
            ):
                np.testing.assert_allclose(d_g[key][alive_g], d_e[key][alive_g], atol=atol, rtol=1e-2)

            # Verify work sign & pos+neg == net identity against substep power.
            dt_step = float(d_g["bio_step_dt"])
            wp = d_g["bio_work_pos_j"][alive_g]
            wn = d_g["bio_work_neg_j"][alive_g]
            p_net = d_g["bio_power_net_w"][alive_g]
            assert np.all(wp >= -1e-9)
            assert np.all(wn <= 1e-9)
            np.testing.assert_allclose(wp + wn, p_net * dt_step, atol=1e-5)

            # Low-force steps (< 50 N) must have cop_valid == False and NaN CoP.
            fz = d_g["bio_grf_xyz_n"][..., 2]
            low_f = fz < BIO_COP_MIN_FZ_N
            assert not np.any(d_g["bio_cop_valid"][low_f])
            assert np.all(np.isnan(d_g["bio_cop_world_xy_m"][low_f]))

            # Independent CPU MuJoCo inverse-dynamics balance check on recorded frames!
            chk_m = get_spec(locomotion=True, digital_shoes=True, passive_mtp=True).compile()
            calcn_ids = [mujoco.mj_name2id(chk_m, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{s}") for s in ("r", "l")]
            for si_c, bid_c in enumerate(calcn_ids):
                chk_m.body_mass[bid_c] = float(d_g["bio_calcn_body_mass"][0, si_c])
                chk_m.body_ipos[bid_c] = d_g["bio_calcn_body_ipos"][0, si_c]
                chk_m.body_inertia[bid_c] = d_g["bio_calcn_body_inertia"][0, si_c]
                chk_m.body_iquat[bid_c] = d_g["bio_calcn_body_iquat"][0, si_c]
            mujoco.mj_setConst(chk_m, mujoco.MjData(chk_m))
            t_pick = np.flatnonzero(alive_g[:, 0])
            bal = verify_inverse_dynamics_balance(
                chk_m,
                d_g["bio_qpos_last"][t_pick, 0],
                d_g["bio_qvel_last"][t_pick, 0],
                d_g["bio_qacc_last"][t_pick, 0],
                d_g["bio_xfrc_last"][t_pick, 0],
                d_g["bio_tau_net_last"][t_pick, 0],
                d_g["bio_tau_mtp_ground_last"][t_pick, 0],
            )
            # Float32 GPU vs float64 CPU inverse dynamics agreement (< 5e-2 Nm across ~1000 N loads).
            assert float(np.max(np.abs(bal["residual_nm"]))) < 5e-2

            # Tendon cycle energy balance check across recorded steps (steps 1..end): store - return ~= U_end - U_start.
            if len(t_pick) >= 3:
                sl_t = slice(int(t_pick[1]), int(t_pick[-1]) + 1)
                store = d_g["bio_tendon_store_j"][sl_t, 0].sum(axis=0)
                ret = d_g["bio_tendon_return_j"][sl_t, 0].sum(axis=0)
                du = d_g["bio_tendon_energy_j"][int(t_pick[-1]), 0] - d_g["bio_tendon_energy_j"][int(t_pick[0]), 0]
                assert float(np.max(np.abs((store - ret) - du))) < 5e-3

        # Verify analyze_sim_rollout reads the trace cleanly.
        sres = audit.analyze_sim_rollout(
            npz_on_graph,
            split="held-out",
            checkpoint_label="smoke",
            verify_id_model=None,
            compute_metabolics=False,
        )
        assert sres["has_bio"] is True
        assert sres["n_failed"] == 0
    finally:
        env.close()

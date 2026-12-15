"""Unit and real-data smoke tests for v44.2B Type 6 force-plate wrench, CoP, and ID audit."""

from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from audit_v44_2b_plate_wrench import (
    DEFAULT_C3D_ROOT,
    DEFAULT_REPO_ROOT,
    DEFAULT_V3D_MASTER_ROOT,
    FOOT_COM_FRAC,
    FOOT_MASS_FRAC,
    FOOT_RG_FRAC,
    GRAVITY_LAB,
    SHANK_COM_FRAC,
    SHANK_MASS_FRAC,
    SHANK_RG_FRAC,
    build_plate_frame,
    compute_bottom_up_id,
    compute_contrasts_and_loto,
    compute_cop_metrics,
    integrate_power_realtime,
    integrate_stance_thirds,
    read_c3d,
    reconstruct_type6_wrench,
    run_audit,
)


def _make_synthetic_type6_analogs(
    *,
    n_samples: int = 2000,
    fs: float = 1000.0,
    a_m: float = 0.354,
    b_m: float = 0.535,
    z0_m: float = 0.060,
    corners_m: np.ndarray,
    channel_1based: np.ndarray,
    cal_diag: np.ndarray,
    drift_per_sample_v: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize raw 12-channel Type 6 analog voltages for two clean contacts with known wrench."""
    center, rot = build_plate_frame(corners_m)
    f_lab_true = np.zeros((3, n_samples), dtype=np.float64)
    cop_lab_true = np.full((3, n_samples), np.nan, dtype=np.float64)
    tz_true = np.zeros(n_samples, dtype=np.float64)

    # Two 220 ms contacts at [300:520] and [1200:1420] with sinusoidal Fz, braking->propulsion Fy, and moving CoP.
    for x0, x1, y_shift in [(300, 520, -0.05), (1200, 1420, +0.04)]:
        s = np.linspace(0.0, 1.0, x1 - x0)
        fz = 1500.0 * np.sin(np.pi * s)
        fy = -240.0 * np.sin(2.0 * np.pi * s)  # braking (<0) then propulsion (>0)
        fx = 60.0 * np.sin(np.pi * s)
        f_lab_true[0, x0:x1] = fx
        f_lab_true[1, x0:x1] = fy
        f_lab_true[2, x0:x1] = fz
        # CoP advances in +Y on plate surface (projected to Z=0 in LAB).
        cop_lab_true[0, x0:x1] = center[0] + 0.03 * np.cos(np.pi * s)
        cop_lab_true[1, x0:x1] = center[1] + y_shift + 0.16 * (s - 0.5)
        cop_lab_true[2, x0:x1] = 0.0
        tz_true[x0:x1] = 4.5 * np.sin(np.pi * s)

    # Invert Type 6 equilibrium into the 4 triaxial sensor forces in FPCS.
    f_fp = rot.T @ f_lab_true
    cop_fp = np.zeros((3, n_samples), dtype=np.float64)
    valid = f_lab_true[2] > 1.0
    cop_fp[:, valid] = rot.T @ (cop_lab_true[:, valid] - center[:, None])
    cop_fp[2, :] = 0.0

    # Surface moments in FPCS: Mx_surf = y_cop * Fz_fp, My_surf = -x_cop * Fz_fp.
    # Raw moments about sensors at depth z0 below surface:
    #   Mx_raw = Mx_surf + z0 * Fy_fp,  My_raw = My_surf - z0 * Fx_fp.
    mx_raw = cop_fp[1] * f_fp[2] + z0_m * f_fp[1]
    my_raw = -cop_fp[0] * f_fp[2] - z0_m * f_fp[0]
    tz_fp = tz_true / rot[2, 2]
    mz_raw = tz_fp + (cop_fp[0] * f_fp[1] - cop_fp[1] * f_fp[0])

    # Distribute total (Fx, Fy, Fz, Mx, My, Mz) consistently across the 4 sensors:
    #   fz1 + fz2 + fz3 + fz4 = Fz_fp
    #   b*(fz1 + fz2 - fz3 - fz4) = Mx_raw
    #   a*(-fz1 + fz2 + fz3 - fz4) = My_raw
    fz_avg = 0.25 * f_fp[2]
    dy = 0.25 * mx_raw / b_m
    dx = 0.25 * my_raw / a_m
    fz1 = fz_avg + dy - dx
    fz2 = fz_avg + dy + dx
    fz3 = fz_avg - dy + dx
    fz4 = fz_avg - dy - dx

    # Horizontal distribution giving exact sum Fx_fp, Fy_fp and exact Mz_raw = a*(fy1-fy2-fy3+fy4) - b*(fx1+fx2-fx3-fx4):
    fx_avg = 0.25 * f_fp[0]
    fy_avg = 0.25 * f_fp[1]
    dfy = 0.25 * mz_raw / a_m
    fx1 = fx2 = fx3 = fx4 = fx_avg
    fy1 = fy_avg + dfy
    fy2 = fy_avg - dfy
    fy3 = fy_avg - dfy
    fy4 = fy_avg + dfy

    cal_an = np.vstack([fx1, fy1, fz1, fx2, fy2, fz2, fx3, fy3, fz3, fx4, fy4, fz4])
    if drift_per_sample_v is not None:
        # Smooth baseline shift concentrated between contact 1 ([300:520]) and contact 2 ([1200:1420]).
        t_idx = np.arange(n_samples, dtype=np.float64)
        step = 1.0 / (1.0 + np.exp(-(t_idx - 860.0) / 25.0))
        cal_an[2::3] += drift_per_sample_v[:, None] * step[None, :]
        cal_an[2::3] += np.array([-12.0, 5.0, -8.0, 4.0])[:, None]

    # Map calibrated sensor signals back through inverse CAL_MATRIX and channel permutation.
    inv_cal = np.diag(1.0 / cal_diag)
    perm_an = inv_cal @ cal_an
    raw_analogs = np.zeros_like(perm_an)
    raw_analogs[channel_1based - 1] = perm_an
    return raw_analogs, f_lab_true, cop_lab_true, tz_true


def test_synthetic_type6_wrench_shear_z0_and_local_drift() -> None:
    """Verify full 3D Type 6 wrench reconstruction recovers shear, z0, 3D rotation, and local zero drift."""
    # Rotated & translated plate corners (~4 deg yaw in lab XY plane).
    ang = np.radians(4.0)
    c, s = np.cos(ang), np.sin(ang)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    base_corners = np.array(
        [[-0.354, 0.354, 0.354, -0.354], [0.535, 0.535, -0.535, -0.535], [0.0, 0.0, 0.0, 0.0]]
    )
    center_lab = np.array([0.28, 0.48, -0.027])
    corners_m = center_lab[:, None] + rot_z @ base_corners
    origin_m = np.array([0.354, 0.535, -0.060])
    ch_1b = np.array([1, 2, 3, 7, 8, 9, 10, 11, 12, 4, 5, 6])
    cal_diag = np.array([-146.0, 146.0, 287.0, 146.0, -146.0, 288.0, 145.0, -146.0, 286.0, -146.0, 147.0, 287.0])
    cal_mat = np.diag(cal_diag)

    # Strong asymmetric baseline shift between contact 1 and contact 2 (+25/-25 N front-vs-back = ~53 Nm shift).
    drift = np.array([25.0, 25.0, -25.0, -25.0])
    analogs, f_true, cop_true, tz_true = _make_synthetic_type6_analogs(
        corners_m=corners_m,
        channel_1based=ch_1b,
        cal_diag=cal_diag,
        z0_m=0.060,
        drift_per_sample_v=drift,
    )

    # 1. Local flight zeroing with exact z0=0.060 and unfiltered (cutoff_hz=None) recovers exact wrench!
    w_loc = reconstruct_type6_wrench(
        analogs, ch_1b, cal_mat, origin_m, corners_m,
        fs=1000.0, cutoff_hz=None, zero_mode="local", z_eff_m=0.060, z_cop_lab_m=0.0,
    )
    # 2. Global flight zeroing under strong asymmetric drift leaves large CoP bias.
    w_glb = reconstruct_type6_wrench(
        analogs, ch_1b, cal_mat, origin_m, corners_m,
        fs=1000.0, cutoff_hz=None, zero_mode="global", z_eff_m=0.060, z_cop_lab_m=0.0,
    )
    # 3. Omitting shear term (z_eff_m=0.0) introduces systematic -z0 * Fy / Fz error!
    w_no_shear = reconstruct_type6_wrench(
        analogs, ch_1b, cal_mat, origin_m, corners_m,
        fs=1000.0, cutoff_hz=None, zero_mode="local", z_eff_m=0.0, z_cop_lab_m=0.0,
    )

    loaded = f_true[2] > 500.0
    assert np.max(np.abs(w_loc.force_lab[:, loaded] - f_true[:, loaded])) < 0.25
    cop_err_loc_mm = 1000.0 * np.linalg.norm(w_loc.cop_lab[:2, loaded] - cop_true[:2, loaded], axis=0)
    cop_err_glb_mm = 1000.0 * np.linalg.norm(w_glb.cop_lab[:2, loaded] - cop_true[:2, loaded], axis=0)
    cop_err_noshear_mm = 1000.0 * np.linalg.norm(w_no_shear.cop_lab[:2, loaded] - cop_true[:2, loaded], axis=0)

    assert np.max(cop_err_loc_mm) < 0.25
    assert np.mean(cop_err_glb_mm) > 5.0 * np.mean(cop_err_loc_mm)
    assert np.max(cop_err_noshear_mm) > 8.0  # 60mm * 240N / 1300N ~ 11 mm shear error!
    assert np.max(np.abs(w_loc.free_moment_z[loaded] - tz_true[loaded])) < 0.15


def test_c3d_reader_roundtrip_synthetic(tmp_path: Path) -> None:
    """Verify pure-Python C3D reader parses Intel float32 header, parameter groups, and analogs."""
    # Construct minimal valid Intel C3D with 1 point, 4 analog channels, 2 analogs/frame, 10 frames.
    n_frames, n_pts, n_an, an_per_frame = 10, 1, 4, 2
    pbuf = bytearray(b"\x00\x00\x02\x54")  # 2 param blocks, proc=84 (Intel)

    def _add_group(gid: int, name: str) -> None:
        nb = name.encode("ascii")
        # next_off points to next record relative to next_off field (2 bytes + 1 byte desc_len=0 -> 3)
        pbuf.extend(struct.pack("<bb", -len(nb), -gid))
        pbuf.extend(nb)
        pbuf.extend(struct.pack("<hB", 3, 0))

    def _add_param(gid: int, name: str, dtype: int, dims: list[int], payload: bytes) -> None:
        nb = name.encode("ascii")
        body = struct.pack("<bB", dtype, len(dims)) + bytes(dims) + payload + b"\x00"
        pbuf.extend(struct.pack("<bb", len(nb), gid))
        pbuf.extend(nb)
        pbuf.extend(struct.pack("<h", 2 + len(body)))
        pbuf.extend(body)

    _add_group(1, "POINT")
    _add_param(1, "USED", 2, [], struct.pack("<h", n_pts))
    _add_param(1, "FRAMES", 2, [], struct.pack("<h", n_frames))
    _add_param(1, "RATE", 4, [], struct.pack("<f", 200.0))
    _add_param(1, "SCALE", 4, [], struct.pack("<f", -1.0))  # negative => float32 data
    _add_param(1, "DATA_START", 2, [], struct.pack("<h", 4))

    _add_group(2, "ANALOG")
    _add_param(2, "USED", 2, [], struct.pack("<h", n_an))
    _add_param(2, "RATE", 4, [], struct.pack("<f", 400.0))
    _add_param(2, "GEN_SCALE", 4, [], struct.pack("<f", 2.0))
    _add_param(2, "SCALE", 4, [n_an], struct.pack("<4f", -1.0, 1.0, 0.5, -0.5))
    _add_param(2, "OFFSET", 2, [n_an], struct.pack("<4h", 0, 1, 0, -1))

    _add_group(3, "FORCE_PLATFORM")
    _add_param(3, "TYPE", 2, [1], struct.pack("<h", 6))
    _add_param(3, "ORIGIN", 4, [3, 1], struct.pack("<3f", 354.0, 535.0, -60.0))
    pbuf.extend(b"\x00\x00")
    assert len(pbuf) <= 1024
    pbuf.extend(b"\x00" * (1024 - len(pbuf)))

    header = bytearray(512)
    header[0] = 2  # parameter section starts at block 2 (offset 512)
    header[1] = 0x50

    rng = np.random.default_rng(7)
    raw_an = rng.normal(size=(n_frames * an_per_frame, n_an)).astype(np.float32)
    frame_vals = n_pts * 4 + n_an * an_per_frame
    data = np.zeros((n_frames, frame_vals), dtype=np.float32)
    data[:, n_pts * 4 :] = raw_an.reshape(n_frames, n_an * an_per_frame)

    c3d_path = tmp_path / "synth.c3d"
    c3d_path.write_bytes(bytes(header) + bytes(pbuf) + data.tobytes())

    parsed = read_c3d(c3d_path)
    assert parsed.point_rate == pytest.approx(200.0)
    assert parsed.analog_rate == pytest.approx(400.0)
    assert parsed.n_point_frames == n_frames
    assert int(parsed.parameters["FORCE_PLATFORM"]["TYPE"].flat[0]) == 6
    np.testing.assert_allclose(parsed.parameters["FORCE_PLATFORM"]["ORIGIN"][:, 0], [354.0, 535.0, -60.0])

    scales = np.array([-1.0, 1.0, 0.5, -0.5]) * 2.0
    offsets = np.array([0.0, 1.0, 0.0, -1.0])
    expected = (raw_an.T.astype(np.float64) - offsets[:, None]) * scales[:, None]
    np.testing.assert_allclose(parsed.analogs, expected, atol=1e-6)


def test_bottom_up_id_exact_analytical_roundtrip() -> None:
    """Verify bottom-up Newton-Euler ID (external + inertial + gravity) and realtime work integration."""
    dt = 0.005
    t = np.arange(120, dtype=np.float64) * dt
    mass = 70.0

    # Smooth quadratic + cubic trajectories so np.gradient matches exact 2nd derivative in interior.
    # Keep foot & shank angles constant in YZ (alpha=0) + known constant accelerations a_y, a_z!
    a_y, a_z = 4.0, 6.0
    p_ank = np.column_stack([np.full_like(t, 0.30), 0.50 + 0.5 * a_y * t**2, 0.10 + 0.5 * a_z * t**2])
    p_kne = p_ank + np.array([0.0, 0.05, 0.42])[None, :]
    p_fdist = p_ank + np.array([0.0, 0.16, -0.06])[None, :]

    p_cop = np.column_stack([np.full_like(t, 0.30), p_ank[:, 1] + 0.08, np.zeros_like(t)])
    f_grf = np.column_stack([np.zeros_like(t), np.full_like(t, 120.0), np.full_like(t, 1400.0)])

    res = compute_bottom_up_id(p_cop, f_grf, p_ank, p_kne, p_fdist, mass, dt=dt)
    # Analytical check on interior frames [5:-5] where central differences of quadratic are exact.
    m_f, m_s = FOOT_MASS_FRAC * mass, SHANK_MASS_FRAC * mass
    a_vec = np.array([0.0, a_y, a_z])
    r_f_com = FOOT_COM_FRAC * (p_fdist[20] - p_ank[20])
    r_s_com = SHANK_COM_FRAC * (p_ank[20] - p_kne[20])
    r_cop_a = p_cop[20] - p_ank[20]
    r_cop_k = p_cop[20] - p_kne[20]

    f_ank_true = m_f * (a_vec - GRAVITY_LAB) - f_grf[20]
    m_ank_true = -np.cross(r_cop_a, f_grf[20]) + np.cross(r_f_com, m_f * (a_vec - GRAVITY_LAB))
    m_kne_true = (
        m_ank_true
        + np.cross(p_ank[20] - p_kne[20], f_ank_true)
        + np.cross(r_s_com, m_s * (a_vec - GRAVITY_LAB))
    )
    np.testing.assert_allclose(res["M_ank_total"][20], m_ank_true, atol=1e-6)
    np.testing.assert_allclose(res["M_kne_total"][20], m_kne_true, atol=1e-6)

    # Wrench-perturbation invariance: shifting CoP_y by +0.02 m changes sagittal M_ank_x & M_kne_x by -0.02*Fz.
    p_cop_shift = p_cop.copy()
    p_cop_shift[:, 1] += 0.02
    res2 = compute_bottom_up_id(p_cop_shift, f_grf, p_ank, p_kne, p_fdist, mass, dt=dt)
    np.testing.assert_allclose(res2["M_ank_total"][20, 0] - res["M_ank_total"][20, 0], -0.02 * 1400.0, atol=1e-9)
    np.testing.assert_allclose(res2["M_kne_total"][20, 0] - res["M_kne_total"][20, 0], -0.02 * 1400.0, atol=1e-9)

    # Verify exact zero-crossing realtime integration and stance thirds additivity.
    p_wave = np.array([-4.0, -2.0, 2.0, 6.0, 4.0, 0.0, -3.0], dtype=np.float64)
    w_pos, w_neg, w_net = integrate_power_realtime(p_wave, dt=0.1)
    assert w_pos > 0.0 and w_neg < 0.0
    assert w_pos + w_neg == pytest.approx(w_net, abs=1e-12)
    assert w_net == pytest.approx(float(np.trapezoid(p_wave, dx=0.1)), abs=1e-12)
    thirds = integrate_stance_thirds(p_wave, dt=0.1)
    assert sum(thirds[k][0] for k in ("third_1", "third_2", "third_3")) == pytest.approx(thirds["stance"][0], abs=1e-12)
    assert sum(thirds[k][1] for k in ("third_1", "third_2", "third_3")) == pytest.approx(thirds["stance"][1], abs=1e-12)


def test_cop_weighting_and_thresholding() -> None:
    """Verify Fz-weighted contact median vs unweighted stance mean at 100/200/1000 N thresholds."""
    n = 400
    fz = np.zeros(n)
    cop_y = np.zeros(n)
    ank_y = np.zeros(n)
    # Contact 1: Fz heavily weighted toward late stance (where CoP - ankle is large -> weighted > unweighted).
    s = np.linspace(0.0, 1.0, 100)
    fz[50:150] = 1500.0 * (s**2) * (1.0 - s) * 6.75  # peaks at s=2/3 at 1500 N
    cop_y[50:150] = 0.020 + 0.120 * s  # 20 mm -> 140 mm
    # Contact 2: symmetric sine wave, shifted +10 mm.
    fz[220:320] = 1400.0 * np.sin(np.pi * s)
    cop_y[220:320] = 0.030 + 0.120 * s

    m = compute_cop_metrics(cop_y, ank_y, fz, [(50, 150), (220, 320)], thresholds_n=(100, 200, 1000), min_samples=15)
    assert m[100]["n_contacts"] == 2
    assert m[200]["n_contacts"] == 2
    assert m[1000]["n_contacts"] == 2
    # In contact 1, Fz peaks at s=2/3 (higher CoP), so weighted mean > unweighted mean at 100 N.
    assert m[100]["weighted_mean_mm"] > m[100]["unweighted_mean_mm"]
    # Higher threshold (>1000 N) excludes early low-Fz heel samples -> higher CoP than >100 N.
    assert m[1000]["weighted_median_mm"] > m[100]["weighted_median_mm"]


def test_contrasts_matched_pairs_and_loto() -> None:
    """Verify matched Trial 1/2 pairs, Delta = Dev3 - FR3, D = Delta_F11 - Delta_F06, and LOTO bounds."""
    vals = {
        "F11": {"Dev3_1": 0.20, "Dev3_2": 0.40, "FR3_1": 0.30, "FR3_2": 0.46},
        "F06": {"Dev3_1": 0.50, "Dev3_2": 0.50, "FR3_1": 0.50, "FR3_2": 0.48},
    }
    res = compute_contrasts_and_loto(vals, subjects=("F11", "F06"))
    assert res["all_trials"]["delta_F11"] == pytest.approx(0.30 - 0.38)
    assert res["all_trials"]["delta_F06"] == pytest.approx(0.50 - 0.49)
    assert res["all_trials"]["D"] == pytest.approx(-0.08 - 0.01)
    assert res["matched_pair_1"]["delta_F11"] == pytest.approx(-0.10)
    assert res["matched_pair_2"]["delta_F11"] == pytest.approx(-0.06)
    # Dropping F11 Dev3_1 leaves Dev3_2 (0.40) vs mean(FR3)=0.38 -> delta_F11 = +0.02 (sign reversal!).
    drop_d1 = next(r for r in res["loto_rows"] if r["dropped_subject"] == "F11" and r["dropped_trial"] == "Dev3_1")
    assert drop_d1["delta_F11"] == pytest.approx(+0.02)
    assert drop_d1["D"] == pytest.approx(+0.01)
    assert not res["loto_D_sign_consistent"]
    assert res["loto_D_max"] == pytest.approx(+0.01)


@pytest.mark.skipif(
    not (
        (DEFAULT_C3D_ROOT / "F11").is_dir()
        and (DEFAULT_V3D_MASTER_ROOT / "F11").is_dir()
        and (DEFAULT_REPO_ROOT / "data/subjects/F11/v3d_exports").is_dir()
    ),
    reason="Real F11/F06 C3D and Visual3D exports not present on this host",
)
def test_real_data_smoke_f11_f06(tmp_path: Path) -> None:
    """End-to-end real-data smoke test on F11 and F06 into a temp dir (read-only on sources)."""
    out_dir = tmp_path / "v44_2b_smoke"
    # Deliberately pass ("F06", "F11") order to verify order-independent contrast & LOTO emission.
    res = run_audit(
        subjects=("F06", "F11"),
        out_dir=out_dir,
        save_npz=False,
    )

    for fname in (
        "manifest.json",
        "plate_audit.json",
        "cop_comparison.csv",
        "recomputed_work_summary.csv",
        "loto_sensitivity.csv",
        "plate_baseline_and_cop_audit.png",
        "id_validation_and_curves.png",
        "work_contrasts_and_loto.png",
    ):
        p = out_dir / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty artifact: {fname}"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["read_only_sources"]["original_exports_modified"] is False
    assert manifest["read_only_sources"]["calibrated_v42_modified"] is False

    # 1. Verify exact reproduction of Codex plate.py vertical-load CoP numbers on F11 (>100 N, both legs).
    with (out_dir / "cop_comparison.csv").open(encoding="utf-8") as fh:
        cop_rows = list(csv.DictReader(fh))
    f11_proxy = {
        r["trial"]: float(r["weighted_contact_median_mm"])
        for r in cop_rows
        if r["subject"] == "F11" and r["side"] == "both" and r["threshold_n"] == "100" and r["estimator"] == "vertical_load_proxy"
    }
    f11_exp = {
        r["trial"]: float(r["weighted_contact_median_mm"])
        for r in cop_rows
        if r["subject"] == "F11" and r["side"] == "both" and r["threshold_n"] == "100" and r["estimator"] == "v3d_exported"
    }
    f11_full = {
        r["trial"]: float(r["weighted_contact_median_mm"])
        for r in cop_rows
        if r["subject"] == "F11" and r["side"] == "both" and r["threshold_n"] == "100" and r["estimator"] == "full_3d_local_zero"
    }
    assert f11_proxy["Dev3_1"] == pytest.approx(62.0, abs=0.6)
    assert f11_proxy["Dev3_2"] == pytest.approx(60.9, abs=0.6)
    assert f11_exp["Dev3_2"] - f11_exp["Dev3_1"] == pytest.approx(32.1, abs=0.6)
    # Complete 3D reconstruction collapses the 32.1 mm Dev3 spread to < 2 mm!
    assert abs(f11_full["Dev3_2"] - f11_full["Dev3_1"]) < 2.0

    # 2. Verify bottom-up ID round-trip validation against Visual3D exported moments on every trial.
    for ta in res["plate_audit"]["trials_audit"]:
        for side in ("right", "left"):
            v = ta["id_roundtrip_validation"][side]
            assert v["ankle_r"] > 0.999
            assert v["ankle_rms_nm_kg"] < 0.03
            assert v["knee_r"] > 0.985
            assert v["knee_rms_nm_kg"] < 0.16

    # 3. Verify F11 right ankle spurious contrast collapses after full 3D wrench reconstruction.
    with (out_dir / "loto_sensitivity.csv").open(encoding="utf-8") as fh:
        loto_rows = list(csv.DictReader(fh))
    orig_ank = next(
        r for r in loto_rows
        if r["cohort"] == "v3d_assigned_full" and r["side"] == "right" and r["metric"] == "ank_pos"
        and r["method"] == "v3d_original" and r["summary_kind"] == "all_trials"
    )
    rec_ank = next(
        r for r in loto_rows
        if r["cohort"] == "v3d_assigned_full" and r["side"] == "right" and r["metric"] == "ank_pos"
        and r["method"] == "reconstructed_local_exact_inert" and r["summary_kind"] == "all_trials"
    )
    assert float(orig_ank["D"]) < -0.08
    assert abs(float(rec_ank["D"])) < 0.03

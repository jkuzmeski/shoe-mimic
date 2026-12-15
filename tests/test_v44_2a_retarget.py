"""Focused unit, bit-parity, FK-consistency, and real-data smoke tests for v44.2A."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_v44_2a_retarget as audit
from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700 import resolve_subject_scale
from muscle_supermimic.tasks.tracking.scripts import import_visual3d as iv3d

REAL_DATA_ROOT = Path("D:/Biomotions/shoemimic")
HAS_REAL_DATA = (
    (REAL_DATA_ROOT / "logs/subjects/F06/v44.1-work/rejection_table.csv").is_file()
    and (REAL_DATA_ROOT / "logs/subjects/F11/v44.1-work/rejection_table.csv").is_file()
    and (REAL_DATA_ROOT / "data/subjects/F06/retargeted_long/FR3/held-out/40p2s_19p6s/FR3_1.qc.json").is_file()
)


def _rot_y_deg(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    c, s = float(np.cos(th)), float(np.sin(th))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _write_v3d_table(path: Path, source: str, cols: list[tuple[str, str, str, str]], data: np.ndarray) -> None:
    """Write a minimal Visual3D 5-line tab-separated export table."""
    n_rows = len(data)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(["", *[source for _ in cols]]) + "\n")
        f.write("\t".join(["", *[c[0] for c in cols]]) + "\n")
        f.write("\t".join(["", *[c[1] for c in cols]]) + "\n")
        f.write("\t".join(["", *[c[2] for c in cols]]) + "\n")
        f.write("\t".join(["ITEM", *[c[3] for c in cols]]) + "\n")
        for i in range(n_rows):
            vals = "\t".join(f"{float(v):.8f}" for v in data[i])
            f.write(f"{i + 1}\t{vals}\n")


def _make_synthetic_v3d_trial(trial_dir: Path, n_frames: int = 12, fps: float = 200.0) -> Path:
    """Generate a self-consistent synthetic Visual3D trial directly from MS-Human-700 neutral pose."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    model = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    q0 = model.qpos0[model.jnt_qposadr[info.indep_ids]].copy()
    data.qpos[7:] = info.full_joint_pos(q0)[0]
    mujoco.mj_kinematics(model, data)

    # Lab frame has forward=+X, up=+Z -> to_world = I (so lab coordinates == MuJoCo world).
    manifest = {
        "schema": "visual3d_export_manifest_1",
        "subject": "SYN",
        "trial": "SYN_1",
        "shoe": "FR3",
        "point_rate_hz": fps,
        "marker_units": "m",
        "time_units": "s",
        "forward_axis": "+X",
        "up_axis": "+Z",
        "belt_speed_m_s": 3.0,
        "marker_time_file": "motion_time.txt",
    }
    (trial_dir / "visual3d_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Neutral standing joint centers from MuJoCo.
    centers_map: dict[str, np.ndarray] = {}
    for s_up, s_lo in (("R", "r"), ("L", "l")):
        centers_map[f"{s_up}HIP"] = data.xpos[model.body(f"femur_{s_lo}").id].copy()
        centers_map[f"{s_up}KNEE"] = data.xpos[model.body(f"tibia_{s_lo}").id].copy()
        centers_map[f"{s_up}ANKLE"] = data.xpos[model.body(f"talus_{s_lo}").id].copy()

    # Build well-conditioned non-collinear static marker clusters around pelvis, thigh, shank, foot.
    pelvis_c = 0.5 * (centers_map["RHIP"] + centers_map["LHIP"]) + np.array([0.0, 0.0, 0.08])
    static_markers: dict[str, np.ndarray] = {
        "LASI": pelvis_c + np.array([0.10, +0.12, 0.02]),
        "RASI": pelvis_c + np.array([0.10, -0.12, 0.02]),
        "LPSI": pelvis_c + np.array([-0.10, +0.08, 0.03]),
        "RPSI": pelvis_c + np.array([-0.10, -0.08, 0.03]),
    }
    for s_up, sign in (("R", -1.0), ("L", 1.0)):
        hip, knee, ank = centers_map[f"{s_up}HIP"], centers_map[f"{s_up}KNEE"], centers_map[f"{s_up}ANKLE"]
        th_mid = 0.5 * (hip + knee)
        sh_mid = 0.5 * (knee + ank)
        static_markers[f"{s_up}TH1"] = th_mid + np.array([0.06, sign * 0.07, 0.05])
        static_markers[f"{s_up}TH2"] = th_mid + np.array([-0.05, sign * 0.08, 0.03])
        static_markers[f"{s_up}TH3"] = th_mid + np.array([0.05, sign * 0.07, -0.05])
        static_markers[f"{s_up}TH4"] = th_mid + np.array([-0.04, sign * 0.06, -0.06])
        static_markers[f"{s_up}SH1"] = sh_mid + np.array([0.05, sign * 0.06, 0.05])
        static_markers[f"{s_up}SH2"] = sh_mid + np.array([-0.04, sign * 0.06, 0.04])
        static_markers[f"{s_up}SH3"] = sh_mid + np.array([0.04, sign * 0.05, -0.05])
        static_markers[f"{s_up}SH4"] = sh_mid + np.array([-0.04, sign * 0.05, -0.05])
        static_markers[f"{s_up}CAL1"] = ank + np.array([-0.06, 0.00, -0.02])
        static_markers[f"{s_up}CAL2"] = ank + np.array([-0.07, sign * 0.025, -0.05])
        static_markers[f"{s_up}CAL3"] = ank + np.array([-0.07, -sign * 0.025, -0.05])
        static_markers[f"{s_up}MT1H"] = ank + np.array([0.13, -sign * 0.03, -0.04])
        static_markers[f"{s_up}MT5H"] = ank + np.array([0.11, sign * 0.04, -0.045])
        static_markers[f"{s_up}LFC"] = knee + np.array([0.0, sign * 0.05, 0.0])
        static_markers[f"{s_up}MFC"] = knee + np.array([0.0, -sign * 0.05, 0.0])
        static_markers[f"{s_up}LMAL"] = ank + np.array([0.0, sign * 0.04, 0.0])
        static_markers[f"{s_up}MMAL"] = ank + np.array([0.0, -sign * 0.04, 0.0])

    clusters = (iv3d.PELVIS,) + tuple(
        tuple(side + name for name in group)
        for side in iv3d.SIDES
        for group in (("TH1", "TH2", "TH3", "TH4"), ("SH1", "SH2", "SH3", "SH4"), iv3d.FOOT)
    )
    dyn_names = sum(clusters, ())
    landmarks = tuple(side + name for side in iv3d.SIDES for name in ("LFC", "MFC", "LMAL", "MMAL"))
    center_names = tuple(side + name for side in iv3d.SIDES for name in ("HIP", "KNEE", "ANKLE"))

    # Dynamic motion: gentle sinusoidal sagittal ankle dorsiflexion/plantarflexion on the right shank/foot.
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    dyn_pts = np.zeros((n_frames, len(dyn_names), 3), dtype=np.float64)
    dyn_ctr = np.zeros((n_frames, len(center_names), 3), dtype=np.float64)
    for fi in range(n_frames):
        shank_deg = 8.0 * np.sin(2.0 * np.pi * fi / max(n_frames - 1, 1))
        foot_deg = -6.0 * np.cos(2.0 * np.pi * fi / max(n_frames - 1, 1))
        r_sh = _rot_y_deg(shank_deg)
        r_ft = _rot_y_deg(foot_deg)
        for ci, cname in enumerate(center_names):
            dyn_ctr[fi, ci] = centers_map[cname]
        r_ank = centers_map["RANKLE"]
        for mi, mname in enumerate(dyn_names):
            p = static_markers[mname]
            if mname.startswith("RSH"):
                dyn_pts[fi, mi] = r_ank + r_sh @ (p - r_ank)
            elif mname.startswith(("RCAL", "RMT")):
                dyn_pts[fi, mi] = r_ank + r_ft @ (p - r_ank)
            else:
                dyn_pts[fi, mi] = p

    _write_v3d_table(trial_dir / "motion_time.txt", "syn_dyn.c3d", [("TIME", "FRAME_NUMBERS", "ORIGINAL", "0")], t_arr[:, None])
    dyn_cols = [(n, "TARGET", "PROCESSED", ax) for n in dyn_names for ax in ("X", "Y", "Z")]
    _write_v3d_table(trial_dir / "motion_processed_targets.txt", "syn_dyn.c3d", dyn_cols, dyn_pts.reshape(n_frames, -1))
    sta_names = dyn_names + landmarks
    sta_pts = np.stack([static_markers[n] for n in sta_names], axis=0)[None].repeat(3, axis=0)
    sta_cols = [(n, "TARGET", "ORIGINAL", ax) for n in sta_names for ax in ("X", "Y", "Z")]
    _write_v3d_table(trial_dir / "static_all_targets.txt", "syn_sta.c3d", sta_cols, sta_pts.reshape(3, -1))
    ctr_cols = [(n, "LINK_MODEL_BASED", "ORIGINAL", ax) for n in center_names for ax in ("X", "Y", "Z")]
    _write_v3d_table(trial_dir / "motion_joint_centers.txt", "syn_dyn.c3d", ctr_cols, dyn_ctr.reshape(n_frames, -1))
    sta_ctr = np.stack([centers_map[n] for n in center_names], axis=0)[None].repeat(3, axis=0)
    _write_v3d_table(trial_dir / "static_joint_centers.txt", "syn_sta.c3d", ctr_cols, sta_ctr.reshape(3, -1))
    return trial_dir


def test_common_coordinate_pitch_and_ankle_identities():
    """Verify exact sign conventions, ankle = shank - calcn, hull outsole flat=0, and excursion offset invariance."""
    shank_angles = np.array([-12.0, 0.0, 15.0, 28.0])
    calcn_angles = np.array([-20.0, 0.0, 5.0, 42.0])
    hull_pitch = 3.5
    level_pitch = 2.0

    shank_rot = np.stack([[_rot_y_deg(a), _rot_y_deg(a)] for a in shank_angles], axis=0)
    calcn_unlvl = np.stack([[_rot_y_deg(a), _rot_y_deg(a)] for a in calcn_angles], axis=0)
    calcn_lvl = np.einsum("tsij,jk->tsik", calcn_unlvl, _rot_y_deg(level_pitch))

    s_unlvl = audit.extract_stage_signals(shank_rot, calcn_unlvl, hull_pitch_deg=np.array([hull_pitch, hull_pitch]))
    s_lvl = audit.extract_stage_signals(shank_rot, calcn_lvl, hull_pitch_deg=np.array([hull_pitch, hull_pitch]))

    np.testing.assert_allclose(s_unlvl["shank_pitch_deg"][:, 0], shank_angles, atol=1e-12)
    np.testing.assert_allclose(s_unlvl["calcaneus_pitch_deg"][:, 0], calcn_angles, atol=1e-12)
    np.testing.assert_allclose(s_unlvl["ankle_angle_deg"][:, 0], shank_angles - calcn_angles, atol=1e-12)
    np.testing.assert_allclose(s_unlvl["outsole_pitch_deg"][:, 0], calcn_angles - hull_pitch, atol=1e-12)

    # Static shoe leveling adds +level_pitch to calcaneus/outsole and -level_pitch to absolute ankle...
    np.testing.assert_allclose(s_lvl["calcaneus_pitch_deg"] - s_unlvl["calcaneus_pitch_deg"], level_pitch, atol=1e-12)
    np.testing.assert_allclose(s_lvl["outsole_pitch_deg"] - s_unlvl["outsole_pitch_deg"], level_pitch, atol=1e-12)
    np.testing.assert_allclose(s_lvl["ankle_angle_deg"] - s_unlvl["ankle_angle_deg"], -level_pitch, atol=1e-12)

    # ...and cancels identically in touchdown-relative excursion!
    for key in ("shank_pitch_deg", "calcaneus_pitch_deg", "outsole_pitch_deg", "ankle_angle_deg"):
        exc_u = audit.to_excursion(s_unlvl[key][:, 0])
        exc_l = audit.to_excursion(s_lvl[key][:, 0])
        assert exc_u[0] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(exc_l, exc_u, atol=1e-12)

    # Outsole pitched by +hull_pitch lies flat at outsole_pitch_deg == 0.0.
    flat_calcn = _rot_y_deg(hull_pitch)[None, None]
    out_flat = audit.lab_anterior_pitch_deg(audit.outsole_vec_from_calcn(flat_calcn, np.array([hull_pitch])))
    assert float(out_flat[0, 0]) == pytest.approx(0.0, abs=1e-12)


def test_stance_resampling_split_isolation_and_unavailable_marking():
    """Verify stance slicing, Delta/D math, held-out vs train isolation, and <3 stride unavailable marking."""
    # Two synthetic strides with distinct stance durations above 100 N vs 200 N.
    fz = np.zeros(40, dtype=np.float64)
    sig = np.arange(40, dtype=np.float64)
    fz[2:12] = np.array([150, 300, 500, 800, 1000, 800, 500, 300, 150, 50])  # TD=2, <=100 at 11, <=200 at 10
    fz[20:30] = np.array([150, 300, 500, 800, 1000, 800, 500, 300, 150, 50])
    curves_100 = audit.resample_stance_curves(sig, fz, [(2, 18), (20, 38)], threshold_n=100.0)
    curves_200 = audit.resample_stance_curves(sig, fz, [(2, 18), (20, 38)], threshold_n=200.0)
    assert curves_100.shape == (2, 101)
    assert curves_100[0, 0] == pytest.approx(2.0) and curves_100[0, 100] == pytest.approx(10.0)
    assert curves_200[0, 100] == pytest.approx(9.0)  # 200 N ends 1 frame earlier than 100 N
    exc_100 = audit.to_excursion(curves_100)
    np.testing.assert_allclose(exc_100[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(exc_100[:, 100], 8.0, atol=1e-12)

    # Synthetic trial rows: F06 held-out right has Delta = +1.0, F11 held-out right has Delta = +4.0 -> D = +3.0.
    # F11 held-out left has NO FR3 trials (simulating <3 strides) -> must be marked unavailable.
    # Train split has completely different values -> must NOT bleed into held-out.
    rows = []
    def _add(subj, split, trial, shoe, side, val):
        rows.append(
            audit._make_trial_row(
                subject=subj, split=split, trial=trial, shoe=shoe, side=side, threshold_n=100,
                stage="calibrated_v42", checkpoint="human", signal="ankle_angle_deg", mode="absolute",
                n_strides=5, curve=np.full(101, val, dtype=np.float64),
            )
        )

    _add("F06", "held-out", "FR3_1", "FR3", "right", 10.0)
    _add("F06", "held-out", "Dev3_1", "Dev3", "right", 11.0)
    _add("F11", "held-out", "FR3_2", "FR3", "right", 20.0)
    _add("F11", "held-out", "Dev3_1", "Dev3", "right", 23.0)
    _add("F11", "held-out", "Dev3_2", "Dev3", "right", 25.0)  # Dev3 mean = 24.0 -> Delta = +4.0
    # Left held-out: F06 has both shoes, F11 missing FR3 (<3 strides).
    _add("F06", "held-out", "FR3_1", "FR3", "left", 10.0)
    _add("F06", "held-out", "Dev3_1", "Dev3", "left", 12.0)
    _add("F11", "held-out", "Dev3_1", "Dev3", "left", 21.0)
    # Train split with huge values to verify strict split isolation.
    _add("F06", "train", "FR3_1", "FR3", "right", 100.0)
    _add("F06", "train", "Dev3_1", "Dev3", "right", 200.0)
    _add("F11", "train", "FR3_1", "FR3", "right", 100.0)
    _add("F11", "train", "Dev3_1", "Dev3", "right", 110.0)

    acc_counts = {("F11", "human", "held-out", "FR3", "FR3_2", "left", 100): 1}
    summary = audit.compute_stage_summaries(
        rows, subjects=("F06", "F11"), splits=("held-out", "train"), sides=("right", "left"),
        thresholds=(100,), accepted_counts=acc_counts,
    )
    by_key = {(r["entity"], r["metric_kind"], r["split"], r["side"], r["stage"], r["signal"], r["mode"]): r for r in summary}

    r_f06 = by_key[("F06", "Delta", "held-out", "right", "calibrated_v42", "ankle_angle_deg", "absolute")]
    r_f11 = by_key[("F11", "Delta", "held-out", "right", "calibrated_v42", "ankle_angle_deg", "absolute")]
    r_d = by_key[("F11_minus_F06", "D", "held-out", "right", "calibrated_v42", "ankle_angle_deg", "absolute")]
    assert r_f06["available"] and r_f06["p50"] == pytest.approx(1.0)
    assert r_f11["available"] and r_f11["p50"] == pytest.approx(4.0)
    assert r_d["available"] and r_d["p50"] == pytest.approx(3.0)

    r_d_train = by_key[("F11_minus_F06", "D", "train", "right", "calibrated_v42", "ankle_angle_deg", "absolute")]
    assert r_d_train["available"] and r_d_train["p50"] == pytest.approx(-90.0)

    r_f11_left = by_key[("F11", "Delta", "held-out", "left", "calibrated_v42", "ankle_angle_deg", "absolute")]
    r_d_left = by_key[("F11_minus_F06", "D", "held-out", "left", "calibrated_v42", "ankle_angle_deg", "absolute")]
    assert not r_f11_left["available"]
    assert "max=1" in r_f11_left["unavailable_reason"]
    assert not r_d_left["available"] and np.isnan(r_d_left["p50"])


def test_import_clip_opt_in_stage_trace_bit_parity_and_fk_consistency(tmp_path: Path):
    """Verify trace-off vs trace-on bit-exact parity, CLI --stage-trace, and exact FK reconstruction."""
    trial_dir = _make_synthetic_v3d_trial(tmp_path / "syn_trial", n_frames=10)
    out_off = tmp_path / "off.npz"
    out_on = tmp_path / "on.npz"

    # Use canonical shoes if available to also exercise static leveling + project_shod + FK parity.
    shoe_r = REAL_DATA_ROOT / "data/canonical_shoes/FR3_right.json"
    shoe_l = REAL_DATA_ROOT / "data/canonical_shoes/FR3_left.json"
    shoes = (shoe_r, shoe_l) if shoe_r.is_file() and shoe_l.is_file() else None

    rep_off = iv3d.import_clip(trial_dir, out_off, start=0, frames=10, speed=None, shoe_artifacts=shoes)
    trace: dict = {}
    rep_on = iv3d.import_clip(trial_dir, out_on, start=0, frames=10, speed=None, shoe_artifacts=shoes, stage_trace=trace)

    assert rep_off == rep_on
    assert out_off.with_suffix(".qc.json").read_bytes() == out_on.with_suffix(".qc.json").read_bytes()
    with np.load(out_off) as a, np.load(out_on) as b:
        assert a.files == b.files
        for k in a.files:
            assert np.array_equal(a[k], b[k]), f"Bit mismatch in {k}"

    for key in ("stage_marker_recon", "stage_static_leveling", "stage_ik"):
        assert key in trace
        assert trace[key]["shank_rot"].shape == (10, 2, 3, 3)
        assert trace[key]["calcn_rot"].shape == (10, 2, 3, 3)
    assert trace["stage_ik"]["nfev"].shape == (10,)
    assert np.all(trace["stage_ik"]["nfev"] >= 1)
    assert trace["stage_ik"]["segment_error_deg"].shape == (10, 2, 3)

    if shoes is not None:
        assert "stage_shod_projection" in trace
        shod = trace["stage_shod_projection"]
        assert shod["shank_rotation_error_deg"].shape == (10, 2)
        assert shod["rotation_error_deg"].shape == (10, 2)
        assert shod["nfev"].shape == (10,)
        # Verify fk_calibrated_clip_signals reproduces stage_shod_projection lab angles to ~1e-6 deg.
        with np.load(out_on) as d:
            cal_path = tmp_path / "cal_copy.npz"
            np.savez(
                cal_path,
                fps=d["fps"], root_pos=d["root_pos"], root_quat=d["root_quat"],
                joint_pos=d["joint_pos"], joint_names=d["joint_names"],
                grf_z_n=np.zeros((10, 2), dtype=np.float32),
            )
        hull = trace["shoe_hull_pitches_deg"]
        fk_sigs, _, _ = audit.fk_calibrated_clip_signals(cal_path, None, hull)
        ank_idx = [shod["indep_names"].index("ankle_angle_r"), shod["indep_names"].index("ankle_angle_l")]
        shod_sigs = audit.extract_stage_signals(
            shod["shank_rot"], shod["calcn_rot"], hull_pitch_deg=hull,
            ankle_coord_deg=np.rad2deg(shod["joint_pos"][:, ank_idx]),
        )
        for sig_name in audit.SIGNALS:
            np.testing.assert_allclose(fk_sigs[sig_name], shod_sigs[sig_name], atol=1e-5)

    # Also verify stage-trace .npz serializer.
    tr_npz = tmp_path / "trace.npz"
    iv3d._save_stage_trace_npz(tr_npz, trace)
    with np.load(tr_npz) as tr_data:
        assert "stage_ik__nfev" in tr_data.files
        if shoes is not None:
            assert "stage_shod_projection__retries" in tr_data.files


def test_deliverable_writers_and_plots_handle_unavailable_side(tmp_path: Path):
    """Verify CSV/JSON/PNG writers succeed cleanly even when F11 held-out left is unavailable."""
    trial_rows = []
    diag_rows = []
    for subj, base in (("F06", 5.0), ("F11", 8.0)):
        for shoe, off in (("FR3", 0.0), ("Dev3", 1.5 if subj == "F06" else 4.0)):
            for side in ("right", "left"):
                if subj == "F11" and side == "left" and shoe == "FR3":
                    continue  # simulate <3 strides
                for st in audit.STAGES:
                    for sig in audit.SIGNALS:
                        if st == "v3d_export" and sig not in ("ankle_angle_deg", "ankle_coord_deg"):
                            continue
                        curve = np.linspace(base + off, base + off + 10.0, audit.N_STANCE_POINTS)
                        for mode, c in (("absolute", curve), ("excursion", curve - curve[0])):
                            trial_rows.append(
                                audit._make_trial_row(
                                    subject=subj, split="held-out", trial=f"{shoe}_1", shoe=shoe, side=side,
                                    threshold_n=100, stage=st, checkpoint="human" if st != "live_contact" else "model_008000",
                                    signal=sig, mode=mode, n_strides=6, curve=c,
                                )
                            )
                for st in ("ik", "shod_projection"):
                    for metric in ("retry_rate", "nfev", "limit_subtalar_angle", "limit_any", "shank_rot_err_deg", "calcn_rot_err_deg"):
                        diag_rows.append(
                            audit._make_diag_row(
                                subject=subj, split="held-out", trial=f"{shoe}_1", shoe=shoe, side=side,
                                threshold_n=100, stage=st, metric=metric, n_strides=6,
                                curves=np.full((6, audit.N_STANCE_POINTS), 0.1, dtype=np.float64),
                            )
                        )
    summary_rows = audit.compute_stage_summaries(
        trial_rows, subjects=("F06", "F11"), splits=("held-out",), sides=("right", "left"), thresholds=(100,)
    )
    audit._write_csv(tmp_path / "per_trial_stages.csv", trial_rows)
    audit._write_csv(tmp_path / "stage_summary.csv", summary_rows)
    audit._write_csv(tmp_path / "solver_diagnostics.csv", diag_rows)
    for sd in ("right", "left"):
        p1 = tmp_path / f"curves_{sd}.png"
        p2 = tmp_path / f"waterfall_{sd}.png"
        p3 = tmp_path / f"trials_{sd}.png"
        p4 = tmp_path / f"solver_{sd}.png"
        audit._plot_stage_progression(summary_rows, p1, split="held-out", side=sd, thr=100, mode="absolute")
        audit._plot_waterfall_D(summary_rows, p2, split="held-out", side=sd, thr=100)
        audit._plot_per_trial_stages(trial_rows, p3, split="held-out", side=sd, thr=100)
        audit._plot_solver_diagnostics(diag_rows, p4, split="held-out", side=sd, thr=100)
        for p in (p1, p2, p3, p4):
            assert p.is_file() and p.stat().st_size > 5000


@pytest.mark.skipif(not HAS_REAL_DATA, reason="Real F06/F11 Visual3D/v44.1 data not present")
def test_real_data_bit_parity_and_codex_held_out_parity(tmp_path: Path):
    """Verify trace-off bit-parity on real F06 slice AND exact Codex held-out D-drop reproduction."""
    # 1. Bit-exact parity on real F06 FR3_1 slice (25 frames).
    qc_path = REAL_DATA_ROOT / "data/subjects/F06/retargeted_long/FR3/held-out/40p2s_19p6s/FR3_1.qc.json"
    cal_path = REAL_DATA_ROOT / "data/subjects/F06/calibrated_v42/FR3/held-out/40p2s_19p6s/FR3_1.npz"
    params = audit.resolve_clip_retarget_params(cal_path, REAL_DATA_ROOT / "data/subjects/F06", "FR3")
    p_off = tmp_path / "real_off.npz"
    p_on = tmp_path / "real_on.npz"
    kwargs = dict(
        start=params["start"] + 88,
        frames=25,
        speed=None,
        shoe_artifacts=params["shoe_artifacts"],
        shoe_height_offset=params["shoe_height_offset"],
        zero_slip=params["zero_slip"],
        subject_scale=params["subject_scale"],
        shoe_toe_rest_deg=params["shoe_toe_rest_deg"],
        pelvis_neutral_tilt_roll_deg=params["pelvis_neutral_tilt_roll_deg"],
        shod_ground_offset_m=params["shod_ground_offset_m"],
        plantar_meshes=params["plantar_meshes"],
    )
    rep_off = iv3d.import_clip(params["source_trial"], p_off, **kwargs)
    trace: dict = {}
    rep_on = iv3d.import_clip(params["source_trial"], p_on, stage_trace=trace, **kwargs)
    assert rep_off == rep_on
    assert p_off.with_suffix(".qc.json").read_bytes() == p_on.with_suffix(".qc.json").read_bytes()
    with np.load(p_off) as a, np.load(p_on) as b:
        for k in a.files:
            assert np.array_equal(a[k], b[k]), f"Bit mismatch in {k}"

    # 2. Fast exact Codex held-out parity across V3D, calibrated_v42, and live_contact (100 N & 200 N).
    events, meta, acc_counts = audit.load_rejection_events(
        REAL_DATA_ROOT, ("F06", "F11"), ("held-out",), (100, 200)
    )
    trial_rows = []
    scales = {
        s: resolve_subject_scale(REAL_DATA_ROOT / f"data/subjects/{s}/subject_scale.json")
        for s in ("F06", "F11")
    }
    human_cache: dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]] = {}
    sim_cache: dict[tuple[str, str], tuple[dict[str, np.ndarray], np.ndarray]] = {}
    zero_hull = np.zeros(2, dtype=np.float64)

    for key, ev_list in sorted(events.items()):
        subj, source, split, ckpt, shoe, trial, fpath, side, thr = key
        side_i = 0 if side == "right" else 1
        if source == "human":
            if fpath not in human_cache:
                sigs, fz_all, _ = audit.fk_calibrated_clip_signals(Path(fpath), scales[subj], zero_hull)
                v3d_ank = audit._read_v3d_ankle_angles(Path(meta[key]["v3d_dir"]), meta[key]["sample_offset_k"], len(fz_all))
                human_cache[fpath] = (sigs, fz_all, v3d_ank)
            sigs, fz_all, v3d_ank = human_cache[fpath]
            for st_name, arr in (("v3d_export", v3d_ank[:, side_i]), ("calibrated_v42", sigs["ankle_coord_deg"][:, side_i])):
                curves = audit.resample_stance_curves(arr, fz_all[:, side_i], ev_list, thr)
                if len(curves) < audit.MIN_STRIDES_PER_TRIAL:
                    continue
                for mode, c in (("absolute", curves), ("excursion", audit.to_excursion(curves))):
                    trial_rows.append(
                        audit._make_trial_row(
                            subject=subj, split=split, trial=trial, shoe=shoe, side=side, threshold_n=thr,
                            stage=st_name, checkpoint="human", signal="ankle_coord_deg", mode=mode,
                            n_strides=len(c), curve=np.mean(c, axis=0),
                        )
                    )
        else:
            skey = (fpath, trial)
            if skey not in sim_cache:
                sim_cache[skey] = audit.fk_live_rollout_signals(Path(fpath), trial, scales[subj], zero_hull)
            sigs, fz_all = sim_cache[skey]
            curves = audit.resample_stance_curves(sigs["ankle_coord_deg"][:, side_i], fz_all[:, side_i], ev_list, thr)
            if len(curves) < audit.MIN_STRIDES_PER_TRIAL:
                continue
            for mode, c in (("absolute", curves), ("excursion", audit.to_excursion(curves))):
                trial_rows.append(
                    audit._make_trial_row(
                        subject=subj, split=split, trial=trial, shoe=shoe, side=side, threshold_n=thr,
                        stage="live_contact", checkpoint=ckpt, signal="ankle_coord_deg", mode=mode,
                        n_strides=len(c), curve=np.mean(c, axis=0),
                    )
                )

    summary_rows = audit.compute_stage_summaries(
        trial_rows, subjects=("F06", "F11"), splits=("held-out",), sides=("right", "left"),
        thresholds=(100, 200), accepted_counts=acc_counts,
    )
    by_k = {
        (r["entity"], r["metric_kind"], r["side"], int(r["threshold_n"]), r["stage"], r["mode"]): r
        for r in summary_rows if r["signal"] == "ankle_coord_deg"
    }
    # Codex held-out right 100 N: V3D D_p50 = +2.72 -> calibrated_v42 = +0.28 -> live_contact = +0.71.
    assert by_k[("F11_minus_F06", "D", "right", 100, "v3d_export", "absolute")]["p50"] == pytest.approx(2.72, abs=0.02)
    assert by_k[("F11_minus_F06", "D", "right", 100, "calibrated_v42", "absolute")]["p50"] == pytest.approx(0.28, abs=0.02)
    assert by_k[("F11_minus_F06", "D", "right", 100, "live_contact", "absolute")]["p50"] == pytest.approx(0.71, abs=0.02)
    # Codex held-out right 100 N F11 excursion: -0.51 (V3D), -3.39 (calibrated_v42), -1.63 (live_contact).
    assert by_k[("F11", "Delta", "right", 100, "v3d_export", "excursion")]["p50"] == pytest.approx(-0.51, abs=0.02)
    assert by_k[("F11", "Delta", "right", 100, "calibrated_v42", "excursion")]["p50"] == pytest.approx(-3.39, abs=0.02)
    assert by_k[("F11", "Delta", "right", 100, "live_contact", "excursion")]["p50"] == pytest.approx(-1.63, abs=0.02)
    # Codex held-out right 200 N: D_p50 = +3.00 -> +0.68 -> +0.76.
    assert by_k[("F11_minus_F06", "D", "right", 200, "v3d_export", "absolute")]["p50"] == pytest.approx(3.00, abs=0.02)
    assert by_k[("F11_minus_F06", "D", "right", 200, "calibrated_v42", "absolute")]["p50"] == pytest.approx(0.68, abs=0.02)
    assert by_k[("F11_minus_F06", "D", "right", 200, "live_contact", "absolute")]["p50"] == pytest.approx(0.76, abs=0.02)
    # F11 held-out left must be explicitly unavailable (<3 accepted human FR3 strides).
    assert not by_k[("F11", "Delta", "left", 100, "calibrated_v42", "absolute")]["available"]
    assert not by_k[("F11_minus_F06", "D", "left", 100, "calibrated_v42", "absolute")]["available"]

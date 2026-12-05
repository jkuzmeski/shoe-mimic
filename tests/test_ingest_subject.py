"""Focused tests for shoe-mount calibration, plantar co-motion, forefoot-striker filtering, and QC in ingest_subject."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ingest_subject import (
    _fit_toe_rest_deg,
    _init_clip_worker,
    _prescribed_replay_clip_qc,
    _process_one_clip,
    _select_calibration_clips,
    _stance_fit_mask,
    _write_subject_plantar_mesh,
)

MAIN_REPO = Path(r"D:\Biomotions\shoemimic")
BASE_FR3_CAL = (
    REPO_ROOT / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
    if (REPO_ROOT / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json").is_file()
    else MAIN_REPO / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
)


def _rot_y_nose_down(deg: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    rf = np.zeros((len(deg), 3, 3), dtype=np.float64)
    rf[:, 0, 0] = c
    rf[:, 0, 2] = s
    rf[:, 1, 1] = 1.0
    rf[:, 2, 0] = -s
    rf[:, 2, 2] = c
    return rf


def test_clip_worker_is_picklable_and_enforces_cpu_only(monkeypatch):
    """Multiprocessing clip workers must be picklable and force CPU-only, single-thread BLAS."""
    import os
    import pickle

    assert pickle.loads(pickle.dumps(_process_one_clip)) is _process_one_clip
    assert pickle.loads(pickle.dumps(_init_clip_worker)) is _init_clip_worker
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    _init_clip_worker()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["OMP_NUM_THREADS"] == "1"


def test_stance_fit_mask_handles_steep_forefoot_striker_without_pushoff_fallback():
    """Steep forefoot strikers (min +3.5°, peak +12.5°, push-off +52°) keep midstance and drop +30..52° push-off."""
    # Two stance bouts of 30 frames each: pitch climbs from 4° -> 12.5° at peak Fz -> 52° at toe-off.
    bout_nd = np.concatenate([np.linspace(4.0, 12.5, 16), np.linspace(13.5, 52.0, 14)])
    bout_fz = np.concatenate([np.linspace(120.0, 1950.0, 16), np.linspace(1850.0, 80.0, 14)])
    nd = np.concatenate([bout_nd, np.zeros(10), bout_nd])
    ref_fz = np.concatenate([bout_fz, np.zeros(10), bout_fz])
    valid = ref_fz > 0.0
    rf = _rot_y_nose_down(nd)
    up_z = rf[:, 2, 2]

    mask = _stance_fit_mask(rf, ref_fz, valid, up_z)
    assert mask.sum() >= 25
    assert float(nd[mask].max()) <= 20.0
    assert not np.any(mask & (nd > 25.0))


def test_select_calibration_clips_balances_trials_and_prefers_clean_foot_rms(tmp_path: Path):
    """Clip selector balances across clean trials (_1, _2) and avoids a high-RMS corrupted trial."""
    clips = []
    for trial, rms_mm in (("Dev3_1", 8.2), ("Dev3_2", 2.6), ("Dev3_3", 2.8)):
        for tag in ("03p5s", "09p5s", "15p5s"):
            cal_p = tmp_path / "calibrated" / "Dev3" / "train" / tag / f"{trial}.npz"
            qc_p = tmp_path / "retargeted" / "Dev3" / "train" / tag / f"{trial}.qc.json"
            cal_p.parent.mkdir(parents=True, exist_ok=True)
            qc_p.parent.mkdir(parents=True, exist_ok=True)
            fz = np.zeros((200, 2), dtype=np.float32)
            fv = np.zeros((200, 2), dtype=bool)
            fz[20:80, 0] = 1500.0
            fv[20:80, 0] = True
            fz[110:170, 1] = 1500.0
            fv[110:170, 1] = True
            np.savez(cal_p, grf_z_n=fz, grf_z_valid=fv)
            qc_p.write_text(
                json.dumps(
                    {"cluster_median_rms_mm_pelvis_r_thigh_shank_foot_l_thigh_shank_foot": [3.0, 1.0, 1.0, rms_mm, 1.0, 1.0, 2.5]}
                ),
                encoding="utf-8",
            )
            clips.append(cal_p)

    selected = _select_calibration_clips(clips, max_clips=4)
    assert len(selected) == 4
    stems = [p.stem for p in selected]
    assert "Dev3_1" not in stems
    assert stems.count("Dev3_2") == 2 and stems.count("Dev3_3") == 2


@pytest.mark.skipif(not BASE_FR3_CAL.is_file(), reason="Base FR3 plantar calibration artifact not present")
def test_rigid_plantar_comotion_eliminates_buried_columns(tmp_path: Path):
    """Co-moving the plantar mesh with a shifted/pitched subject mount preserves neutral gaps with 0 cols < -10 mm."""
    import mujoco
    from muscle_supermimic.assets.robots import mshuman700
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_mshuman700_cfg
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe

    base_cal = json.loads(BASE_FR3_CAL.read_text(encoding="utf-8"))
    bm = base_cal["shoe_mount"]
    if not Path(bm["right_plantar_mesh"]).is_file() or not Path(bm["right_artifact"]).is_file():
        pytest.skip("Referenced FR3 artifact or plantar mesh file missing")

    model = mshuman700.compiled_model(locomotion=True)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)
    model_mtp = get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True).spec_fn().compile()
    neutral_mtp = mujoco.MjData(model_mtp)
    mujoco.mj_forward(model_mtp, neutral_mtp)
    shoe = load_foot_shoe(bm["right_artifact"], "r")

    # Large mount shift mimicking F06/F02 FR3: base pitch=-5°, dz=-8mm -> subject pitch=+2°, dz=-12mm
    subj_off = (0.0, 0.0, -0.012)
    subj_angles = (2.0, 0.0, 0.0)
    moved_mesh = _write_subject_plantar_mesh(
        bm["right_plantar_mesh"],
        tmp_path / "FR3_right_plantar.npz",
        model,
        neutral,
        shoe,
        "r",
        tuple(float(v) for v in bm["right_offset_m"]),
        (float(bm["right_pitch_deg"]), 0.0, 0.0),
        subj_off,
        subj_angles,
    )
    assert moved_mesh is not None and moved_mesh.is_file()

    # Without co-moving, toe slams into -15° clamp with many columns < -10 mm; with co-moving, 0 columns < -10 mm.
    _, unmoved_med, unmoved_diag = _fit_toe_rest_deg(
        model_mtp, neutral_mtp, shoe, "r", bm["right_plantar_mesh"], subj_off, subj_angles[0]
    )
    toe_deg, toe_med, diag = _fit_toe_rest_deg(
        model_mtp, neutral_mtp, shoe, "r", str(moved_mesh), subj_off, subj_angles[0]
    )
    assert unmoved_diag["cols_below_neg10mm"] > 50 or unmoved_med < -8.0
    assert diag["cols_below_neg10mm"] == 0
    assert diag["heel_min_gap_mm"] >= -6.5
    assert abs(toe_med) <= 1.0
    assert -10.0 <= toe_deg <= 0.0


@pytest.mark.skipif(not BASE_FR3_CAL.is_file(), reason="Base FR3 plantar calibration artifact not present")
def test_prescribed_replay_clip_qc_rejects_midstance_penetration_spike(tmp_path: Path):
    """Post-calibration replay QC passes a normal-height clip and rejects one with a 35 mm midstance plunge."""
    from muscle_supermimic.assets.robots import mshuman700
    from muscle_supermimic.assets.robots.model_info import ModelInfo

    base_cal = json.loads(BASE_FR3_CAL.read_text(encoding="utf-8"))
    bm = base_cal["shoe_mount"]
    if not Path(bm["right_plantar_mesh"]).is_file() or not Path(bm["right_artifact"]).is_file():
        pytest.skip("Referenced FR3 artifact or plantar mesh file missing")

    scale = {"mass_kg": 70.0, "pelvis_width_scale": 1.0, "femur_scale": [1.0, 1.0], "tibia_scale": [1.0, 1.0], "foot_scale": [1.0, 1.0]}
    model = mshuman700.compiled_model(locomotion=True, subject_scale=scale)
    info = ModelInfo(model)
    n = 40
    jp = np.zeros((n, len(info.indep_names)), dtype=np.float32)
    rq = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    fz = np.zeros((n, 2), dtype=np.float32)
    fv = np.zeros((n, 2), dtype=bool)
    fz[:, 0] = 700.0
    fv[:, 0] = True

    # Build a clean clip at neutral standing height and a spike clip plunged 35 mm underground.
    rp_ok = np.tile(model.qpos0[:3].astype(np.float32), (n, 1))
    rp_ok[:, 2] += 0.032  # lifts shoe gently onto floor
    rp_spike = rp_ok.copy()
    rp_spike[15:25, 2] -= 0.045

    ok_path = tmp_path / "ok.npz"
    spike_path = tmp_path / "spike.npz"
    for path, rp in ((ok_path, rp_ok), (spike_path, rp_spike)):
        np.savez(
            path,
            root_pos=rp,
            root_quat=rq,
            joint_pos=jp,
            joint_names=np.array(info.indep_names),
            grf_z_n=fz,
            grf_z_valid=fv,
        )

    res = _prescribed_replay_clip_qc(scale, base_cal, [ok_path, spike_path], max_fz_rmse_n=900.0, max_peak_fz_bw=4.5)
    assert res[ok_path]["passed"]
    assert not res[spike_path]["passed"]
    assert res[spike_path]["max_peak_fz_bw"] > 4.5


def test_apply_clip_root_z_shift_is_idempotent(tmp_path: Path):
    """Applying a 1-DOF motion root_z shift multiple times never double-shifts root_pos[:, 2]."""
    from scripts.ingest_subject import _apply_clip_root_z_shift

    clip = tmp_path / "clip.npz"
    rp0 = np.array([[0.0, 0.0, 0.95], [0.1, 0.0, 0.98]], dtype=np.float32)
    np.savez(clip, root_pos=rp0)
    _apply_clip_root_z_shift(clip, -0.010)
    _apply_clip_root_z_shift(clip, -0.010)
    with np.load(clip) as d:
        np.testing.assert_allclose(d["root_pos"][:, 2], rp0[:, 2] - 0.010, atol=1e-6)
        assert float(d["canonical_root_z_shift_m"]) == pytest.approx(-0.010, abs=1e-6)
    _apply_clip_root_z_shift(clip, -0.004)
    with np.load(clip) as d:
        np.testing.assert_allclose(d["root_pos"][:, 2], rp0[:, 2] - 0.004, atol=1e-6)


def test_canonical_zero_warp_mounts_are_symmetric_and_scale_invariant():
    """Canonical FR3 & Dev3 share ONE plantar surface, have zero runtime warp, exact L/R mirror, and 0 cols < -10 mm."""
    import mujoco
    from muscle_supermimic.assets.robots import mshuman700
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, scale_shoe_footprint
    from scripts.ingest_subject import DEFAULT_CANONICAL_MOUNTS, _compute_live_plantar_gaps, _resolve_canonical_mount

    if not DEFAULT_CANONICAL_MOUNTS.is_file():
        pytest.skip("Canonical mounts manifest not present")

    manifest = json.loads(DEFAULT_CANONICAL_MOUNTS.read_text(encoding="utf-8"))
    fr3 = _resolve_canonical_mount(manifest["shoes"]["FR3"])
    dev3 = _resolve_canonical_mount(manifest["shoes"]["Dev3"])

    # Identical shared plantar meshes across all shoe models, zero runtime offset/rotation warp.
    assert fr3["right_plantar_mesh"] == dev3["right_plantar_mesh"]
    assert fr3["left_plantar_mesh"] == dev3["left_plantar_mesh"]
    for m in (fr3, dev3):
        assert m["right_offset_m"] == [0.0, 0.0, 0.0]
        assert m["left_offset_m"] == [0.0, 0.0, 0.0]
        for k in ("right_pitch_deg", "left_pitch_deg", "right_roll_deg", "left_roll_deg", "right_yaw_deg", "left_yaw_deg"):
            assert m[k] == 0.0

    for sf in (0.92, 1.00, 1.15):
        model = mshuman700.compiled_model(locomotion=True, subject_scale=SubjectScale(foot_scale=(sf, sf)))
        neutral = mujoco.MjData(model)
        mujoco.mj_kinematics(model, neutral)
        for m in (fr3, dev3):
            gaps = {}
            for side, prefix in (("r", "right"), ("l", "left")):
                shoe = scale_shoe_footprint(load_foot_shoe(m[f"{prefix}_artifact"], side), sf)
                with np.load(m[f"{prefix}_plantar_mesh"], allow_pickle=False) as pm:
                    g = _compute_live_plantar_gaps(
                        model, neutral, shoe, side,
                        pm["vertices_m"], pm["triangles"], pm["axis_local"],
                        (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, float(m[f"{prefix}_toe_rest_deg"]),
                    )
                valid = g[np.isfinite(g)]
                assert len(valid) > 500
                assert int((valid < -0.010).sum()) == 0
                gaps[prefix] = valid
            # Exact L/R mirror symmetry!
            assert len(gaps["right"]) == len(gaps["left"])
            assert abs(float(np.median(gaps["right"])) - float(np.median(gaps["left"]))) < 1e-4

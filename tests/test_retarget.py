"""MyoFullBody -> MS-Human-700 retargeting: what carries over is exact, what is fitted is reached, and a
retargeted clip is a motion library clip whose feet touch the ground as the source's do."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import TRACKED_BODIES
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib, load_clip
from muscle_supermimic.tasks.tracking.scripts.retarget_myofullbody import (
    FITTED,
    MATCHED,
    Retargeter,
    lowest_foot_point,
)

CLIP = os.path.join(os.path.dirname(__file__), "..", "data", "myofullbody", "walk.npz")
LEGS = ("femur", "tibia", "talus", "calcn", "toes")
ARMS = ("humerus", "ulna", "radius")


@pytest.fixture(scope="module")
def rt():
    return Retargeter()


def _random_source(rt, n, rng, spread=1.0):
    """MyoFullBody poses with every joint uniform in its range shrunk by ``spread`` around 0."""
    info = rt.mf_info
    lo, hi = np.minimum(info.q_lo, 0) * spread, np.maximum(info.q_hi, 0) * spread
    return rng.uniform(lo, hi, (n, len(info.indep_names)))


def test_transferred_joints_turn_segments_alike(rt):
    """Each leg and arm segment turns away from its rest orientation alike in both models (in its own frame),
    for angles inside both models' ranges: the same joints about the same axes."""
    bodies = [f"{b}_{s}" for b in LEGS + ARMS for s in "rl"]
    q_mf = _random_source(rt, 64, np.random.default_rng(0))
    src, dst = rt.src.numpy(), rt.dst.numpy()
    lo = np.maximum(rt.mf_info.q_lo[src], rt.ms_info.q_lo[dst])
    hi = np.minimum(rt.mf_info.q_hi[src], rt.ms_info.q_hi[dst])
    q_mf[:, src] = np.random.default_rng(1).uniform(lo, hi, (len(q_mf), len(src)))
    for n in ("flex_extension", "lat_bending", "axial_rotation"):  # thorax at rest, so the spine fit is exact
        q_mf[:, rt.mf_info.indep_names.index(n)] = 0.0
    q_ms, _ = rt(q_mf)

    def local_turn(m, q):
        kin = SkeletonKinematics(bodies, "cpu", m, dtype=torch.float64)
        n = len(q)
        z, eye = torch.zeros(n, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64).expand(n, 3, 3)
        R = kin.forward(z, eye, z, z, torch.tensor(q), torch.zeros(n, kin.num_q, dtype=torch.float64))[1]
        R0 = kin.forward(z[:1], eye[:1], z[:1], z[:1], *(torch.zeros(1, kin.num_q, dtype=torch.float64),) * 2)[1]
        return R0.transpose(-1, -2) @ R  # world rotation is the root's (identity): segment's turn in its own rest frame

    # 1e-5: the arms hang off the thorax, which the spine fit holds at rest to ~1e-6 rad
    torch.testing.assert_close(local_turn(rt.ms, q_ms), local_turn(rt.mf, q_mf), atol=1e-5, rtol=0)


def test_fit_reaches_thorax_and_hand_flexion(rt):
    """Inside what MS-Human-700's spine and wrist flexion can reach (and with no wrist deviation, which stays
    at 0), the fit reproduces the thorax's rotation, and the hands' up to the ~2 deg between the two models'
    flexion axes."""
    q_mf = _random_source(rt, 32, np.random.default_rng(1), spread=0.25)
    for n in ("deviation_r", "deviation_l"):
        q_mf[:, rt.mf_info.indep_names.index(n)] = 0.0
    q_ms, stats = rt(q_mf)
    for (seg, _), _ in MATCHED:
        assert stats[f"{seg}_deg"].max() < (0.5 if seg == "thoracic12" else 1.0), seg
    fit = q_ms[:, [rt.ms_info.indep_names.index(n) for n in FITTED]]
    lo, hi = rt.lo[rt.fit].numpy(), rt.hi[rt.fit].numpy()
    assert ((fit > lo + 1e-3) & (fit < hi - 1e-3)).all()  # an interior solution, not a limit


@pytest.mark.skipif(not os.path.exists(CLIP), reason="no MuscleMimic clip at data/myofullbody/walk.npz (see README)")
@pytest.mark.parametrize("lock_hands", [False, True])
def test_retargeted_clip(rt, tmp_path, lock_hands):
    fps, p_mf, quat, q_mf = load_clip(CLIP, rt.mf_info, rt.mf_R_off)
    p, q, stats = rt.clip(p_mf, quat, q_mf)
    assert stats["thoracic12_deg"].max() < 0.5 and stats["clamped"] < 0.02
    out = tmp_path / "walk.npz"
    np.savez(out, fps=fps, root_pos=p, root_quat=quat, joint_pos=q, joint_names=np.array(rt.ms_info.indep_names))
    m = mshuman700.compiled_model(lock_hands=lock_hands)
    lib = MotionLib([str(out)], SkeletonKinematics(TRACKED_BODIES, "cpu", m), 0.01, "cpu")
    assert lib.num_frames == len(q) and lib.q.shape[-1] == len(ModelInfo(m).indep_names)
    # the feet touch the ground as in the source
    _, p_ms, quat_ms, q_ms = load_clip(str(out), rt.ms_info, root_offset(rt.ms))
    dz = lowest_foot_point(rt.ms, p_ms, quat_ms, q_ms) - lowest_foot_point(rt.mf, p_mf, quat, q_mf)
    assert abs(np.median(dz)) < 1e-3 and np.quantile(np.abs(dz), 0.99) < 5e-3


def test_import_clip_fixed_mounts_cancel_asymmetric_static_ankle_height(tmp_path, monkeypatch):
    """Fixed shoe_mounts must subtract per-foot sole_z so static ankle center asymmetries cancel."""
    import json
    from types import SimpleNamespace

    import mujoco
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.scripts import import_visual3d

    m = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    n_frames = 6
    fps = 200.0
    t = np.arange(n_frames) / fps

    pelvis_pos = d.xpos[m.body("pelvis").id]
    hip_r, knee_r, ank_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "talus_r"))
    hip_l, knee_l, ank_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "talus_l"))
    fem_r, tib_r, cal_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "calcn_r"))
    fem_l, tib_l, cal_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "calcn_l"))

    clusters = {
        "LASI": pelvis_pos + [0.10, 0.12, 0.02], "RASI": pelvis_pos + [0.10, -0.12, 0.02],
        "LPSI": pelvis_pos + [-0.10, 0.08, 0.02], "RPSI": pelvis_pos + [-0.10, -0.08, 0.02],
        "RTH1": fem_r + [0.05, -0.04, -0.10], "RTH2": fem_r + [-0.05, -0.04, -0.10],
        "RTH3": fem_r + [0.00, -0.06, -0.22], "RTH4": fem_r + [0.04, -0.03, -0.26],
        "RSH1": tib_r + [0.04, -0.03, -0.10], "RSH2": tib_r + [-0.04, -0.03, -0.10],
        "RSH3": tib_r + [0.00, -0.05, -0.22], "RSH4": tib_r + [0.03, -0.02, -0.26],
        "RCAL1": cal_r + [-0.02, 0.00, 0.03], "RCAL2": cal_r + [-0.01, -0.02, 0.00],
        "RCAL3": cal_r + [-0.01, 0.02, 0.00], "RMT1H": cal_r + [0.12, 0.02, 0.00],
        "RMT5H": cal_r + [0.11, -0.03, 0.00],
        "LTH1": fem_l + [0.05, 0.04, -0.10], "LTH2": fem_l + [-0.05, 0.04, -0.10],
        "LTH3": fem_l + [0.00, 0.06, -0.22], "LTH4": fem_l + [0.04, 0.03, -0.26],
        "LSH1": tib_l + [0.04, 0.03, -0.10], "LSH2": tib_l + [-0.04, 0.03, -0.10],
        "LSH3": tib_l + [0.00, 0.05, -0.22], "LSH4": tib_l + [0.03, 0.02, -0.26],
        "LCAL1": cal_l + [-0.02, 0.00, 0.03], "LCAL2": cal_l + [-0.01, 0.02, 0.00],
        "LCAL3": cal_l + [-0.01, -0.02, 0.00], "LMT1H": cal_l + [0.12, -0.02, 0.00],
        "LMT5H": cal_l + [0.11, 0.03, 0.00],
    }
    landmarks = {
        "RLFC": knee_r + [0.0, -0.05, 0.0], "RMFC": knee_r + [0.0, 0.05, 0.0],
        "RLMAL": ank_r + [0.0, -0.04, 0.0], "RMMAL": ank_r + [0.0, 0.04, 0.0],
        "LLFC": knee_l + [0.0, 0.05, 0.0], "LMFC": knee_l + [0.0, -0.05, 0.0],
        "LLMAL": ank_l + [0.0, 0.04, 0.0], "LMMAL": ank_l + [0.0, -0.04, 0.0],
    }
    centers = {"RHIP": hip_r, "RKNEE": knee_r, "RANKLE": ank_r, "LHIP": hip_l, "LKNEE": knee_l, "LANKLE": ank_l}

    def write_v3d(path, spec, rows_xyz):
        srcs = ["", *[ "rec" ] * (3 * len(spec))]
        labs = ["", *[lbl for lbl, _, _ in spec for _ in range(3)]]
        knds = ["", *[knd for _, knd, _ in spec for _ in range(3)]]
        flds = ["", *[fld for _, _, fld in spec for _ in range(3)]]
        cmps = ["ITEM", *(("X", "Y", "Z") * len(spec))]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(rows_xyz, 1):
            lines.append("\t".join([str(i), *(f"{v:.6f}" for v in row.ravel())]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    shoe_r, shoe_l = tmp_path / "r.json", tmp_path / "l.json"
    shoe_r.write_text("{}", encoding="utf-8")
    shoe_l.write_text("{}", encoding="utf-8")
    fake_shoe = SimpleNamespace(column_bed=SimpleNamespace(
        anchor_bottom_m=np.array([[0.0, 0.0, -0.03], [0.12, 0.0, -0.03]]),
        rest_length_m=np.array([0.03, 0.03]),
        top_bonded=np.array([True, True]),
    ))
    monkeypatch.setattr(import_visual3d, "load_foot_shoe", lambda path, side: fake_shoe)

    def make_trial(sub, ankle_bias_r_m):
        tr = tmp_path / sub
        tr.mkdir()
        (tr / "visual3d_manifest.json").write_text(json.dumps({
            "schema": "visual3d_export_manifest_1", "point_rate_hz": fps, "marker_units": "m",
            "time_units": "s", "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0,
        }), encoding="utf-8")
        time_lines = ["\trec", "\tTIME", "\tFRAME_NUMBERS", "\tORIGINAL", "ITEM\t0"] + [f"{i+1}\t{ti:.6f}" for i, ti in enumerate(t)]
        (tr / "motion_time.txt").write_text("\n".join(time_lines) + "\n", encoding="utf-8")
        dyn_spec = [(k, "TARGET", "PROCESSED") for k in clusters]
        st_spec = [(k, "TARGET", "ORIGINAL") for k in (*clusters, *landmarks)]
        mc_spec = [(k, "LINK_MODEL_BASED", "ORIGINAL") for k in centers]
        dyn_rows = np.array([np.array([clusters[k] for k in clusters]) for _ in range(n_frames)])
        mc_rows = np.array([np.array([centers[k] for k in centers]) for _ in range(n_frames)])
        sc = dict(centers)
        sc["RANKLE"] = ank_r + np.array([0.0, 0.0, ankle_bias_r_m])
        write_v3d(tr / "motion_processed_targets.txt", dyn_spec, dyn_rows)
        write_v3d(tr / "static_all_targets.txt", st_spec, np.array([[clusters.get(k, landmarks.get(k)) for k, _, _ in st_spec]]))
        write_v3d(tr / "motion_joint_centers.txt", mc_spec, mc_rows)
        write_v3d(tr / "static_joint_centers.txt", mc_spec, np.array([[sc[k] for k in centers]]))
        return tr

    mounts = ((-0.005, -0.004, -0.008, -5.0, 0.0, 0.0), (-0.005, 0.004, -0.006, -5.0, 0.0, 0.0))
    rep_a = import_visual3d.import_clip(make_trial("t0", 0.0), tmp_path / "a.npz", 0, n_frames, None,
                                        (shoe_r, shoe_l), shoe_mounts=mounts)
    rep_b = import_visual3d.import_clip(make_trial("t1", 0.015), tmp_path / "b.npz", 0, n_frames, None,
                                        (shoe_r, shoe_l), shoe_mounts=mounts)
    assert rep_b["shod_projection"]["standing_sole_z_in_lab_m_right_then_left"][0] - rep_a["shod_projection"]["standing_sole_z_in_lab_m_right_then_left"][0] == pytest.approx(0.015, abs=1e-4)

    info = ModelInfo(m)
    def calcn_z(npz_path):
        with np.load(npz_path, allow_pickle=False) as f:
            names = [str(n) for n in f["joint_names"]]
            col_idx = [info.indep_names.index(n) for n in names]
            d_out = mujoco.MjData(m)
            z = np.empty((len(f["root_pos"]), 2))
            for i, (rp, rq, jp) in enumerate(zip(f["root_pos"], f["root_quat"], f["joint_pos"])):
                rmat = Rotation.from_quat(rq, scalar_first=True).as_matrix() @ root_offset(m).T
                d_out.qpos[:3] = rp
                d_out.qpos[3:7] = Rotation.from_matrix(rmat).as_quat(scalar_first=True)
                q_indep = np.zeros(len(info.indep_names), dtype=np.float64)
                q_indep[col_idx] = jp
                d_out.qpos[7:] = info.full_joint_pos(q_indep)[0]
                mujoco.mj_kinematics(m, d_out)
                z[i] = [d_out.xpos[m.body(f"calcn_{s}").id, 2] for s in ("r", "l")]
        return z

    za, zb = calcn_z(tmp_path / "a.npz"), calcn_z(tmp_path / "b.npz")
    np.testing.assert_allclose(zb[:, 0] - zb[:, 1], za[:, 0] - za[:, 1], atol=5e-4)


def test_calibrate_shoe_objective_uses_balanced_moment_lever_and_peak_guard():
    import inspect
    from types import SimpleNamespace
    from digital_shoe import ShoeMaterial
    from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import _clip_kinematics, evaluate_mount_candidates

    assert inspect.signature(evaluate_mount_candidates).parameters["moment_lever_m"].default == pytest.approx(0.40)
    if not torch.cuda.is_available():
        return
    m = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(m)
    shoe = SimpleNamespace(
        column_bed=SimpleNamespace(
            anchor_bottom_m=np.array([[0.0, 0.0, -0.02]], dtype=np.float32),
            rest_length_m=np.array([0.03], dtype=np.float32),
            area_m2=np.array([0.01], dtype=np.float32),
            neighbors=np.array([[-1, -1, -1, -1]], dtype=np.int32),
            spacing_m=0.01,
            top_bonded=np.array([True], dtype=bool),
        ),
        material=ShoeMaterial(2.0e5, 3.0, 0.5, 0.0),
    )
    n = 12
    z_traj = np.full(n, 0.85, dtype=np.float64)
    z_traj[6] = 0.80  # single sharp downward spike exceeding +150 N at substeps
    clip = {
        "fps": np.array(200.0),
        "root_pos": np.column_stack((np.zeros(n), np.zeros(n), z_traj)),
        "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        "joint_pos": np.zeros((n, len(info.indep_names)), dtype=np.float64),
        "joint_names": np.asarray(info.indep_names),
        "grf_z_n": np.zeros((n, 2), dtype=np.float64),
        "grf_z_valid": np.column_stack((np.ones(n, dtype=bool), np.zeros(n, dtype=bool))),
    }
    kin = [_clip_kinematics(m, info, clip, 0.0005)]
    no_guard = evaluate_mount_candidates(m, shoe, "r", kin, [(0.0, 0.0, -0.02, 0.0)], bf=0.15, nd=0.0, mu=0.8, report_substep_peak=False)[0]
    with_guard = evaluate_mount_candidates(m, shoe, "r", kin, [(0.0, 0.0, -0.02, 0.0)], bf=0.15, nd=0.0, mu=0.8, report_substep_peak=True)[0]
    assert with_guard["substep_max_positive_excess_n"] > 150.0
    assert with_guard["mount_score_n"] > no_guard["mount_score_n"]


def test_cluster_motion_rejects_transient_and_persistent_single_marker_outliers():
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.scripts.import_visual3d import cluster_motion

    static = np.array([
        [-0.02, 0.00, 0.03],
        [-0.01, -0.03, 0.00],
        [-0.01, 0.03, 0.00],
        [0.12, 0.02, 0.00],
        [0.11, -0.03, 0.00],
    ])
    n = 40
    angles = np.linspace(0.0, 0.4, n)
    true_rot = Rotation.from_euler("y", angles[:, None]).as_matrix()
    motion = np.einsum("tij,mj->tmi", true_rot, static)

    # Case 1: transient 60 mm single-marker swap (e.g. F02 Dev3_2 03p5s RCAL2).
    transient = motion.copy()
    transient[15:25, 1, 2] -= 0.060
    rot_t, rms_t = cluster_motion(static, transient)
    ang_err = np.rad2deg(Rotation.from_matrix(rot_t.swapaxes(-1, -2) @ true_rot).magnitude())
    assert ang_err.max() < 1e-4
    assert rms_t.max() < 1e-6

    # Case 2: smooth gradual drift across the [7, 15] mm excess rolloff has continuous weights.
    ramp_m = motion.copy()
    ramp_m[:, 1, 2] -= np.linspace(0.0, 0.060, n)
    rot_r, _ = cluster_motion(static, ramp_m)
    step_deg = np.rad2deg(Rotation.from_matrix(rot_r[:-1].swapaxes(-1, -2) @ rot_r[1:]).magnitude())
    assert step_deg.max() < 3.0

    # Case 3: persistently misplaced single marker across the entire clip (e.g. F18 Dev3_1 RMT1H).
    persistent = motion.copy()
    persistent[:, 3, 2] -= 0.025 + 0.010 * np.sin(np.linspace(0.0, 2.0 * np.pi, n))
    rot_p, rms_p = cluster_motion(static, persistent)
    ang_err_p = np.rad2deg(Rotation.from_matrix(rot_p.swapaxes(-1, -2) @ true_rot).magnitude())
    assert ang_err_p.max() < 1e-4
    assert rms_p.max() < 1e-6

    # Case 4: 2-marker pair swap on a 4-marker cluster must NOT be hidden as a 0-mm 180-deg flip.
    sta4 = np.array([[0.05, 0.04, 0.0], [-0.05, 0.04, 0.0], [0.00, 0.06, -0.12], [0.04, 0.03, -0.16]])
    mot4 = np.tile(sta4, (12, 1, 1))
    mot4[4:7, [0, 1]] = mot4[4:7, [1, 0]]
    _, rms4 = cluster_motion(sta4, mot4)
    assert rms4[4:7].min() > 0.020
    assert rms4[:4].max() < 1e-6 and rms4[7:].max() < 1e-6


def test_import_clip_guards_hip_knee_and_heel_against_marker_swaps(tmp_path, monkeypatch):
    """Pelvis-tracked hip, thigh-tracked knee, and outlier-aware heel prevent velocity/floor spikes."""
    import json
    from types import SimpleNamespace

    import mujoco
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.scripts import import_visual3d

    m = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    n_frames = 30
    fps = 200.0
    t = np.arange(n_frames) / fps

    pelvis_pos = d.xpos[m.body("pelvis").id]
    hip_r, knee_r, ank_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "talus_r"))
    hip_l, knee_l, ank_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "talus_l"))
    fem_r, tib_r, cal_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "calcn_r"))
    fem_l, tib_l, cal_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "calcn_l"))

    clusters = {
        "LASI": pelvis_pos + [0.10, 0.12, 0.02], "RASI": pelvis_pos + [0.10, -0.12, 0.02],
        "LPSI": pelvis_pos + [-0.10, 0.08, 0.02], "RPSI": pelvis_pos + [-0.10, -0.08, 0.02],
        "RTH1": fem_r + [0.05, -0.04, -0.10], "RTH2": fem_r + [-0.05, -0.04, -0.10],
        "RTH3": fem_r + [0.00, -0.06, -0.22], "RTH4": fem_r + [0.04, -0.03, -0.26],
        "RSH1": tib_r + [0.04, -0.03, -0.10], "RSH2": tib_r + [-0.04, -0.03, -0.10],
        "RSH3": tib_r + [0.00, -0.05, -0.22], "RSH4": tib_r + [0.03, -0.02, -0.26],
        "RCAL1": cal_r + [-0.02, 0.00, 0.03], "RCAL2": cal_r + [-0.01, -0.02, 0.00],
        "RCAL3": cal_r + [-0.01, 0.02, 0.00], "RMT1H": cal_r + [0.12, 0.02, 0.00],
        "RMT5H": cal_r + [0.11, -0.03, 0.00],
        "LTH1": fem_l + [0.05, 0.04, -0.10], "LTH2": fem_l + [-0.05, 0.04, -0.10],
        "LTH3": fem_l + [0.00, 0.06, -0.22], "LTH4": fem_l + [0.04, 0.03, -0.26],
        "LSH1": tib_l + [0.04, 0.03, -0.10], "LSH2": tib_l + [-0.04, 0.03, -0.10],
        "LSH3": tib_l + [0.00, 0.05, -0.22], "LSH4": tib_l + [0.03, 0.02, -0.26],
        "LCAL1": cal_l + [-0.02, 0.00, 0.03], "LCAL2": cal_l + [-0.01, 0.02, 0.00],
        "LCAL3": cal_l + [-0.01, -0.02, 0.00], "LMT1H": cal_l + [0.12, -0.02, 0.00],
        "LMT5H": cal_l + [0.11, 0.03, 0.00],
    }
    landmarks = {
        "RLFC": knee_r + [0.0, -0.05, 0.0], "RMFC": knee_r + [0.0, 0.05, 0.0],
        "RLMAL": ank_r + [0.0, -0.04, 0.0], "RMMAL": ank_r + [0.0, 0.04, 0.0],
        "LLFC": knee_l + [0.0, 0.05, 0.0], "LMFC": knee_l + [0.0, -0.05, 0.0],
        "LLMAL": ank_l + [0.0, 0.04, 0.0], "LMMAL": ank_l + [0.0, -0.04, 0.0],
    }
    centers = {"RHIP": hip_r, "RKNEE": knee_r, "RANKLE": ank_r, "LHIP": hip_l, "LKNEE": knee_l, "LANKLE": ank_l}
    cluster_keys = list(clusters)
    center_keys = list(centers)

    def write_v3d(path, spec, rows_xyz):
        srcs = ["", *["rec"] * (3 * len(spec))]
        labs = ["", *[lbl for lbl, _, _ in spec for _ in range(3)]]
        knds = ["", *[knd for _, knd, _ in spec for _ in range(3)]]
        flds = ["", *[fld for _, _, fld in spec for _ in range(3)]]
        cmps = ["ITEM", *(("X", "Y", "Z") * len(spec))]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(rows_xyz, 1):
            lines.append("\t".join([str(i), *(f"{v:.6f}" for v in row.ravel())]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    shoe_r, shoe_l = tmp_path / "r.json", tmp_path / "l.json"
    shoe_r.write_text("{}", encoding="utf-8")
    shoe_l.write_text("{}", encoding="utf-8")
    fake_shoe = SimpleNamespace(column_bed=SimpleNamespace(
        anchor_bottom_m=np.array([[0.0, 0.0, -0.03], [0.12, 0.0, -0.03]]),
        rest_length_m=np.array([0.03, 0.03]),
        top_bonded=np.array([True, True]),
    ))
    monkeypatch.setattr(import_visual3d, "load_foot_shoe", lambda path, side: fake_shoe)

    tr = tmp_path / "swap_trial"
    tr.mkdir()
    (tr / "visual3d_manifest.json").write_text(json.dumps({
        "schema": "visual3d_export_manifest_1", "point_rate_hz": fps, "marker_units": "m",
        "time_units": "s", "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0,
    }), encoding="utf-8")
    time_lines = ["\trec", "\tTIME", "\tFRAME_NUMBERS", "\tORIGINAL", "ITEM\t0"] + [f"{i+1}\t{ti:.6f}" for i, ti in enumerate(t)]
    (tr / "motion_time.txt").write_text("\n".join(time_lines) + "\n", encoding="utf-8")

    dyn_rows = np.tile(np.array([clusters[k] for k in cluster_keys]), (n_frames, 1, 1))
    mc_rows = np.tile(np.array([centers[k] for k in center_keys]), (n_frames, 1, 1))
    # 1) RHIP soft-tissue drift past 80 mm (previously triggered a 60 mm binary teleport).
    mc_rows[:, center_keys.index("RHIP"), 0] += 0.085 * np.sin(np.linspace(0.0, np.pi, n_frames))
    # 2) LSH two-marker swap + 200 mm LKNEE teleport on frames 12..17.
    lsh1, lsh3 = cluster_keys.index("LSH1"), cluster_keys.index("LSH3")
    dyn_rows[12:18, [lsh1, lsh3]] = dyn_rows[12:18, [lsh3, lsh1]]
    mc_rows[12:18, center_keys.index("LKNEE"), 2] -= 0.200
    # 3) RCAL2 lower-heel marker swaps 60 mm underground on frames 12..17 (as on F02 Dev3_2 03p5s).
    dyn_rows[12:18, cluster_keys.index("RCAL2"), 2] -= 0.060

    dyn_spec = [(k, "TARGET", "PROCESSED") for k in cluster_keys]
    st_spec = [(k, "TARGET", "ORIGINAL") for k in (*cluster_keys, *landmarks)]
    mc_spec = [(k, "LINK_MODEL_BASED", "ORIGINAL") for k in center_keys]
    write_v3d(tr / "motion_processed_targets.txt", dyn_spec, dyn_rows)
    write_v3d(tr / "static_all_targets.txt", st_spec, np.array([[clusters.get(k, landmarks.get(k)) for k, _, _ in st_spec]]))
    write_v3d(tr / "motion_joint_centers.txt", mc_spec, mc_rows)
    write_v3d(tr / "static_joint_centers.txt", mc_spec, np.array([[centers[k] for k in center_keys]]))

    out_npz = tmp_path / "swap.npz"
    import_visual3d.import_clip(tr, out_npz, 0, n_frames, None, (shoe_r, shoe_l))
    with np.load(out_npz, allow_pickle=False) as f:
        rp, rq, jp = f["root_pos"], f["root_quat"], f["joint_pos"]
        jnames = [str(n) for n in f["joint_names"]]
    rv = np.linalg.norm(np.diff(rp, axis=0) * fps, axis=-1)
    dq = np.rad2deg(np.abs(np.diff(jp, axis=0) * fps))
    # Root speed should stay close to the 3.0 m/s belt speed (no 60 mm hip-guard teleport).
    assert rv.max() < 3.6
    # Knee and leg joints should remain smooth despite LSH swap + 200 mm LKNEE teleport.
    assert dq.max() < 200.0
    # Right calcaneus z should stay level despite RCAL2 plunging 60 mm underground.
    info = ModelInfo(m)
    col_idx = [info.indep_names.index(n) for n in jnames]
    d_out = mujoco.MjData(m)
    z_r = np.empty(n_frames)
    for i in range(n_frames):
        rmat = Rotation.from_quat(rq[i], scalar_first=True).as_matrix() @ root_offset(m).T
        d_out.qpos[:3] = rp[i]
        d_out.qpos[3:7] = Rotation.from_matrix(rmat).as_quat(scalar_first=True)
        q_indep = np.zeros(len(info.indep_names), dtype=np.float64)
        q_indep[col_idx] = jp[i]
        d_out.qpos[7:] = info.full_joint_pos(q_indep)[0]
        mujoco.mj_kinematics(m, d_out)
        z_r[i] = d_out.xpos[m.body("calcn_r").id, 2]
    assert np.ptp(z_r) < 0.005


def test_zero_slip_reference_bridges_stance_segments_smoothly():
    from types import SimpleNamespace

    from muscle_supermimic.tasks.tracking.scripts.calibrate_shoe import zero_slip_reference

    m = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(m)
    shoe = SimpleNamespace(
        column_bed=SimpleNamespace(
            anchor_bottom_m=np.array([[-0.08, 0.0, 0.0], [0.08, 0.0, 0.0]]),
            rest_length_m=np.array([0.03, 0.03]),
            top_bonded=np.array([True, True]),
        )
    )
    fps = 200.0
    n = 120
    t = np.arange(n) / fps
    root_pos = np.zeros((n, 3), dtype=np.float64)
    # Two stance phases (frames 15..50 and 65..100) separated by a 14-frame flight gap,
    # with an artificial +0.6 m/s forward slide during stance.
    root_pos[:, 0] = 0.6 * t
    root_pos[:, 2] = 1.05
    root_pos[15:51, 2] = 0.85
    root_pos[65:101, 2] = 0.85
    grf_valid = np.zeros((n, 2), dtype=bool)
    grf_valid[15:51, 0] = True
    grf_valid[65:101, 1] = True
    motion = {
        "fps": np.array(fps),
        "root_pos": root_pos,
        "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        "joint_pos": np.zeros((n, len(info.indep_names)), dtype=np.float64),
        "joint_names": np.asarray(info.indep_names),
        "grf_z_valid": grf_valid,
    }
    mounts = {"r": ((0.0, 0.0, -0.05), 0.0), "l": ((0.0, 0.0, -0.05), 0.0)}
    fixed, rep = zero_slip_reference(motion, {"r": shoe, "l": shoe}, mounts, contact_band_m=0.1, model=m)
    assert rep["before_stance_slip_rms_mps"]["r"][0] > 0.5
    assert rep["after_stance_slip_rms_mps"]["r"][0] < 0.12
    assert rep["after_stance_slip_rms_mps"]["l"][0] < 0.12
    # Check C1 smoothness across stance edges and flight bridge: no sharp 1-frame velocity step.
    vx = np.diff(fixed["root_pos"][:, 0]) * fps
    dvx = np.abs(np.diff(vx))
    assert dvx.max() < 0.45


def test_import_clip_shod_datum_and_pelvis_slouch_invariance(tmp_path, monkeypatch):
    """Shod projection must preserve leg length (no barefoot-datum squat) and be invariant to static pelvis slouch."""
    import json
    from types import SimpleNamespace

    import mujoco
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.scripts import import_visual3d

    m = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    n_frames = 8
    fps = 200.0
    t = np.arange(n_frames) / fps

    pelvis_pos = d.xpos[m.body("pelvis").id]
    hip_r, knee_r, ank_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "talus_r"))
    hip_l, knee_l, ank_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "talus_l"))
    fem_r, tib_r, cal_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "calcn_r"))
    fem_l, tib_l, cal_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "calcn_l"))

    clusters = {
        "LASI": pelvis_pos + [0.10, 0.12, 0.02], "RASI": pelvis_pos + [0.10, -0.12, 0.02],
        "LPSI": pelvis_pos + [-0.10, 0.08, 0.02], "RPSI": pelvis_pos + [-0.10, -0.08, 0.02],
        "RTH1": fem_r + [0.05, -0.04, -0.10], "RTH2": fem_r + [-0.05, -0.04, -0.10],
        "RTH3": fem_r + [0.00, -0.06, -0.22], "RTH4": fem_r + [0.04, -0.03, -0.26],
        "RSH1": tib_r + [0.04, -0.03, -0.10], "RSH2": tib_r + [-0.04, -0.03, -0.10],
        "RSH3": tib_r + [0.00, -0.05, -0.22], "RSH4": tib_r + [0.03, -0.02, -0.26],
        "RCAL1": cal_r + [-0.02, 0.00, 0.03], "RCAL2": cal_r + [-0.01, -0.02, 0.00],
        "RCAL3": cal_r + [-0.01, 0.02, 0.00], "RMT1H": cal_r + [0.12, 0.02, 0.00],
        "RMT5H": cal_r + [0.11, -0.03, 0.00],
        "LTH1": fem_l + [0.05, 0.04, -0.10], "LTH2": fem_l + [-0.05, 0.04, -0.10],
        "LTH3": fem_l + [0.00, 0.06, -0.22], "LTH4": fem_l + [0.04, 0.03, -0.26],
        "LSH1": tib_l + [0.04, 0.03, -0.10], "LSH2": tib_l + [-0.04, 0.03, -0.10],
        "LSH3": tib_l + [0.00, 0.05, -0.22], "LSH4": tib_l + [0.03, 0.02, -0.26],
        "LCAL1": cal_l + [-0.02, 0.00, 0.03], "LCAL2": cal_l + [-0.01, 0.02, 0.00],
        "LCAL3": cal_l + [-0.01, -0.02, 0.00], "LMT1H": cal_l + [0.12, -0.02, 0.00],
        "LMT5H": cal_l + [0.11, 0.03, 0.00],
    }
    landmarks = {
        "RLFC": knee_r + [0.0, -0.05, 0.0], "RMFC": knee_r + [0.0, 0.05, 0.0],
        "RLMAL": ank_r + [0.0, -0.04, 0.0], "RMMAL": ank_r + [0.0, 0.04, 0.0],
        "LLFC": knee_l + [0.0, 0.05, 0.0], "LMFC": knee_l + [0.0, -0.05, 0.0],
        "LLMAL": ank_l + [0.0, 0.04, 0.0], "LMMAL": ank_l + [0.0, -0.04, 0.0],
    }
    centers = {"RHIP": hip_r, "RKNEE": knee_r, "RANKLE": ank_r, "LHIP": hip_l, "LKNEE": knee_l, "LANKLE": ank_l}

    def write_v3d(path, spec, rows_xyz):
        srcs = ["", *["rec"] * (3 * len(spec))]
        labs = ["", *[lbl for lbl, _, _ in spec for _ in range(3)]]
        knds = ["", *[knd for _, knd, _ in spec for _ in range(3)]]
        flds = ["", *[fld for _, _, fld in spec for _ in range(3)]]
        cmps = ["ITEM", *(("X", "Y", "Z") * len(spec))]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(rows_xyz, 1):
            lines.append("\t".join([str(i), *(f"{v:.6f}" for v in row.ravel())]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    shoe_r, shoe_l = tmp_path / "r.json", tmp_path / "l.json"
    shoe_r.write_text("{}", encoding="utf-8")
    shoe_l.write_text("{}", encoding="utf-8")
    # 35 mm thick shoe stack below calcn
    fake_shoe = SimpleNamespace(column_bed=SimpleNamespace(
        anchor_bottom_m=np.array([[0.0, 0.0, -0.035], [0.12, 0.0, -0.035]]),
        rest_length_m=np.array([0.035, 0.035]),
        top_bonded=np.array([True, True]),
    ))
    monkeypatch.setattr(import_visual3d, "load_foot_shoe", lambda path, side: fake_shoe)

    def make_trial(sub, stack_z_m, pelvis_slouch_deg, pelvis_roll_deg):
        tr = tmp_path / sub
        tr.mkdir()
        (tr / "visual3d_manifest.json").write_text(json.dumps({
            "schema": "visual3d_export_manifest_1", "point_rate_hz": fps, "marker_units": "m",
            "time_units": "s", "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0,
        }), encoding="utf-8")
        time_lines = ["\trec", "\tTIME", "\tFRAME_NUMBERS", "\tORIGINAL", "ITEM\t0"] + [f"{i+1}\t{ti:.6f}" for i, ti in enumerate(t)]
        (tr / "motion_time.txt").write_text("\n".join(time_lines) + "\n", encoding="utf-8")
        dyn_spec = [(k, "TARGET", "PROCESSED") for k in clusters]
        st_spec = [(k, "TARGET", "ORIGINAL") for k in (*clusters, *landmarks)]
        mc_spec = [(k, "LINK_MODEL_BASED", "ORIGINAL") for k in centers]
        dz = np.array([0.0, 0.0, stack_z_m])
        # Dynamic motion: upright standing shifted up by stack_z_m
        dyn_rows = np.array([np.array([clusters[k] + dz for k in clusters]) for _ in range(n_frames)])
        mc_rows = np.array([np.array([centers[k] + dz for k in centers]) for _ in range(n_frames)])
        # Static: rotate pelvis markers + hip centers about pelvis_pos by (pelvis_slouch_deg, pelvis_roll_deg)
        r_slouch = Rotation.from_euler("yx", [pelvis_slouch_deg, pelvis_roll_deg], degrees=True).as_matrix()
        st_clusters = {k: v + dz for k, v in clusters.items()}
        for pk in import_visual3d.PELVIS:
            st_clusters[pk] = (pelvis_pos + dz) + r_slouch @ (clusters[pk] - pelvis_pos)
        st_centers = {k: v + dz for k, v in centers.items()}
        for hk in ("RHIP", "LHIP"):
            st_centers[hk] = (pelvis_pos + dz) + r_slouch @ (centers[hk] - pelvis_pos)
        st_landmarks = {k: v + dz for k, v in landmarks.items()}
        write_v3d(tr / "motion_processed_targets.txt", dyn_spec, dyn_rows)
        write_v3d(tr / "static_all_targets.txt", st_spec, np.array([[st_clusters.get(k, st_landmarks.get(k)) for k, _, _ in st_spec]]))
        write_v3d(tr / "motion_joint_centers.txt", mc_spec, mc_rows)
        write_v3d(tr / "static_joint_centers.txt", mc_spec, np.array([[st_centers[k] for k in centers]]))
        return tr

    tr_upright = make_trial("upright", 0.035, 0.0, 0.0)
    tr_slouch = make_trial("slouch", 0.035, 12.0, -3.0)
    neutral = import_visual3d.estimate_static_pelvis_tilt_roll_deg(tr_upright)
    assert neutral == pytest.approx((0.0, 0.0), abs=1e-4)

    import_visual3d.import_clip(tr_upright, tmp_path / "up.npz", 0, n_frames, None, (shoe_r, shoe_l), pelvis_neutral_tilt_roll_deg=neutral)
    import_visual3d.import_clip(tr_slouch, tmp_path / "sl.npz", 0, n_frames, None, (shoe_r, shoe_l), pelvis_neutral_tilt_roll_deg=neutral)

    du = np.load(tmp_path / "up.npz", allow_pickle=True)
    ds = np.load(tmp_path / "sl.npz", allow_pickle=True)
    jnames = [str(n) for n in du["joint_names"]]
    # 1. No barefoot-datum squat: straight standing legs remain straight (< 2 deg knee flexion).
    assert np.rad2deg(du["joint_pos"][:, jnames.index("knee_angle_r")]).max() < 2.0
    assert np.rad2deg(du["joint_pos"][:, jnames.index("knee_angle_l")]).max() < 2.0
    # 2. Static pelvis slouch (+12 deg pitch, -3 deg roll) leaves dynamic root_quat and joints invariant.
    q_err = np.rad2deg(Rotation.from_matrix(
        Rotation.from_quat(du["root_quat"], scalar_first=True).as_matrix().swapaxes(-1, -2)
        @ Rotation.from_quat(ds["root_quat"], scalar_first=True).as_matrix()
    ).magnitude())
    assert q_err.max() < 0.1
    np.testing.assert_allclose(ds["joint_pos"], du["joint_pos"], atol=1e-2)


def test_import_clip_consensus_shod_ground_offset_prevents_ankle_marker_pelvis_leakage(tmp_path, monkeypatch):
    """Consensus shod_ground_offset_m must prevent per-trial static ankle marker jumps from shifting pelvis Z."""
    import json
    from types import SimpleNamespace

    import mujoco

    from muscle_supermimic.tasks.tracking.scripts import import_visual3d

    m = mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    n_frames = 8
    fps = 200.0
    t = np.arange(n_frames) / fps

    pelvis_pos = d.xpos[m.body("pelvis").id]
    hip_r, knee_r, ank_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "talus_r"))
    hip_l, knee_l, ank_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "talus_l"))
    fem_r, tib_r, cal_r = (d.xpos[m.body(b).id] for b in ("femur_r", "tibia_r", "calcn_r"))
    fem_l, tib_l, cal_l = (d.xpos[m.body(b).id] for b in ("femur_l", "tibia_l", "calcn_l"))

    clusters = {
        "LASI": pelvis_pos + [0.10, 0.12, 0.02], "RASI": pelvis_pos + [0.10, -0.12, 0.02],
        "LPSI": pelvis_pos + [-0.10, 0.08, 0.02], "RPSI": pelvis_pos + [-0.10, -0.08, 0.02],
        "RTH1": fem_r + [0.05, -0.04, -0.10], "RTH2": fem_r + [-0.05, -0.04, -0.10],
        "RTH3": fem_r + [0.00, -0.06, -0.22], "RTH4": fem_r + [0.04, -0.03, -0.26],
        "RSH1": tib_r + [0.04, -0.03, -0.10], "RSH2": tib_r + [-0.04, -0.03, -0.10],
        "RSH3": tib_r + [0.00, -0.05, -0.22], "RSH4": tib_r + [0.03, -0.02, -0.26],
        "RCAL1": cal_r + [-0.02, 0.00, 0.03], "RCAL2": cal_r + [-0.01, -0.02, 0.00],
        "RCAL3": cal_r + [-0.01, 0.02, 0.00], "RMT1H": cal_r + [0.12, 0.02, 0.00],
        "RMT5H": cal_r + [0.11, -0.03, 0.00],
        "LTH1": fem_l + [0.05, 0.04, -0.10], "LTH2": fem_l + [-0.05, 0.04, -0.10],
        "LTH3": fem_l + [0.00, 0.06, -0.22], "LTH4": fem_l + [0.04, 0.03, -0.26],
        "LSH1": tib_l + [0.04, 0.03, -0.10], "LSH2": tib_l + [-0.04, 0.03, -0.10],
        "LSH3": tib_l + [0.00, 0.05, -0.22], "LSH4": tib_l + [0.03, 0.02, -0.26],
        "LCAL1": cal_l + [-0.02, 0.00, 0.03], "LCAL2": cal_l + [-0.01, 0.02, 0.00],
        "LCAL3": cal_l + [-0.01, -0.02, 0.00], "LMT1H": cal_l + [0.12, -0.02, 0.00],
        "LMT5H": cal_l + [0.11, 0.03, 0.00],
    }
    landmarks = {
        "RLFC": knee_r + [0.0, -0.05, 0.0], "RMFC": knee_r + [0.0, 0.05, 0.0],
        "RLMAL": ank_r + [0.0, -0.04, 0.0], "RMMAL": ank_r + [0.0, 0.04, 0.0],
        "LLFC": knee_l + [0.0, 0.05, 0.0], "LMFC": knee_l + [0.0, -0.05, 0.0],
        "LLMAL": ank_l + [0.0, 0.04, 0.0], "LMMAL": ank_l + [0.0, -0.04, 0.0],
    }
    centers = {"RHIP": hip_r, "RKNEE": knee_r, "RANKLE": ank_r, "LHIP": hip_l, "LKNEE": knee_l, "LANKLE": ank_l}

    def write_v3d(path, spec, rows_xyz):
        srcs = ["", *["rec"] * (3 * len(spec))]
        labs = ["", *[lbl for lbl, _, _ in spec for _ in range(3)]]
        knds = ["", *[knd for _, knd, _ in spec for _ in range(3)]]
        flds = ["", *[fld for _, _, fld in spec for _ in range(3)]]
        cmps = ["ITEM", *(("X", "Y", "Z") * len(spec))]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(rows_xyz, 1):
            lines.append("\t".join([str(i), *(f"{v:.6f}" for v in row.ravel())]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    shoe_r, shoe_l = tmp_path / "r.json", tmp_path / "l.json"
    shoe_r.write_text("{}", encoding="utf-8")
    shoe_l.write_text("{}", encoding="utf-8")
    stack_holder = [0.035]
    monkeypatch.setattr(
        import_visual3d,
        "load_foot_shoe",
        lambda path, side: SimpleNamespace(column_bed=SimpleNamespace(
            anchor_bottom_m=np.array([[0.0, 0.0, -stack_holder[0]], [0.12, 0.0, -stack_holder[0]]]),
            rest_length_m=np.array([stack_holder[0], stack_holder[0]]),
            top_bonded=np.array([True, True]),
        )),
    )

    def make_trial(sub, stack_z_m, static_ankle_bias_m):
        tr = tmp_path / sub
        tr.mkdir()
        (tr / "visual3d_manifest.json").write_text(json.dumps({
            "schema": "visual3d_export_manifest_1", "point_rate_hz": fps, "marker_units": "m",
            "time_units": "s", "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0,
        }), encoding="utf-8")
        time_lines = ["\trec", "\tTIME", "\tFRAME_NUMBERS", "\tORIGINAL", "ITEM\t0"] + [f"{i+1}\t{ti:.6f}" for i, ti in enumerate(t)]
        (tr / "motion_time.txt").write_text("\n".join(time_lines) + "\n", encoding="utf-8")
        dyn_spec = [(k, "TARGET", "PROCESSED") for k in clusters]
        st_spec = [(k, "TARGET", "ORIGINAL") for k in (*clusters, *landmarks)]
        mc_spec = [(k, "LINK_MODEL_BASED", "ORIGINAL") for k in centers]
        dz = np.array([0.0, 0.0, stack_z_m])
        dyn_rows = np.array([np.array([clusters[k] + dz for k in clusters]) for _ in range(n_frames)])
        mc_rows = np.array([np.array([centers[k] + dz for k in centers]) for _ in range(n_frames)])
        sc = {k: v + dz for k, v in centers.items()}
        sc["RANKLE"] = sc["RANKLE"] + np.array([0.0, 0.0, static_ankle_bias_m])
        sc["LANKLE"] = sc["LANKLE"] + np.array([0.0, 0.0, static_ankle_bias_m])
        st_all = {k: v + dz for k, v in {**clusters, **landmarks}.items()}
        for mk in ("RLMAL", "RMMAL", "LLMAL", "LMMAL"):
            st_all[mk] = st_all[mk] + np.array([0.0, 0.0, static_ankle_bias_m])
        write_v3d(tr / "motion_processed_targets.txt", dyn_spec, dyn_rows)
        write_v3d(tr / "static_all_targets.txt", st_spec, np.array([[st_all[k] for k, _, _ in st_spec]]))
        write_v3d(tr / "motion_joint_centers.txt", mc_spec, mc_rows)
        write_v3d(tr / "static_joint_centers.txt", mc_spec, np.array([[sc[k] for k in centers]]))
        return tr

    tr_base = make_trial("base", 0.035, 0.0)
    tr_bias = make_trial("bias_12mm", 0.035, 0.012)
    soles_base = import_visual3d.estimate_static_shod_ground_offset_m(tr_base, (shoe_r, shoe_l))
    consensus_sgo = float(np.median(soles_base))

    # Real +10 mm thicker shoe (both body & shoe stack +10 mm) cancels out of sole_z identically.
    tr_thick = make_trial("thick_45mm", 0.045, 0.0)
    stack_holder[0] = 0.045
    soles_thick = import_visual3d.estimate_static_shod_ground_offset_m(tr_thick, (shoe_r, shoe_l))
    assert np.median(soles_thick) == pytest.approx(consensus_sgo, abs=1e-5)
    stack_holder[0] = 0.035

    rep_a = import_visual3d.import_clip(
        tr_base, tmp_path / "base.npz", 0, n_frames, None, (shoe_r, shoe_l), shod_ground_offset_m=consensus_sgo
    )
    rep_b = import_visual3d.import_clip(
        tr_bias, tmp_path / "bias.npz", 0, n_frames, None, (shoe_r, shoe_l), shod_ground_offset_m=consensus_sgo
    )
    assert rep_b["shod_projection"]["shod_ground_offset_source"] == "consensus"
    da = np.load(tmp_path / "base.npz", allow_pickle=False)
    db = np.load(tmp_path / "bias.npz", allow_pickle=False)
    # Pelvis Z and leg joint angles remain invariant to the +12 mm static ankle-marker jump.
    np.testing.assert_allclose(db["root_pos"][:, 2], da["root_pos"][:, 2], atol=5e-4)
    np.testing.assert_allclose(db["joint_pos"], da["joint_pos"], atol=5e-3)


def test_extract_mtp_angles_mirrors_single_side_missing_toe_at_half_stride(tmp_path):
    """When one side lacks a toe marker (e.g. F08 Dev3 RTOE), mirror the contralateral MTP at half-stride."""
    from scipy.spatial.transform import Rotation

    from muscle_supermimic.tasks.tracking.scripts.import_visual3d import _extract_mtp_angles_from_toe_markers

    fps = 200.0
    stride_frames = 140
    n = 3 * stride_frames
    half_stride = stride_frames // 2
    t = np.arange(n)

    # Static foot clusters (CAL1, CAL2, CAL3, MT1H, MT5H) in world (+X fwd, +Y left, +Z up).
    sf_r = np.array([[-0.02, -0.10, 0.03], [-0.01, -0.12, 0.0], [-0.01, -0.08, 0.0], [0.12, -0.08, 0.0], [0.11, -0.13, 0.0]])
    sf_l = np.array([[-0.02, 0.10, 0.03], [-0.01, 0.08, 0.0], [-0.01, 0.12, 0.0], [0.12, 0.12, 0.0], [0.11, 0.07, 0.0]])
    ball_l = 0.5 * (sf_l[3] + sf_l[4])
    ltoe_s = ball_l + np.array([0.08, 0.0, 0.0])

    # Anti-phase sagittal foot pitching (half-stride = 70 frames).
    phase = 2.0 * np.pi * t / stride_frames
    pitch_r = 0.45 * np.sin(phase)
    pitch_l = 0.45 * np.sin(phase + np.pi)
    rot_r = Rotation.from_euler("y", pitch_r[:, None]).as_matrix()
    rot_l = Rotation.from_euler("y", pitch_l[:, None]).as_matrix()
    dyn_r = np.einsum("tij,mj->tmi", rot_r, sf_r)
    dyn_l = np.einsum("tij,mj->tmi", rot_l, sf_l)

    # Left toe dorsiflexes with a -8 deg running offset + periodic -6 deg push-off wave (right toe missing).
    rel_l_true = np.deg2rad(-8.0 - 6.0 * np.sin(phase + np.pi))
    ax_l = (sf_l[4] - sf_l[3])
    ax_l = ax_l / np.linalg.norm(ax_l)
    r_toe_l = Rotation.from_rotvec(rel_l_true[:, None] * ax_l[None, :]).as_matrix()
    toe_rel_l = np.einsum("tij,j->ti", r_toe_l, ltoe_s - ball_l)
    ltoe_d = np.einsum("tij,j->ti", rot_l, ball_l) + np.einsum("tij,tj->ti", rot_l, toe_rel_l)

    def write_toe(path, folder, rows_ltoe):
        srcs = ["", "rec", "rec", "rec"]
        labs = ["", "LTOE", "LTOE", "LTOE"]
        knds = ["", "TARGET", "TARGET", "TARGET"]
        flds = ["", folder, folder, folder]
        cmps = ["ITEM", "X", "Y", "Z"]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(rows_ltoe, 1):
            lines.append(f"{i}\t{row[0]:.6f}\t{row[1]:.6f}\t{row[2]:.6f}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_toe(tmp_path / "static_all_targets.txt", "ORIGINAL", [ltoe_s])
    write_toe(tmp_path / "motion_processed_targets.txt", "PROCESSED", ltoe_d)

    mtp = _extract_mtp_angles_from_toe_markers(
        tmp_path,
        slice(0, n),
        np.eye(3),
        [sf_r, sf_l],
        [dyn_r, dyn_l],
        [np.ones((n, 5)), np.ones((n, 5))],
        [rot_r, rot_l],
        (-19.25, -19.25),
        fps=fps,
    )
    assert mtp is not None
    mtp_deg = np.rad2deg(mtp)
    # Zero L/R median step (both around -27.25 deg, NOT -19.25 vs -27.25).
    assert abs(np.median(mtp_deg[:, 0]) - np.median(mtp_deg[:, 1])) < 0.3
    assert np.median(mtp_deg[:, 0]) == pytest.approx(-27.25, abs=0.5)
    # Right MTP is half-stride shifted relative to Left MTP (anti-phase, matching right foot pitch).
    corr_half = float(np.corrcoef(mtp_deg[:-half_stride, 0], mtp_deg[half_stride:, 1])[0, 1])
    corr_zero = float(np.corrcoef(mtp_deg[:, 0], mtp_deg[:, 1])[0, 1])
    assert corr_half > 0.98
    assert corr_zero < -0.90


def test_calibrate_horizontal_shear_detects_2x_gain_and_removes_dc_tare():
    """2x hardware horizontal amplifier gain and steady-state DC tare offset are cleanly calibrated."""
    from scripts.prepare_grf_reference import _calibrate_horizontal_shear

    hz = 1000.0
    n = 3000  # 3.0 s, 8 stances (4 R, 4 L)
    analog = np.arange(n, dtype=np.float64) / hz
    fz = np.zeros(n, dtype=np.float64)
    fx_true = np.zeros(n, dtype=np.float64)
    fy_true = np.zeros(n, dtype=np.float64)

    for k in range(8):
        i0 = 150 + k * 350
        dur = 220
        u = np.linspace(0.0, np.pi, dur)
        fz[i0 : i0 + dur] = 1500.0 * np.sin(u)
        # Braking then propulsion: zero-mean AP with R_AP ~ 0.058, peak ~ 210 N.
        fx_true[i0 : i0 + dur] = -210.0 * np.sin(2.0 * u)
        # Alternating medial-lateral shear (+60 N on right, -60 N on left).
        fy_true[i0 : i0 + dur] = (60.0 if k % 2 == 0 else -60.0) * np.sin(u)

    loaded = fz > 50.0
    horiz_true = np.column_stack((fx_true, fy_true))

    # Case 1: 1x gain with DC tare offset (-12 N AP, +18 N ML) on loaded samples.
    horiz_1x = np.where(loaded[:, None], horiz_true + np.array([-12.0, 18.0]), 0.0)
    cal_1x, diag_1x = _calibrate_horizontal_shear(analog, fz, horiz_1x)
    assert diag_1x["horizontal_gain_divisor"] == 1.0
    assert diag_1x["horizontal_tare_offset_n_ap_ml"] == pytest.approx([-12.0, 18.0], abs=0.1)
    np.testing.assert_allclose(cal_1x[loaded], horiz_true[loaded], atol=1e-4)
    np.testing.assert_allclose(cal_1x[~loaded], 0.0, atol=1e-9)

    # Case 2: 2x hardware amplifier gain + DC tare offset.
    horiz_2x = np.where(loaded[:, None], 2.0 * (horiz_true + np.array([-12.0, 15.0])), 0.0)
    cal_2x, diag_2x = _calibrate_horizontal_shear(analog, fz, horiz_2x)
    assert diag_2x["horizontal_gain_divisor"] == 2.0
    assert diag_2x["horizontal_tare_offset_n_ap_ml"] == pytest.approx([-12.0, 15.0], abs=0.1)
    np.testing.assert_allclose(cal_2x[loaded], horiz_true[loaded], atol=1e-4)
    np.testing.assert_allclose(cal_2x[~loaded], 0.0, atol=1e-9)


def test_resolve_canonical_mount_forwards_split_mtp_stiffness():
    """ingest_subject._resolve_canonical_mount must forward split human + shoe MTP stiffness fields."""
    from scripts.ingest_subject import _resolve_canonical_mount

    mount = _resolve_canonical_mount({
        "right_artifact": "data/canonical_shoes/FR3_right.json",
        "left_artifact": "data/canonical_shoes/FR3_left.json",
        "right_mtp_stiffness_nm_rad": 21.7,
        "left_mtp_stiffness_nm_rad": 21.7,
        "human_mtp_stiffness_nm_rad": 15.0,
        "right_shoe_bending_stiffness_nm_rad": 6.7,
        "left_shoe_bending_stiffness_nm_rad": 6.7,
        "measured_bending_stiffness_nm_rad": 6.7,
        "outsole_shear_stiffness_pa_per_m": 6.0e7,
    })
    assert mount["human_mtp_stiffness_nm_rad"] == 15.0
    assert mount["right_shoe_bending_stiffness_nm_rad"] == 6.7
    assert mount["left_shoe_bending_stiffness_nm_rad"] == 6.7
    assert mount["measured_bending_stiffness_nm_rad"] == 6.7
    assert mount["outsole_shear_stiffness_pa_per_m"] == 6.0e7


def test_prepare_grf_labels_boundary_stances_and_calibrates_2x_shear(tmp_path):
    """prepare_grf_reference must label in-window portions of boundary stances and correct 2x shear gain."""
    import json
    from scripts.prepare_grf_reference import prepare

    fps = 200.0
    ahz = 1000.0
    dur_s = 3.0
    n_pt = int(dur_s * fps)
    n_an = int(dur_s * ahz)
    pt = np.arange(n_pt) / fps
    at = np.arange(n_an) / ahz

    # Build 8 stances in [0.15, 2.82] s; clip window is [0.55, 2.45] s so stances straddle BOTH edges.
    fz = np.zeros(n_an)
    fx_true = np.zeros(n_an)
    fy_true = np.zeros(n_an)
    cop_x = np.zeros(n_an)
    cop_y = np.zeros(n_an)
    r_pos = np.tile([0.0, -0.15, 0.05], (n_pt, 1))
    l_pos = np.tile([0.0, 0.15, 0.05], (n_pt, 1))
    for k in range(8):
        i0 = 150 + k * 350
        sdur = 220
        u = np.linspace(0.0, np.pi, sdur)
        fz[i0 : i0 + sdur] = 1500.0 * np.sin(u)
        fx_true[i0 : i0 + sdur] = -210.0 * np.sin(2.0 * u)
        fy_true[i0 : i0 + sdur] = (50.0 if k % 2 == 0 else -50.0) * np.sin(u)
        cop_y[i0 : i0 + sdur] = -0.15 if k % 2 == 0 else 0.15
        # Lift swing foot vertically during stance so 3D distance cleanly separates R/L.
        p0, p1 = int(i0 * fps / ahz), int((i0 + sdur) * fps / ahz)
        if k % 2 == 0:
            l_pos[p0:p1, 2] = 0.30
        else:
            r_pos[p0:p1, 2] = 0.30

    loaded = fz > 50.0
    # Inject 2x hardware horizontal gain + DC tare offset (-10 N AP, +12 N ML in true scale).
    fx_raw = np.where(loaded, 2.0 * (fx_true - 10.0), 0.0)
    fy_raw = np.where(loaded, 2.0 * (fy_true + 12.0), 0.0)

    trial = tmp_path / "trial"
    (trial / "FORCE").mkdir(parents=True)
    (trial / "COFP").mkdir(parents=True)
    (trial / "visual3d_manifest.json").write_text(json.dumps({
        "schema": "visual3d_export_manifest_1", "point_rate_hz": fps, "analog_rate_hz": ahz,
        "marker_units": "m", "force_units": "N", "cop_units": "m", "time_units": "s",
        "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0,
    }), encoding="utf-8")

    def write_1d(path, label, kind, folder, comp, arr):
        lines = ["\trec", f"\t{label}", f"\t{kind}", f"\t{folder}", f"ITEM\t{comp}"]
        lines.extend(f"{i}\t{v:.6f}" for i, v in enumerate(arr, 1))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_1d(trial / "motion_time.txt", "TIME", "FRAME_NUMBERS", "ORIGINAL", "0", pt)
    write_1d(trial / "motion_analog_time.txt", "ANALOGTIME", "FRAME_NUMBERS", "ORIGINAL", "0", at)
    write_1d(trial / "FORCE/motion_FP1_X.txt", "FP1", "FORCE", "ORIGINAL", "X", fx_raw)
    write_1d(trial / "FORCE/motion_FP1_Y.txt", "FP1", "FORCE", "ORIGINAL", "Y", fy_raw)
    write_1d(trial / "FORCE/motion_FP1_Z.txt", "FP1", "FORCE", "ORIGINAL", "Z", fz)
    write_1d(trial / "COFP/motion_FP1_X.txt", "FP1", "COFP", "ORIGINAL", "X", cop_x)
    write_1d(trial / "COFP/motion_FP1_Y.txt", "FP1", "COFP", "ORIGINAL", "Y", cop_y)

    offsets = np.array([[-0.02, 0.0, 0.03], [-0.01, -0.02, 0.0], [-0.01, 0.02, 0.0], [0.12, 0.02, 0.0], [0.11, -0.03, 0.0]])
    f_labels = [s + m for s in ("R", "L") for m in ("CAL1", "CAL2", "CAL3", "MT1H", "MT5H")]

    def write_pts(path, labels, kind, folder, arr_xyz):
        srcs = ["", *["rec"] * (3 * len(labels))]
        labs = ["", *[lb for lb in labels for _ in range(3)]]
        knds = ["", *[kind] * (3 * len(labels))]
        flds = ["", *[folder] * (3 * len(labels))]
        cmps = ["ITEM", *(("X", "Y", "Z") * len(labels))]
        lines = ["\t".join(r) for r in (srcs, labs, knds, flds, cmps)]
        for i, row in enumerate(arr_xyz, 1):
            lines.append("\t".join([str(i), *(f"{v:.6f}" for v in row.ravel())]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dyn_feet = np.concatenate([r_pos[:, None, :] + offsets[None], l_pos[:, None, :] + offsets[None]], axis=1)
    write_pts(trial / "motion_processed_targets.txt", f_labels, "TARGET", "PROCESSED", dyn_feet)
    write_pts(trial / "static_all_targets.txt", f_labels, "TARGET", "ORIGINAL", dyn_feet[:1])
    write_pts(trial / "static_joint_centers.txt", ["RANKLE", "LANKLE"], "LINK_MODEL_BASED", "ORIGINAL",
              np.array([[[0.0, -0.15, 0.09], [0.0, 0.15, 0.09]]]))

    # Clip window [0.55, 2.45] s: stance k=1 is [0.50, 0.72] (straddles start) and k=6 is [2.25, 2.47] (straddles end).
    sf = int(0.55 * fps)
    ef = int(2.45 * fps)
    n_clip = ef - sf
    in_clip = tmp_path / "raw_clip.npz"
    np.savez(in_clip, fps=fps, root_pos=np.zeros((n_clip, 3)), root_quat=np.tile([1, 0, 0, 0], (n_clip, 1)),
             joint_pos=np.zeros((n_clip, 1)), joint_names=np.array(["ankle_angle_r"]))
    in_clip.with_suffix(".qc.json").write_text(json.dumps({
        "source_trial": str(trial), "source_start_frame_zero_based": sf,
        "source_time_s": [float(pt[sf]), float(pt[ef - 1])],
        "shod_projection": {"position_anchor_markers": ["CAL2", "CAL3"]},
    }), encoding="utf-8")

    out_clip = tmp_path / "grf_clip.npz"
    rep = prepare(in_clip, out_clip, full_contact=True)
    assert rep["horizontal_gain_divisor"] == 2.0
    # All 6 stances overlapping [0.55, 2.45] s (k=1..6 -> 3 R, 3 L) are labeled, including both edge stances!
    assert rep["stances"] == [3, 3]
    with np.load(out_clip, allow_pickle=False) as d:
        assert bool(d["grf_z_valid"][0, 1])  # left stance k=1 straddling t=0.55s is labeled at frame 0
        assert bool(d["grf_z_valid"][-1, 0])  # right stance k=6 straddling t=2.45s is labeled at last frame
        # Horizontal shear peak should match true 1x (~210 N), NOT 2x (~420 N), and tare offset recovered.
        assert rep["horizontal_tare_offset_n_ap_ml"] == pytest.approx([-10.0, 12.0], abs=0.2)
        fx_all = d["grf_xyz_n"][:, :, 0][d["grf_z_valid"]]
        assert abs(float(fx_all.min())) < 230.0
        assert abs(float(fx_all.max())) < 230.0
        # Complete interior stances (excluding truncated edge stances) have zero mean AP shear.
        interior = slice(int(0.25 * fps), int(1.65 * fps))
        fx_int = d["grf_xyz_n"][interior, :, 0][d["grf_z_valid"][interior]]
        assert abs(float(fx_int.mean())) < 0.5


def test_select_long_clip_spans_clean_and_dropout_splitting():
    """Long-clip span planner allocates non-overlapping ~40s train + ~20s eval and splits cleanly around dropouts."""
    from scripts.ingest_subject import select_long_clip_spans

    fps = 200.0
    n = int(60.0 * fps)

    # Case 1: spotless 60 s trial -> ~39.3s train + ~19.7s held-out with >= 0.5s guard gap.
    spans = select_long_clip_spans(np.ones(n, dtype=bool), fps, train_s=40.0, eval_s=20.0)
    assert [s["split"] for s in spans] == ["train", "held-out"]
    tr, ev = spans
    assert 38.0 <= tr["duration_s"] <= 40.0
    assert 18.5 <= ev["duration_s"] <= 20.0
    assert (ev["start_frame"] - (tr["start_frame"] + tr["frames"])) >= int(0.5 * fps)

    # Case 2: mid-trial dropout at 40.0..40.2s (like F07 Dev3_2) -> separate clean stretches on each side.
    mask_drop = np.ones(n, dtype=bool)
    mask_drop[int(40.0 * fps) : int(40.2 * fps)] = False
    spans_d = select_long_clip_spans(mask_drop, fps, train_s=40.0, eval_s=20.0)
    assert [s["split"] for s in spans_d] == ["train", "held-out"]
    tr_d, ev_d = spans_d
    assert tr_d["start_frame"] + tr_d["frames"] <= int(39.8 * fps)
    assert ev_d["start_frame"] >= int(40.4 * fps)
    assert tr_d["duration_s"] >= 39.0 and ev_d["duration_s"] >= 19.0
    for s in spans_d:
        assert mask_drop[s["start_frame"] : s["start_frame"] + s["frames"]].all()

    # Case 3: single 32s clean stretch (dropouts outside [10s, 42s]) -> splits proportionally into train + eval.
    mask_mid = np.zeros(n, dtype=bool)
    mask_mid[int(10.0 * fps) : int(42.0 * fps)] = True
    spans_m = select_long_clip_spans(mask_mid, fps, train_s=40.0, eval_s=20.0, min_train_s=15.0, min_eval_s=8.0)
    assert [s["split"] for s in spans_m] == ["train", "held-out"]
    assert spans_m[0]["duration_s"] >= 19.0 and spans_m[1]["duration_s"] >= 9.5
    assert (spans_m[1]["start_frame"] - (spans_m[0]["start_frame"] + spans_m[0]["frames"])) >= int(0.5 * fps)


def test_process_one_clip_long_mode_trims_around_isolated_velocity_spike(tmp_path, monkeypatch):
    """In long_mode, an isolated single-frame joint velocity spike trims to the longest clean sub-stretch."""
    import json
    from scripts import ingest_subject

    fps = 200.0
    n_total = int(20.0 * fps)
    spike_idx = int(2.0 * fps)  # 1-frame velocity spike at t=2.0s inside a 20s window

    def fake_import(tdir, output, start, frames, *args, **kwargs):
        output.parent.mkdir(parents=True, exist_ok=True)
        rp = np.column_stack((3.0 * np.arange(frames) / fps, np.zeros(frames), np.full(frames, 0.9)))
        jp = np.zeros((frames, 2), dtype=np.float64)
        # Inject a 3600 deg/s spike at global frame `spike_idx` if inside [start, start + frames).
        if start <= spike_idx < start + frames:
            jp[spike_idx - start :, 0] += np.deg2rad(18.0)
        np.savez(output, fps=fps, root_pos=rp, joint_pos=jp, joint_names=np.array(["knee_angle_r", "knee_angle_l"]))
        qc = {
            "pre_projection_qc": {"segment_median_error_deg": [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]},
            "cluster_median_rms_mm_pelvis_r_thigh_shank_foot_l_thigh_shank_foot": [2.0] * 7,
        }
        output.with_suffix(".qc.json").write_text(json.dumps(qc), encoding="utf-8")
        return qc

    def fake_prepare_grf(raw_clip, grf_clip, *, full_contact=True):
        grf_clip.parent.mkdir(parents=True, exist_ok=True)
        with np.load(raw_clip) as d:
            np.savez(grf_clip, **{k: d[k] for k in d.files})
        return {}

    monkeypatch.setattr(ingest_subject, "import_clip", fake_import)
    monkeypatch.setattr(ingest_subject, "prepare_grf", fake_prepare_grf)

    raw_p = tmp_path / "retargeted_long" / "FR3" / "held-out" / "00p0s_20p0s" / "FR3_1.npz"
    grf_p = tmp_path / "calibrated_long" / "FR3" / "held-out" / "00p0s_20p0s" / "FR3_1.npz"
    res = ingest_subject._process_one_clip({
        "idx": 0,
        "out": str(tmp_path),
        "tdir": str(tmp_path),
        "trial_name": "FR3_1",
        "split": "held-out",
        "tag": "00p0s_20p0s",
        "sf": 0,
        "clip_frames": n_total,
        "raw_clip": str(raw_p),
        "grf_clip": str(grf_p),
        "shoe_right": str(tmp_path / "r.json"),
        "shoe_left": str(tmp_path / "l.json"),
        "scale_path": str(tmp_path / "scale.json"),
        "force_retarget": True,
        "long_mode": True,
        "min_long_frames": int(8.0 * fps),
        "max_seg_err_deg": 30.0,
        "max_foot_rms_mm": 10.0,
        "max_root_vel_mps": 12.0,
        "max_joint_vel_dps": 2500.0,
    })
    assert res["status"] == "ok"
    assert "[LongTrim]" in (res["log"] or "")
    assert res["qc"]["duration_s"] >= 17.0
    assert res["qc"]["max_dq"] < 1.0
    assert Path(res["grf_clip"]).is_file()
    assert not raw_p.exists()  # rejected pre-trim clip cleaned up
    assert ingest_subject._foot_cluster_rms_mm(Path(res["grf_clip"])) == pytest.approx(2.0)


def test_eval_side_mount_includes_pasternak_rim_support():
    """_eval_side_mount must include two-surface Pasternak rim coupling and match runtime ColumnBed equilibrium."""
    from dataclasses import replace
    import json
    import mujoco
    import warp as wp
    from digital_shoe.column_bed import TOP_FREE, ColumnBed
    from digital_shoe.runtime import FoundationConfig
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import (
        load_foot_shoe,
        mounted_anchors,
    )
    from scripts.ingest_subject import (
        DEFAULT_CANONICAL_MOUNTS,
        _eval_side_mount,
        _prepare_side_contact_model,
        _resolve_canonical_mount,
    )

    if not DEFAULT_CANONICAL_MOUNTS.is_file():
        pytest.skip("canonical_mounts.json not present")
    canonical = json.loads(DEFAULT_CANONICAL_MOUNTS.read_text(encoding="utf-8"))
    mount = _resolve_canonical_mount(canonical["shoes"]["FR3"])
    shoe_base = load_foot_shoe(mount["right_artifact"], "r")
    shoe_past = replace(shoe_base, material=replace(shoe_base.material, shear_layer_fraction=0.1, slider_modulus_pa=0.0))

    model = mshuman700.compiled_model(locomotion=True)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)
    foot_id = model.body("calcn_r").id
    r0 = neutral.xmat[foot_id].reshape(3, 3)
    p0 = neutral.xpos[foot_id].copy()

    cm_past = _prepare_side_contact_model(model, neutral, shoe_past, "r", mount["right_plantar_mesh"], mount, "right")
    cm_nopast = {**cm_past, "has_pasternak": False}
    assert cm_past["has_pasternak"] is True
    assert cm_nopast["has_pasternak"] is False

    # Build 4 poses: flight (+10 cm), moderate flat, deep flat (~1.2-1.5 kN), and tilted 25 deg pitch.
    from scipy.spatial.transform import Rotation

    anc_local = mounted_anchors(shoe_past, "r", (0.0, 0.0, 0.0), model=model)
    r_tilt = Rotation.from_euler("y", 25.0, degrees=True).as_matrix() @ r0
    anc_world_z = p0[2] + (r0[2, :] @ anc_local.T)
    z_touch = -float(anc_world_z.min())
    z_touch_tilt = -float((p0[2] + (r_tilt[2, :] @ anc_local.T)).min())
    shifts = np.array([z_touch + 0.10, z_touch - 0.008, z_touch - 0.014, z_touch_tilt - 0.010], dtype=np.float64)
    pf = np.repeat(p0[None, :], len(shifts), axis=0)
    pf[:, 2] += shifts
    rf = np.stack([r0, r0, r0, r_tilt], axis=0)

    fz_p, fn_p = _eval_side_mount(cm_past, pf, rf, 0.0, 0.0, 0.0, 0.0, sweeps=64)
    fz_0, fn_0 = _eval_side_mount(cm_nopast, pf, rf, 0.0, 0.0, 0.0, 0.0, sweeps=64)

    # Flight must be zero force for both.
    assert fz_p[0] == 0.0 and fz_0[0] == 0.0
    # At deep midstance, TOP_FREE rim columns carry significant Pasternak reaction force.
    is_free = cm_past["conn"] == int(TOP_FREE)
    assert np.any(is_free)
    assert float(fn_0[2, is_free].sum()) == 0.0
    assert float(fn_p[2, is_free].sum()) > 20.0
    assert fz_p[2] > 1.05 * fz_0[2]

    # Equilibrium Fz must match runtime ColumnBed (dt=1000s, slider=0) within < 1.0 N when CUDA is available.
    wp.init()
    if wp.is_cuda_available():
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from digital_shoe.column_bed import TOP_BONDED

        dev = "cuda:0"
        bed_src = shoe_past.column_bed
        anc = mounted_anchors(shoe_past, "r", (0.0, 0.0, 0.0), model=model)
        with np.load(mount["right_plantar_mesh"], allow_pickle=False) as pm:
            verts, tris = pm["vertices_m"], pm["triangles"]
        cb = ColumnBed(
            anc,
            bed_src.rest_length_m,
            bed_src.area_m2,
            bed_src.neighbors,
            bed_src.spacing_m,
            np.where(bed_src.top_bonded, TOP_BONDED, TOP_FREE).astype(np.int32),
            shoe_past.material,
            FoundationConfig(ground_height_m=0.0, mu=0.8, normal_damping=0.0),
            np.array([0], dtype=np.int32),
            wp.zeros(1, dtype=wp.vec3, device=dev),
            sweeps=64,
            device=dev,
            plantar_surface=(verts, tris),
            plantar_axis_local=tuple(float(v) for v in cm_past["p_axis_base"]),
        )
        cb.bed.connection.assign(wp.array(cm_past["conn"].astype(np.int32), device=dev))
        cb.bed.top_gap.assign(wp.array(cm_past["gap0"].astype(np.float32), device=dev))
        cb.set_timesteps(1000.0)
        for pose_i, r_mat in ((2, r0), (3, r_tilt)):
            quat_xyzw = Rotation.from_matrix(r_mat).as_quat()
            st = SimpleNamespace(
                body_q=wp.array(
                    [wp.transform(wp.vec3(*pf[pose_i].astype(np.float32)), wp.quat(*quat_xyzw.astype(np.float32)))],
                    dtype=wp.transform,
                    device=dev,
                ),
                body_qd=wp.zeros(1, dtype=wp.spatial_vector, device=dev),
                body_f=wp.zeros(1, dtype=wp.spatial_vector, device=dev),
            )
            cb.reset()
            cb.apply(st)
            fz_runtime = float(cb.bed.normal_force.numpy()[0])
            assert abs(fz_p[pose_i] - fz_runtime) < 1.0, (
                f"pose {pose_i}: CPU Pasternak {fz_p[pose_i]:.2f} N vs runtime ColumnBed {fz_runtime:.2f} N"
            )


def test_nudge_start_to_mid_flight_avoids_cold_start_stance_and_short_stub():
    """_nudge_start_to_mid_flight shifts mid-stance and short-stub starts into mid-flight while fixing end frame."""
    from scripts.ingest_subject import _nudge_start_to_mid_flight

    fps = 200.0
    ahz = 1000.0
    dur_s = 3.0
    point_t = np.arange(int(dur_s * fps), dtype=np.float64) / fps
    analog_t = np.arange(int(dur_s * ahz), dtype=np.float64) / ahz
    force_z = np.zeros_like(analog_t)
    # Periodic steps every 0.36 s: 0.24 s stance (1500 N peak) + 0.12 s flight (0 N).
    for k in range(8):
        t0 = 0.10 + k * 0.36
        t1 = t0 + 0.24
        m = (analog_t >= t0) & (analog_t <= t1)
        force_z[m] = 1500.0 * np.sin(np.pi * (analog_t[m] - t0) / 0.24)

    # Case A: starts at t=0.01s inside [0.00, 0.10] s flight (90 ms runway) -> unchanged.
    sf_a, fr_a = _nudge_start_to_mid_flight(2, 400, point_t, analog_t, force_z, fps)
    assert (sf_a, fr_a) == (2, 400)

    # Case B: starts mid-stance at t=0.18s (Fz ~ 1300 N) -> shifts into [0.34, 0.46] s flight, end frame fixed.
    sf0_b, fr0_b = int(0.18 * fps), 400
    sf_b, fr_b = _nudge_start_to_mid_flight(sf0_b, fr0_b, point_t, analog_t, force_z, fps)
    assert sf_b > sf0_b
    assert sf_b + fr_b == sf0_b + fr0_b
    fz_b = np.interp(point_t[sf_b : sf_b + int(0.05 * fps)], analog_t, force_z)
    assert float(fz_b[0]) == 0.0
    assert np.all(fz_b < 20.0)

    # Case C: starts in a 15 ms flight stub at t=0.085s (touchdown at t=0.10s) -> skips stub to [0.34, 0.46] s flight.
    sf0_c, fr0_c = int(0.085 * fps), 400
    sf_c, fr_c = _nudge_start_to_mid_flight(sf0_c, fr0_c, point_t, analog_t, force_z, fps)
    assert sf_c > int(0.34 * fps)
    assert sf_c + fr_c == sf0_c + fr0_c
    fz_c = np.interp(point_t[sf_c : sf_c + int(0.05 * fps)], analog_t, force_z)
    assert float(fz_c[0]) == 0.0
    assert np.all(fz_c < 20.0)


def test_static_equilibrium_pitch_preserves_drop_order_and_lr_symmetry():
    """Loaded half-BW standing equilibrium pitch must be L/R symmetric and preserve Dev3 > FR3 drop ordering."""
    import json
    from pathlib import Path
    import mujoco
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mounted_anchors
    from muscle_supermimic.tasks.tracking.scripts.import_visual3d import _shoe_static_equilibrium_pitch_rad

    repo = Path(__file__).resolve().parents[1]
    manifest_path = repo / "data" / "canonical_shoes" / "canonical_mounts.json"
    if not manifest_path.is_file():
        pytest.skip("canonical_mounts.json not available")
    cm = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = mshuman700.compiled_model(locomotion=True)
    neutral = mujoco.MjData(model)
    mujoco.mj_kinematics(model, neutral)

    pitches = {}
    for sh_name in ("FR3", "Dev3"):
        sh_cfg = cm["shoes"][sh_name]
        for side, pref in (("r", "right"), ("l", "left")):
            art = repo / sh_cfg[f"{pref}_artifact"]
            pm = repo / cm[f"{pref}_plantar_mesh"]
            shoe = load_foot_shoe(art, side)
            anc = mounted_anchors(shoe, side, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, model=model)
            cid = model.body(f"calcn_{side}").id
            tid = model.body(f"talus_{side}").id
            p_rad = _shoe_static_equilibrium_pitch_rad(
                shoe, art, side, anc, neutral.xpos[cid], neutral.xpos[tid], neutral.xmat[cid].reshape(3, 3),
                model, neutral, (0.0,) * 6, plantar_mesh=pm, toe_rest_deg=float(sh_cfg[f"{pref}_toe_rest_deg"]),
            )
            pitches[(sh_name, side)] = float(np.rad2deg(p_rad))

    assert abs(pitches[("FR3", "r")] - pitches[("FR3", "l")]) < 0.1
    assert abs(pitches[("Dev3", "r")] - pitches[("Dev3", "l")]) < 0.1
    assert 0.0 <= pitches[("FR3", "r")] <= 1.5
    assert 1.3 <= pitches[("Dev3", "r")] <= 2.6
    assert pitches[("Dev3", "r")] - pitches[("FR3", "r")] > 0.8


def test_functional_knee_axis_and_shank_tibial_untorsion(tmp_path: Path):
    """Twisted epicondyles/malleoli and 15 deg external tibial torsion must be recovered cleanly."""
    import json
    import mujoco
    from scipy.spatial.transform import Rotation
    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.tasks.tracking.scripts import import_visual3d as iv3d

    model = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    q0 = model.qpos0[model.jnt_qposadr[info.indep_ids]].copy()
    data.qpos[7:] = info.full_joint_pos(q0)[0]
    mujoco.mj_kinematics(model, data)

    seg_ids = [[model.body(f"{b}_{s}").id for b in ("femur", "tibia", "calcn")] for s in ("r", "l")]
    ctr_ids = [[model.body(f"{b}_{s}").id for b in ("femur", "tibia", "talus")] for s in ("r", "l")]
    rest_rot = np.array([[data.xmat[bid].reshape(3, 3).copy() for bid in row] for row in seg_ids])
    rest_ctr = np.array([[data.xpos[bid].copy() for bid in row] for row in ctr_ids])
    pelvis_id = model.body("pelvis").id
    rest_pelvis_rot = data.xmat[pelvis_id].reshape(3, 3).copy()
    rest_pelvis_pos = data.xpos[pelvis_id].copy()

    def _write_table(path: Path, src: str, cols: list[tuple[str, str, str, str]], arr: np.ndarray) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(["", *[src for _ in cols]]) + "\n")
            f.write("\t".join(["", *[c[0] for c in cols]]) + "\n")
            f.write("\t".join(["", *[c[1] for c in cols]]) + "\n")
            f.write("\t".join(["", *[c[2] for c in cols]]) + "\n")
            f.write("\t".join(["ITEM", *[c[3] for c in cols]]) + "\n")
            for i, row in enumerate(arr):
                f.write(f"{i + 1}\t" + "\t".join(f"{float(v):.8f}" for v in row) + "\n")

    clusters = (iv3d.PELVIS,) + tuple(
        tuple(side + name for name in grp)
        for side in iv3d.SIDES
        for grp in (("TH1", "TH2", "TH3", "TH4"), ("SH1", "SH2", "SH3", "SH4"), iv3d.FOOT)
    )
    dyn_names = sum(clusters, ())
    landmarks = tuple(side + name for side in iv3d.SIDES for name in ("LFC", "MFC", "LMAL", "MMAL"))
    ctr_names = tuple(side + name for side in iv3d.SIDES for name in ("HIP", "KNEE", "ANKLE"))

    def _build_trial(
        name: str,
        peak_knee_deg: float,
        *,
        torsion_deg: tuple[float, float] = (-15.0, 15.0),
        fem_twist_deg: tuple[float, float] = (12.0, -12.0),
        shk_twist_deg: tuple[float, float] = (-15.0, 15.0),
    ) -> tuple[Path, np.ndarray]:
        tdir = tmp_path / name
        tdir.mkdir(parents=True, exist_ok=True)
        fps, n_frames = 200.0, 32
        (tdir / "visual3d_manifest.json").write_text(json.dumps({
            "schema": "visual3d_export_manifest_1", "subject": "SYN", "trial": name, "shoe": "FR3",
            "point_rate_hz": fps, "marker_units": "m", "time_units": "s",
            "forward_axis": "+X", "up_axis": "+Z", "belt_speed_m_s": 3.0, "marker_time_file": "motion_time.txt",
        }), encoding="utf-8")

        # Static marker positions in lab frame.
        p_c = rest_pelvis_pos + np.array([0.0, 0.0, 0.08])
        sta_m: dict[str, np.ndarray] = {
            "LASI": p_c + np.array([0.10, +0.12, 0.02]),
            "RASI": p_c + np.array([0.10, -0.12, 0.02]),
            "LPSI": p_c + np.array([-0.10, +0.08, 0.03]),
            "RPSI": p_c + np.array([-0.10, -0.08, 0.03]),
        }
        foot_local_offsets: list[dict[str, np.ndarray]] = [{}, {}]
        for si, (s_up, sign) in enumerate((("R", -1.0), ("L", 1.0))):
            hip, knee, ank = rest_ctr[si]
            th_mid, sh_mid = 0.5 * (hip + knee), 0.5 * (knee + ank)
            sta_m[f"{s_up}TH1"] = th_mid + np.array([0.06, sign * 0.07, 0.05])
            sta_m[f"{s_up}TH2"] = th_mid + np.array([-0.05, sign * 0.08, 0.03])
            sta_m[f"{s_up}TH3"] = th_mid + np.array([0.05, sign * 0.07, -0.05])
            sta_m[f"{s_up}TH4"] = th_mid + np.array([-0.04, sign * 0.06, -0.06])
            sta_m[f"{s_up}SH1"] = sh_mid + np.array([0.05, sign * 0.06, 0.05])
            sta_m[f"{s_up}SH2"] = sh_mid + np.array([-0.04, sign * 0.06, 0.04])
            sta_m[f"{s_up}SH3"] = sh_mid + np.array([0.04, sign * 0.05, -0.05])
            sta_m[f"{s_up}SH4"] = sh_mid + np.array([-0.04, sign * 0.05, -0.05])
            rz_tau = Rotation.from_euler("z", torsion_deg[si], degrees=True).as_matrix()
            base_ft = {
                "CAL1": np.array([-0.06, 0.00, -0.02]),
                "CAL2": np.array([-0.07, sign * 0.025, -0.05]),
                "CAL3": np.array([-0.07, -sign * 0.025, -0.05]),
                "MT1H": np.array([0.13, -sign * 0.035, -0.04]),
                "MT5H": np.array([0.11, sign * 0.035, -0.045]),
            }
            for lbl, off in base_ft.items():
                foot_local_offsets[si][lbl] = off
                sta_m[f"{s_up}{lbl}"] = ank + rz_tau @ off
            rz_fem = Rotation.from_euler("z", fem_twist_deg[si], degrees=True).as_matrix()
            rz_shk = Rotation.from_euler("z", shk_twist_deg[si], degrees=True).as_matrix()
            sta_m[f"{s_up}LFC"] = knee + rz_fem @ np.array([0.0, sign * 0.05, 0.0])
            sta_m[f"{s_up}MFC"] = knee + rz_fem @ np.array([0.0, -sign * 0.05, 0.0])
            sta_m[f"{s_up}LMAL"] = ank + rz_shk @ np.array([0.0, sign * 0.04, 0.0])
            sta_m[f"{s_up}MMAL"] = ank + rz_shk @ np.array([0.0, -sign * 0.04, 0.0])

        # Ground-truth pure-hinge leg kinematics (hip flexion, knee hinge flexion about +Y,
        # ankle dorsiflexion about +Y) with twisted epicondyles/malleoli and +-15 deg tibial torsion.
        phase = np.sin(np.pi * np.arange(n_frames) / (n_frames - 1))
        hip_gt = np.deg2rad(20.0 * phase)
        knee_gt = np.deg2rad(peak_knee_deg * phase)
        ankle_gt = np.deg2rad(15.0 * np.sin(2.0 * np.pi * np.arange(n_frames) / (n_frames - 1)))
        q_gt = np.tile(q0, (n_frames, 1))
        for s_lo in ("r", "l"):
            q_gt[:, info.indep_names.index(f"hip_flexion_{s_lo}")] = hip_gt
            q_gt[:, info.indep_names.index(f"knee_angle_{s_lo}")] = knee_gt
            q_gt[:, info.indep_names.index(f"ankle_angle_{s_lo}")] = ankle_gt

        dyn_pts = np.zeros((n_frames, len(dyn_names), 3), dtype=np.float64)
        dyn_ctr = np.zeros((n_frames, len(ctr_names), 3), dtype=np.float64)
        for fi in range(n_frames):
            for mi, mname in enumerate(dyn_names):
                if mname in iv3d.PELVIS:
                    dyn_pts[fi, mi] = sta_m[mname]
            r_fem = Rotation.from_euler("y", -hip_gt[fi]).as_matrix()
            r_tib = Rotation.from_euler("y", -(hip_gt[fi] - knee_gt[fi])).as_matrix()
            r_cal = Rotation.from_euler("y", -(hip_gt[fi] - knee_gt[fi] + ankle_gt[fi])).as_matrix()
            for si, s_up in enumerate(iv3d.SIDES):
                p_hip = rest_ctr[si, 0].copy()
                p_knee = p_hip + r_fem @ (rest_ctr[si, 1] - rest_ctr[si, 0])
                p_ank = p_knee + r_tib @ (rest_ctr[si, 2] - rest_ctr[si, 1])
                dyn_ctr[fi, 3 * si + 0] = p_hip
                dyn_ctr[fi, 3 * si + 1] = p_knee
                dyn_ctr[fi, 3 * si + 2] = p_ank
                shk_sta = iv3d.segment_frame(np.array([0.0, 1.0, 0.0]), rest_ctr[si, 1] - rest_ctr[si, 2])
                r_sh_cur = r_tib @ shk_sta
                rz_tau = Rotation.from_euler("z", torsion_deg[si], degrees=True).as_matrix()
                # Anatomically twisted distal tibia + true ankle motion: R_sh_cur @ Rz(tau) @ R_sh_cur.T @ R_cal.
                r_ft_human = r_sh_cur @ rz_tau @ r_sh_cur.T @ r_cal
                for mi, mname in enumerate(dyn_names):
                    if mname.startswith(f"{s_up}TH"):
                        dyn_pts[fi, mi] = p_hip + r_fem @ (sta_m[mname] - rest_ctr[si, 0])
                    elif mname.startswith(f"{s_up}SH"):
                        dyn_pts[fi, mi] = p_knee + r_tib @ (sta_m[mname] - rest_ctr[si, 1])
                    elif mname.startswith((f"{s_up}CAL", f"{s_up}MT")):
                        dyn_pts[fi, mi] = p_ank + r_ft_human @ foot_local_offsets[si][mname[1:]]

        t_arr = np.arange(n_frames, dtype=np.float64) / fps
        _write_table(tdir / "motion_time.txt", "syn.c3d", [("TIME", "FRAME_NUMBERS", "ORIGINAL", "0")], t_arr[:, None])
        dyn_cols = [(n, "TARGET", "PROCESSED", ax) for n in dyn_names for ax in ("X", "Y", "Z")]
        _write_table(tdir / "motion_processed_targets.txt", "syn.c3d", dyn_cols, dyn_pts.reshape(n_frames, -1))
        sta_names = dyn_names + landmarks
        sta_pts = np.stack([sta_m[n] for n in sta_names], axis=0)[None].repeat(3, axis=0)
        sta_cols = [(n, "TARGET", "ORIGINAL", ax) for n in sta_names for ax in ("X", "Y", "Z")]
        _write_table(tdir / "static_all_targets.txt", "syn_s.c3d", sta_cols, sta_pts.reshape(3, -1))
        ctr_cols = [(n, "LINK_MODEL_BASED", "ORIGINAL", ax) for n in ctr_names for ax in ("X", "Y", "Z")]
        _write_table(tdir / "motion_joint_centers.txt", "syn.c3d", ctr_cols, dyn_ctr.reshape(n_frames, -1))
        sta_ctr = rest_ctr.reshape(6, 3)[None].repeat(3, axis=0)
        _write_table(tdir / "static_joint_centers.txt", "syn_s.c3d", ctr_cols, sta_ctr.reshape(3, -1))
        return tdir, q_gt

    # 1. Dynamic running-like flexion (peak 75 deg): twisted landmarks + 15 deg tibial torsion
    # must produce the exact same retargeted kinematics as an untwisted 0-torsion reference.
    tdir_ref, q_gt = _build_trial(
        "run_zero", peak_knee_deg=75.0, torsion_deg=(0.0, 0.0), fem_twist_deg=(0.0, 0.0), shk_twist_deg=(0.0, 0.0)
    )
    tdir_run, _ = _build_trial("run_torsion", peak_knee_deg=75.0)
    out_ref = tmp_path / "ref.npz"
    out_run = tmp_path / "run.npz"
    rep_ref = iv3d.import_clip(tdir_ref, out_ref, start=0, frames=32, speed=None)
    rep = iv3d.import_clip(tdir_run, out_run, start=0, frames=32, speed=None)
    fkc = rep["functional_knee_calibration"]
    for side, exp_tau in (("right", -15.0), ("left", 15.0)):
        assert fkc[side]["used"] is True
        assert fkc[side]["femur_axis_shift_deg"] == pytest.approx(12.0, abs=0.5)
        assert fkc[side]["shank_axis_shift_deg"] == pytest.approx(15.0, abs=0.5)
        assert fkc[side]["tibial_torsion_deg"] == pytest.approx(exp_tau, abs=0.5)
    np.testing.assert_allclose(rep["segment_median_error_deg"], rep_ref["segment_median_error_deg"], atol=0.1)
    with np.load(out_ref) as d_ref, np.load(out_run) as d_run:
        np.testing.assert_allclose(np.rad2deg(d_run["joint_pos"]), np.rad2deg(d_ref["joint_pos"]), atol=0.1)
        jnames = [str(x) for x in d_run["joint_names"]]
        for jn in ("knee_angle_r", "ankle_angle_r", "knee_angle_l", "ankle_angle_l"):
            err_deg = np.rad2deg(np.abs(d_run["joint_pos"][:, jnames.index(jn)] - q_gt[:, info.indep_names.index(jn)]))
            assert float(np.median(err_deg)) < 2.0, f"{jn} median err {np.median(err_deg):.2f} deg"

    # 2. Low-flexion clip (peak 15 deg < 35 deg): falls back cleanly to anatomical landmarks.
    tdir_low, _ = _build_trial("low_flex", peak_knee_deg=15.0)
    rep_low = iv3d.import_clip(tdir_low, tmp_path / "low.npz", start=0, frames=32, speed=None)
    for side in ("right", "left"):
        assert rep_low["functional_knee_calibration"][side]["used"] is False
        assert rep_low["functional_knee_calibration"][side]["tibial_torsion_deg"] == 0.0







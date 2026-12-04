"""MyoFullBody -> MS-Human-700 retargeting: what carries over is exact, what is fitted is reached, and a
retargeted clip is a motion library clip whose feet touch the ground as the source's do."""

import os

import numpy as np
import pytest
import torch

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

"""v44.2A retargeting stage-by-stage audit: locate the first change in the motion reference.

Traces lab-frame shank pitch, calcaneus pitch, outsole pitch, and sagittal ankle angle
across every pipeline stage in a single documented common coordinate system:

Common Coordinate System (lab / world frame via ``lab_rotation(forward_axis, up_axis)``):
  - ``+X``: anterior (treadmill progression direction; Visual3D ``+Y``)
  - ``+Y``: medial-lateral left (``+Z x +X``; Visual3D ``-X``)
  - ``+Z``: superior / vertical up (Visual3D ``+Z``)

Right-handed sagittal pitch about ``+Y`` (lab left), in degrees:
  - ``shank_pitch_deg = atan2(u_shank_x, u_shank_z)``: forward tilt of the shank superior axis
    (``knee - ankle`` in standing, propagated rigidly or via MuJoCo ``tibia`` aligned to
    ``frames_at_rest[1]``); ``0`` = vertical, ``+`` = knee ahead of ankle (forward lean).
  - ``calcaneus_pitch_deg = atan2(-f_calcn_z, f_calcn_x)``: downward tilt of the calcaneus
    anterior axis; ``0`` = horizontal, ``+`` = toes-down / heel-up (matches ``import_visual3d``
    ``level_pitch`` sign).
  - ``outsole_pitch_deg = atan2(-f_outsole_z, f_outsole_x)``: downward tilt of the outsole
    anterior axis; ``+`` = toes-down / heel-up. In ``marker_recon`` (pre-leveling) this uses the
    rigidly-tracked physical marker heel-to-ball vector (``mean(CAL2, CAL3) -> mean(MT1H, MT5H)``);
    in ``static_leveling`` through ``live_contact`` this uses the digital-shoe lower-hull flat
    contact tangent attached rigidly to ``calcn`` (so ``0 deg`` = outsole flat on ``z = 0``).
  - ``ankle_angle_deg = shank_pitch_deg - calcaneus_pitch_deg``: common lab-sagittal ankle
    dorsiflexion (``+`` = dorsiflexion, ``-`` = plantarflexion).
  - ``ankle_coord_deg``: each stage's native sagittal ankle coordinate (``+`` = dorsiflexion):
    Visual3D ``RAnkleAngle/LAnkleAngle`` X in ``v3d_export``, common lab-sagittal angle in
    ``marker_recon`` and ``static_leveling``, MuJoCo ``ankle_angle_{r,l}`` in ``ik``,
    ``shod_projection``, and ``calibrated_v42``, and ``bio_q_sag_rad[..., 2]`` in ``live_contact``.

Every signal is reported as BOTH ``absolute`` angle [deg] and touchdown-relative ``excursion``
(``angle(t) - angle(TD)`` [deg]). Shoe contrasts are ``Delta = Dev3 - FR3`` per runner and
runner-by-shoe interaction is ``D = Delta_F11 - Delta_F06``, keeping ``held-out`` and ``train``
strictly separate and marking any cell with ``< 3`` accepted strides (e.g. F11 held-out left)
explicitly unavailable.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700 import resolve_subject_scale
from muscle_supermimic.tasks.tracking.scripts import import_visual3d as iv3d

STAGES: tuple[str, ...] = (
    "v3d_export",
    "marker_recon",
    "static_leveling",
    "ik",
    "shod_projection",
    "calibrated_v42",
    "live_contact",
)
LAB_STAGES: tuple[str, ...] = (
    "marker_recon",
    "static_leveling",
    "ik",
    "shod_projection",
    "calibrated_v42",
    "live_contact",
)
SIGNALS: tuple[str, ...] = (
    "shank_pitch_deg",
    "calcaneus_pitch_deg",
    "outsole_pitch_deg",
    "ankle_angle_deg",
    "ankle_coord_deg",
)
MODES: tuple[str, ...] = ("absolute", "excursion")
SIDES: tuple[str, ...] = ("right", "left")
DEFAULT_SUBJECTS: tuple[str, ...] = ("F06", "F11")
DEFAULT_SPLITS: tuple[str, ...] = ("held-out", "train")
DEFAULT_THRESHOLDS: tuple[int, ...] = (100, 200)
MIN_STRIDES_PER_TRIAL = 3
N_STANCE_POINTS = 101

CODEX_REFERENCE_HELD_OUT_RIGHT_100N: dict[str, dict[str, float]] = {
    "v3d_export": {
        "F06_td": 2.52,
        "F11_td": 3.94,
        "F06_p50": 0.72,
        "F11_p50": 3.44,
        "D_p50": 2.72,
        "F11_excursion_p50": -0.51,
    },
    "calibrated_v42": {
        "F06_td": -2.67,
        "F11_td": 2.00,
        "F06_p50": -1.67,
        "F11_p50": -1.39,
        "D_p50": 0.28,
        "F11_excursion_p50": -3.39,
    },
    "live_contact": {
        "F06_td": -0.72,
        "F11_td": 1.15,
        "F06_p50": -1.18,
        "F11_p50": -0.47,
        "D_p50": 0.71,
        "F11_excursion_p50": -1.63,
    },
}

COMMON_COORD_SPEC: dict[str, Any] = {
    "lab_axes": {
        "+X": "anterior / treadmill progression (Visual3D +Y)",
        "+Y": "medial-lateral left (+Z x +X; Visual3D -X)",
        "+Z": "superior / vertical up (Visual3D +Z)",
    },
    "rotation_axis": "+Y (lab left), right-handed",
    "signals": {
        "shank_pitch_deg": "atan2(u_shank_x, u_shank_z); 0=vertical, +=forward lean (knee ahead of ankle)",
        "calcaneus_pitch_deg": "atan2(-f_calcn_z, f_calcn_x); 0=horizontal, +=toes-down / heel-up",
        "outsole_pitch_deg": (
            "atan2(-f_outsole_z, f_outsole_x); 0=flat outsole, +=toes-down / heel-up. "
            "marker_recon uses marker heel(CAL2/3)->ball(MT1H/5H); static_leveling..live_contact "
            "use digital-shoe lower-hull flat contact tangent rigidly attached to calcn."
        ),
        "ankle_angle_deg": "shank_pitch_deg - calcaneus_pitch_deg (+ = dorsiflexion)",
        "ankle_coord_deg": (
            "Native sagittal ankle coordinate (+ = dorsiflexion): V3D R/LAnkleAngle_X in v3d_export, "
            "common lab-sagittal in marker_recon/static_leveling, MuJoCo ankle_angle_{r,l} in "
            "ik/shod_projection/calibrated_v42, bio_q_sag_rad[..., 2] in live_contact."
        ),
    },
    "excursion_definition": "angle(stance_pct) - angle(0%) [touchdown-relative]",
    "contrast_definition": "Delta = Dev3 - FR3 per runner; interaction D = Delta_F11 - Delta_F06",
    "min_accepted_strides_per_trial": MIN_STRIDES_PER_TRIAL,
}

DIAG_JOINT_SUFFIXES: tuple[str, ...] = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
)


def lab_shank_pitch_deg(shank_rot: np.ndarray) -> np.ndarray:
    """Forward tilt [deg] of shank superior axis (+Z column) in lab X-Z plane (+ = forward lean)."""
    u = np.asarray(shank_rot, dtype=np.float64)[..., :, 2]
    return np.rad2deg(np.arctan2(u[..., 0], u[..., 2]))


def lab_anterior_pitch_deg(vec_or_rot: np.ndarray) -> np.ndarray:
    """Downward tilt [deg] of an anterior axis (+X column if matrix) in lab X-Z plane (+ = toes-down)."""
    arr = np.asarray(vec_or_rot, dtype=np.float64)
    f = arr[..., :, 0] if arr.ndim >= 2 and arr.shape[-2:] == (3, 3) else arr
    return np.rad2deg(np.arctan2(-f[..., 2], f[..., 0]))


def outsole_vec_from_calcn(calcn_rot: np.ndarray, hull_pitch_deg: np.ndarray | float) -> np.ndarray:
    """Lab-frame anterior tangent of the shoe outsole lower hull attached rigidly to ``calcn_rot``."""
    h = np.deg2rad(np.asarray(hull_pitch_deg, dtype=np.float64))
    local = np.zeros((*h.shape, 3), dtype=np.float64)
    local[..., 0] = np.cos(h)
    local[..., 2] = np.sin(h)
    return np.einsum("...ij,...j->...i", np.asarray(calcn_rot, dtype=np.float64), local)


def extract_stage_signals(
    shank_rot: np.ndarray,
    calcn_rot: np.ndarray,
    *,
    outsole_vec: np.ndarray | None = None,
    hull_pitch_deg: np.ndarray | float | None = None,
    ankle_coord_deg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute all 5 standardized per-frame signals ``(T, 2)`` in the common lab frame."""
    shank_p = lab_shank_pitch_deg(shank_rot)
    calcn_p = lab_anterior_pitch_deg(calcn_rot)
    if outsole_vec is not None:
        outsole_p = lab_anterior_pitch_deg(outsole_vec)
    elif hull_pitch_deg is not None:
        outsole_p = lab_anterior_pitch_deg(outsole_vec_from_calcn(calcn_rot, hull_pitch_deg))
    else:
        outsole_p = calcn_p.copy()
    ankle_common = shank_p - calcn_p
    ankle_native = ankle_common.copy() if ankle_coord_deg is None else np.asarray(ankle_coord_deg, dtype=np.float64)
    return {
        "shank_pitch_deg": shank_p,
        "calcaneus_pitch_deg": calcn_p,
        "outsole_pitch_deg": outsole_p,
        "ankle_angle_deg": ankle_common,
        "ankle_coord_deg": ankle_native,
    }


def resample_stance_curves(
    signal: np.ndarray,
    force_z: np.ndarray,
    events: list[tuple[int, int]],
    threshold_n: float,
    n_points: int = N_STANCE_POINTS,
) -> np.ndarray:
    """Slice accepted strides from TD to first ``force_z <= threshold_n`` and resample to 0..100% stance."""
    curves: list[np.ndarray] = []
    sig = np.asarray(signal, dtype=np.float64)
    fz = np.asarray(force_z, dtype=np.float64)
    for start_f, end_f in events:
        if start_f < 0 or end_f > len(fz) or end_f <= start_f + 1:
            continue
        idx = np.flatnonzero(fz[start_f + 1 : end_f] <= float(threshold_n))
        if not len(idx):
            continue
        stop = start_f + 1 + int(idx[0])
        if stop > len(sig):
            continue
        seg = sig[start_f:stop]
        if len(seg) < 2 or not np.all(np.isfinite(seg)):
            continue
        grid = np.linspace(0.0, len(seg) - 1, n_points)
        curves.append(np.interp(grid, np.arange(len(seg), dtype=np.float64), seg))
    if not curves:
        return np.empty((0, n_points), dtype=np.float64)
    return np.stack(curves, axis=0)


def to_excursion(curves: np.ndarray) -> np.ndarray:
    """Touchdown-relative excursion ``angle(t) - angle(TD)``."""
    arr = np.asarray(curves, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return arr - arr[..., :1]


def _default_repo_data_root() -> Path:
    """Resolve the repository root that holds ``data/subjects`` and ``logs/subjects``."""
    env_root = os.environ.get("SHOEMIMIC_DATA_ROOT")
    if env_root:
        return Path(env_root)
    if (REPO_ROOT / "data" / "subjects").is_dir() and (REPO_ROOT / "logs" / "subjects").is_dir():
        return REPO_ROOT
    fallback = Path("D:/Biomotions/shoemimic")
    if (fallback / "data" / "subjects").is_dir():
        return fallback
    return REPO_ROOT


def _resolve_model_rest_frames(subject_scale) -> tuple[mujoco.MjModel, ModelInfo, np.ndarray, np.ndarray, np.ndarray]:
    """Return locomotion MuJoCo model, ModelInfo, ``rest_rot`` (2,3,3,3), ``frames_at_rest`` (2,3,3,3), ``rest_body`` (3,3)."""
    model = mshuman700.compiled_model(locomotion=True, subject_scale=subject_scale)
    info = ModelInfo(model)
    data = mujoco.MjData(model)
    rest = model.qpos0.copy()
    q_neutral = rest[model.jnt_qposadr[info.indep_ids]]
    data.qpos[7:] = info.full_joint_pos(q_neutral)[0]
    mujoco.mj_kinematics(model, data)
    segment_ids = np.array([
        [model.body(f"{body}_{side}").id for body in ("femur", "tibia", "calcn")] for side in ("r", "l")
    ])
    center_ids = np.array([
        [model.body(f"{body}_{side}").id for body in ("femur", "tibia", "talus")] for side in ("r", "l")
    ])
    rest_rot = data.xmat[segment_ids].reshape(2, 3, 3, 3).copy()
    rest_centers = data.xpos[center_ids].copy()
    frames_at_rest = np.empty((2, 3, 3, 3), dtype=np.float64)
    for i in range(2):
        r_hip, r_knee, r_ankle = rest_centers[i]
        frames_at_rest[i] = np.stack((
            iv3d.segment_frame(np.array([0.0, 1.0, 0.0]), r_hip - r_knee),
            iv3d.segment_frame(np.array([0.0, 1.0, 0.0]), r_knee - r_ankle),
            np.eye(3),
        ))
    rest_body = Rotation.from_quat(rest[3:7], scalar_first=True).as_matrix()
    return model, info, rest_rot, frames_at_rest, rest_body


def fk_calibrated_clip_signals(
    clip_npz: Path,
    subject_scale,
    hull_pitches_deg: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Compute common lab-frame signals for an archived ``calibrated_v42`` clip via MuJoCo FK.

    Returns ``(signals_dict, grf_z_n, canonical_root_z_shift_m)``.
    """
    model, info, rest_rot, frames_at_rest, rest_body = _resolve_model_rest_frames(subject_scale)
    data = mujoco.MjData(model)
    tibia_ids = [model.body(f"tibia_{s}").id for s in ("r", "l")]
    calcn_ids = [model.body(f"calcn_{s}").id for s in ("r", "l")]

    with np.load(clip_npz, allow_pickle=True) as d:
        root_pos = np.asarray(d["root_pos"], dtype=np.float64)
        root_quat = np.asarray(d["root_quat"], dtype=np.float64)
        joint_pos = np.asarray(d["joint_pos"], dtype=np.float64)
        joint_names = [str(x) for x in d["joint_names"]]
        grf_z_n = np.asarray(d["grf_z_n"], dtype=np.float64)
        z_shift = float(d["canonical_root_z_shift_m"]) if "canonical_root_z_shift_m" in d.files else 0.0

    # Map clip joint columns onto locomotion model independent coordinates (filling missing MTP with 0).
    col_map = [joint_names.index(name) if name in joint_names else -1 for name in info.indep_names]
    n_frames = len(root_pos)
    q_indep = np.zeros((n_frames, len(info.indep_names)), dtype=np.float64)
    for dst_i, src_i in enumerate(col_map):
        if src_i >= 0:
            q_indep[:, dst_i] = joint_pos[:, src_i]

    root_mats = Rotation.from_quat(root_quat, scalar_first=True).as_matrix()
    root_body_quats = Rotation.from_matrix(root_mats @ rest_body).as_quat(scalar_first=True)
    full_q = info.full_joint_pos(q_indep)[0]

    tibia_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
    calcn_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
    for t in range(n_frames):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = root_body_quats[t]
        data.qpos[7:] = full_q[t]
        mujoco.mj_kinematics(model, data)
        tibia_xmat[t] = data.xmat[tibia_ids].reshape(2, 3, 3)
        calcn_xmat[t] = data.xmat[calcn_ids].reshape(2, 3, 3)

    shank_rot = np.einsum("tsij,skj,skl->tsil", tibia_xmat, rest_rot[:, 1], frames_at_rest[:, 1])
    calcn_rot = np.einsum("tsij,skj->tsik", calcn_xmat, rest_rot[:, 2])
    ank_r = joint_names.index("ankle_angle_r")
    ank_l = joint_names.index("ankle_angle_l")
    ankle_coord_deg = np.rad2deg(joint_pos[:, [ank_r, ank_l]])
    signals = extract_stage_signals(
        shank_rot, calcn_rot, hull_pitch_deg=hull_pitches_deg, ankle_coord_deg=ankle_coord_deg
    )
    return signals, grf_z_n, z_shift


def fk_live_rollout_signals(
    rollout_npz: Path,
    trial_name: str,
    subject_scale,
    hull_pitches_deg: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute common lab-frame signals for one trial inside a ``bio-rollout.npz`` replay."""
    model, _, rest_rot, frames_at_rest, _ = _resolve_model_rest_frames(subject_scale)
    data = mujoco.MjData(model)
    tibia_ids = [model.body(f"tibia_{s}").id for s in ("r", "l")]
    calcn_ids = [model.body(f"calcn_{s}").id for s in ("r", "l")]

    with np.load(rollout_npz, allow_pickle=True) as b:
        names = [Path(str(x)).stem for x in b["names"]]
        clip_idx = names.index(trial_name)
        qpos_key = "bio_qpos_last" if "bio_qpos_last" in b.files else "qpos"
        qpos_seq = np.asarray(b[qpos_key][:, clip_idx], dtype=np.float64)
        ankle_coord_deg = np.rad2deg(np.asarray(b["bio_q_sag_rad"][:, clip_idx, :, 2], dtype=np.float64))
        grf_z_n = np.asarray(b["bio_grf_xyz_n"][:, clip_idx, :, 2], dtype=np.float64)

    n_frames = len(qpos_seq)
    tibia_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
    calcn_xmat = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
    for t in range(n_frames):
        data.qpos[:] = qpos_seq[t]
        mujoco.mj_kinematics(model, data)
        tibia_xmat[t] = data.xmat[tibia_ids].reshape(2, 3, 3)
        calcn_xmat[t] = data.xmat[calcn_ids].reshape(2, 3, 3)

    shank_rot = np.einsum("tsij,skj,skl->tsil", tibia_xmat, rest_rot[:, 1], frames_at_rest[:, 1])
    calcn_rot = np.einsum("tsij,skj->tsik", calcn_xmat, rest_rot[:, 2])
    signals = extract_stage_signals(
        shank_rot, calcn_rot, hull_pitch_deg=hull_pitches_deg, ankle_coord_deg=ankle_coord_deg
    )
    return signals, grf_z_n


def resolve_clip_retarget_params(calibrated_npz: Path, subject_root: Path, shoe: str) -> dict[str, Any]:
    """Recover exact ``import_clip`` arguments and provenance for a ``calibrated_v42`` clip."""
    grf_json = calibrated_npz.with_suffix(".grf.json")
    qc_path: Path | None = None
    if grf_json.is_file():
        grf_meta = json.loads(grf_json.read_text(encoding="utf-8-sig"))
        raw_clip = Path(grf_meta["clip"])
        cand = raw_clip.with_suffix(".qc.json")
        if cand.is_file():
            qc_path = cand
    if qc_path is None:
        rel = calibrated_npz.relative_to(subject_root / "calibrated_v42")
        qc_path = (subject_root / "retargeted_long" / rel).with_suffix(".qc.json")
    if not qc_path.is_file():
        raise FileNotFoundError(f"Missing retarget QC sidecar for {calibrated_npz}: {qc_path}")
    qc = json.loads(qc_path.read_text(encoding="utf-8-sig"))

    cal_path = subject_root / "shoe_calibrations_v42" / f"{shoe}_summary.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8-sig")) if cal_path.is_file() else {}
    sm = cal.get("shoe_mount", {})
    if "right_artifact" in sm and "left_artifact" in sm:
        shoe_artifacts = (Path(sm["right_artifact"]), Path(sm["left_artifact"]))
    else:
        shoe_keys = list(qc.get("shod_projection", {}).get("shoe_sha256_right_then_left", {}).keys())
        if len(shoe_keys) != 2:
            raise ValueError(f"Cannot resolve shoe artifacts for {calibrated_npz}")
        shoe_artifacts = (Path(shoe_keys[0]), Path(shoe_keys[1]))

    plantar_meshes = (
        (Path(sm["right_plantar_mesh"]), Path(sm["left_plantar_mesh"]))
        if sm.get("right_plantar_mesh") and sm.get("left_plantar_mesh")
        else None
    )
    toe_rest = (
        (float(sm["right_toe_rest_deg"]), float(sm["left_toe_rest_deg"]))
        if "right_toe_rest_deg" in sm and "left_toe_rest_deg" in sm
        else None
    )
    pelvis_tr = qc.get("pelvis_neutral_tilt_roll_deg")
    return {
        "qc_path": qc_path,
        "qc": qc,
        "cal_path": cal_path if cal_path.is_file() else None,
        "source_trial": Path(qc["source_trial"]),
        "start": int(qc["source_start_frame_zero_based"]),
        "frames": int(qc["frames"]),
        "subject_scale": resolve_subject_scale(json.dumps(qc["subject_scale"])) if "subject_scale" in qc else None,
        "shoe_artifacts": shoe_artifacts,
        "plantar_meshes": plantar_meshes,
        "shoe_toe_rest_deg": toe_rest,
        "pelvis_neutral_tilt_roll_deg": (float(pelvis_tr[0]), float(pelvis_tr[1])) if pelvis_tr is not None else None,
        "shod_ground_offset_m": qc.get("shod_projection", {}).get("shod_ground_offset_m"),
        "zero_slip": "zero_slip" in qc.get("shod_projection", {}),
        "shoe_height_offset": float(qc.get("shod_projection", {}).get("uniform_reference_height_offset_m", 0.0)),
    }


def _read_v3d_ankle_angles(v3d_dir: Path, sample_offset_k: int, n_frames: int) -> np.ndarray:
    """Read Visual3D ``RAnkleAngle`` / ``LAnkleAngle`` X columns [deg] matching ``trace_angles.py``."""
    raw = np.loadtxt(v3d_dir / "joint_xyz.txt", skiprows=5, usecols=(25, 61))
    return np.asarray(raw[sample_offset_k : sample_offset_k + n_frames], dtype=np.float64)


def _trace_human_clip_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run opt-in traced ``import_clip`` + ``calibrated_v42`` FK for one clip and extract stance curves."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    calibrated_npz = Path(task["calibrated_npz"])
    subject_root = Path(task["subject_root"])
    shoe = str(task["shoe"])
    params = resolve_clip_retarget_params(calibrated_npz, subject_root, shoe)

    stage_trace: dict[str, Any] = {}
    iv3d.import_clip(
        params["source_trial"],
        None,
        start=params["start"],
        frames=params["frames"],
        speed=None,
        shoe_artifacts=params["shoe_artifacts"],
        shoe_height_offset=params["shoe_height_offset"],
        zero_slip=params["zero_slip"],
        subject_scale=params["subject_scale"],
        shoe_toe_rest_deg=params["shoe_toe_rest_deg"],
        pelvis_neutral_tilt_roll_deg=params["pelvis_neutral_tilt_roll_deg"],
        shod_ground_offset_m=params["shod_ground_offset_m"],
        plantar_meshes=params["plantar_meshes"],
        stage_trace=stage_trace,
    )

    hull_pitches = np.asarray(stage_trace["shoe_hull_pitches_deg"], dtype=np.float64)
    level_pitches = np.asarray(stage_trace["shoe_level_pitches_deg"], dtype=np.float64)

    cal_signals, grf_z_n, z_shift = fk_calibrated_clip_signals(
        calibrated_npz, params["subject_scale"], hull_pitches
    )
    n_frames = len(grf_z_n)

    # Extract per-frame standardized signals for every pre-live stage.
    stage_signals: dict[str, dict[str, np.ndarray]] = {}
    v3d_ank = _read_v3d_ankle_angles(Path(task["v3d_dir"]), int(task["sample_offset_k"]), n_frames)
    nan_arr = np.full((n_frames, 2), np.nan, dtype=np.float64)
    stage_signals["v3d_export"] = {
        "shank_pitch_deg": nan_arr,
        "calcaneus_pitch_deg": nan_arr,
        "outsole_pitch_deg": nan_arr,
        "ankle_angle_deg": v3d_ank,
        "ankle_coord_deg": v3d_ank,
    }
    mkr = stage_trace["stage_marker_recon"]
    stage_signals["marker_recon"] = extract_stage_signals(
        mkr["shank_rot"], mkr["calcn_rot"], outsole_vec=mkr["marker_outsole_vec"]
    )
    lvl = stage_trace["stage_static_leveling"]
    stage_signals["static_leveling"] = extract_stage_signals(
        lvl["shank_rot"], lvl["calcn_rot"], hull_pitch_deg=hull_pitches
    )
    ik = stage_trace["stage_ik"]
    ik_ank_idx = [ik["indep_names"].index("ankle_angle_r"), ik["indep_names"].index("ankle_angle_l")]
    stage_signals["ik"] = extract_stage_signals(
        ik["shank_rot"],
        ik["calcn_rot"],
        hull_pitch_deg=hull_pitches,
        ankle_coord_deg=np.rad2deg(ik["joint_pos"][:, ik_ank_idx]),
    )
    shod = stage_trace["stage_shod_projection"]
    shod_ank_idx = [shod["indep_names"].index("ankle_angle_r"), shod["indep_names"].index("ankle_angle_l")]
    stage_signals["shod_projection"] = extract_stage_signals(
        shod["shank_rot"],
        shod["calcn_rot"],
        hull_pitch_deg=hull_pitches,
        ankle_coord_deg=np.rad2deg(shod["joint_pos"][:, shod_ank_idx]),
    )
    stage_signals["calibrated_v42"] = cal_signals

    # Verify parity between traced shod_projection and archived calibrated_v42.
    retarget_vs_cal_max_deg = float(
        np.max(np.abs(stage_signals["shod_projection"]["ankle_coord_deg"] - cal_signals["ankle_coord_deg"]))
    )

    # Resample per-trial angle curves and solver diagnostics on matched accepted human stances.
    trial_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    for (side, thr), events in task["events_by_side_thr"].items():
        side_i = 0 if side == "right" else 1
        side_sfx = "r" if side == "right" else "l"
        fz = grf_z_n[:, side_i]
        for st_name in ("v3d_export", "marker_recon", "static_leveling", "ik", "shod_projection", "calibrated_v42"):
            sigs = stage_signals[st_name]
            for sig_name in SIGNALS:
                arr = sigs[sig_name][:, side_i]
                if np.all(np.isnan(arr)):
                    continue
                curves_abs = resample_stance_curves(arr, fz, events, thr)
                if len(curves_abs) < MIN_STRIDES_PER_TRIAL:
                    continue
                for mode, curves in (("absolute", curves_abs), ("excursion", to_excursion(curves_abs))):
                    mean_curve = np.mean(curves, axis=0)
                    trial_rows.append(
                        _make_trial_row(
                            subject=task["subject"],
                            split=task["split"],
                            trial=task["trial"],
                            shoe=shoe,
                            side=side,
                            threshold_n=int(thr),
                            stage=st_name,
                            checkpoint="human",
                            signal=sig_name,
                            mode=mode,
                            n_strides=len(curves),
                            curve=mean_curve,
                        )
                    )

        # Solver diagnostics by stance phase for IK and shod_projection.
        for st_name, st_dict in (("ik", ik), ("shod_projection", shod)):
            names = st_dict["indep_names"]
            lim = st_dict["joint_at_limit"]
            side_lim_cols = [names.index(f"{base}_{side_sfx}") for base in DIAG_JOINT_SUFFIXES]
            metrics: dict[str, np.ndarray] = {
                "nfev": np.asarray(st_dict["nfev"], dtype=np.float64),
                "retry_rate": (np.asarray(st_dict["retries"]) > 0).astype(np.float64),
                "limit_any": np.any(lim[:, side_lim_cols], axis=1).astype(np.float64),
            }
            for base, col in zip(DIAG_JOINT_SUFFIXES, side_lim_cols, strict=True):
                metrics[f"limit_{base}"] = lim[:, col].astype(np.float64)
            if st_name == "ik":
                metrics["femur_rot_err_deg"] = st_dict["segment_error_deg"][:, side_i, 0]
                metrics["shank_rot_err_deg"] = st_dict["segment_error_deg"][:, side_i, 1]
                metrics["calcn_rot_err_deg"] = st_dict["segment_error_deg"][:, side_i, 2]
                metrics["ankle_center_err_mm"] = 1000.0 * st_dict["center_error_m"][:, side_i, 2]
            else:
                metrics["retry_status0_rate"] = np.asarray(st_dict["retry_status0"], dtype=np.float64)
                metrics["retry_safe_rate"] = np.asarray(st_dict["retry_safe"], dtype=np.float64)
                metrics["shank_rot_err_deg"] = st_dict["shank_rotation_error_deg"][:, side_i]
                metrics["calcn_rot_err_deg"] = st_dict["rotation_error_deg"][:, side_i]
                metrics["calcn_pos_err_mm"] = 1000.0 * np.linalg.norm(
                    st_dict["position_error_m"][:, side_i], axis=-1
                )
                metrics["foot_weight"] = st_dict["foot_weight"][:, side_i]

            for m_name, m_arr in metrics.items():
                curves = resample_stance_curves(m_arr, fz, events, thr)
                if len(curves) < MIN_STRIDES_PER_TRIAL:
                    continue
                diag_rows.append(
                    _make_diag_row(
                        subject=task["subject"],
                        split=task["split"],
                        trial=task["trial"],
                        shoe=shoe,
                        side=side,
                        threshold_n=int(thr),
                        stage=st_name,
                        metric=m_name,
                        n_strides=len(curves),
                        curves=curves,
                    )
                )

    clip_meta = {
        "subject": task["subject"],
        "split": task["split"],
        "trial": task["trial"],
        "shoe": shoe,
        "calibrated_npz": str(calibrated_npz),
        "qc_path": str(params["qc_path"]),
        "frames": n_frames,
        "canonical_root_z_shift_m": z_shift,
        "shoe_level_pitches_deg_r_l": [round(float(x), 4) for x in level_pitches],
        "shoe_hull_pitches_deg_r_l": [round(float(x), 4) for x in hull_pitches],
        "shod_vs_calibrated_v42_max_ankle_diff_deg": round(retarget_vs_cal_max_deg, 4),
        "ik_total_retries": int(np.sum(ik["retries"])),
        "shod_total_retries": int(np.sum(shod["retries"])),
        "shod_retry_status0_frames": int(np.sum(shod["retry_status0"])),
        "shod_retry_safe_frames": int(np.sum(shod["retry_safe"])),
    }
    return {
        "trial_rows": trial_rows,
        "diag_rows": diag_rows,
        "clip_meta": clip_meta,
        "hull_pitches_deg": hull_pitches.tolist(),
        "subject_scale_json": json.dumps(params["qc"]["subject_scale"]) if "subject_scale" in params["qc"] else None,
    }


def _make_trial_row(
    *,
    subject: str,
    split: str,
    trial: str,
    shoe: str,
    side: str,
    threshold_n: int,
    stage: str,
    checkpoint: str,
    signal: str,
    mode: str,
    n_strides: int,
    curve: np.ndarray,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "subject": subject,
        "split": split,
        "trial": trial,
        "shoe": shoe,
        "side": side,
        "threshold_n": int(threshold_n),
        "stage": stage,
        "checkpoint": checkpoint,
        "signal": signal,
        "mode": mode,
        "n_strides": int(n_strides),
        "td": float(curve[0]),
        "p25": float(curve[25]),
        "p50": float(curve[50]),
        "p75": float(curve[75]),
        "to": float(curve[100]),
        "stance_mean": float(np.mean(curve)),
    }
    for i in range(N_STANCE_POINTS):
        row[f"p{i}"] = float(curve[i])
    return row


def _make_diag_row(
    *,
    subject: str,
    split: str,
    trial: str,
    shoe: str,
    side: str,
    threshold_n: int,
    stage: str,
    metric: str,
    n_strides: int,
    curves: np.ndarray,
) -> dict[str, Any]:
    mean_curve = np.mean(curves, axis=0)
    row: dict[str, Any] = {
        "subject": subject,
        "split": split,
        "trial": trial,
        "shoe": shoe,
        "side": side,
        "threshold_n": int(threshold_n),
        "stage": stage,
        "metric": metric,
        "n_strides": int(n_strides),
        "td": float(mean_curve[0]),
        "early_0_33_mean": float(np.mean(mean_curve[:34])),
        "mid_33_67_mean": float(np.mean(mean_curve[33:68])),
        "p50": float(mean_curve[50]),
        "late_67_100_mean": float(np.mean(mean_curve[67:])),
        "to": float(mean_curve[100]),
        "stance_mean": float(np.mean(curves)),
        "stance_p95": float(np.percentile(curves, 95)),
        "stance_max": float(np.max(curves)),
    }
    for i in range(N_STANCE_POINTS):
        row[f"p{i}"] = float(mean_curve[i])
    return row


def load_rejection_events(
    data_root: Path,
    subjects: tuple[str, ...],
    splits: tuple[str, ...],
    thresholds: tuple[int, ...],
) -> tuple[dict[tuple, list[tuple[int, int]]], dict[tuple, dict[str, Any]], dict[tuple, int]]:
    """Read ``rejection_table.csv`` for each subject, preserving accepted events and stride counts."""
    thr_set = {int(t) for t in thresholds}
    split_set = set(splits)
    events: dict[tuple, list[tuple[int, int]]] = collections.defaultdict(list)
    meta: dict[tuple, dict[str, Any]] = {}
    accepted_counts: dict[tuple, int] = collections.defaultdict(int)

    for subj in subjects:
        rej_path = data_root / "logs" / "subjects" / subj / "v44.1-work" / "rejection_table.csv"
        if not rej_path.is_file():
            raise FileNotFoundError(f"Missing rejection table: {rej_path}")
        with rej_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                split = r["split"]
                thr = int(round(float(r["threshold_n"])))
                if split not in split_set or thr not in thr_set:
                    continue
                if r["accepted"] != "True":
                    continue
                key = (
                    subj,
                    r["source"],
                    split,
                    r["checkpoint"],
                    r["shoe"],
                    r["trial"],
                    r["file"],
                    r["side"],
                    thr,
                )
                events[key].append((int(r["start_frame"]), int(r["end_frame"])))
                accepted_counts[(subj, r["source"], split, r["shoe"], r["trial"], r["side"], thr)] += 1
                if key not in meta:
                    meta[key] = {
                        "v3d_dir": r["v3d_dir"],
                        "sample_offset_k": int(r["sample_offset_k"]),
                    }
    return events, meta, accepted_counts


def compute_stage_summaries(
    trial_rows: list[dict[str, Any]],
    *,
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    sides: tuple[str, ...] = SIDES,
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
    accepted_counts: dict[tuple, int] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate FR3, Dev3, ``Delta = Dev3 - FR3``, and ``D = Delta_F11 - Delta_F06`` cleanly."""
    # Group curves by (subject, split, side, threshold_n, stage, signal, mode, shoe, trial)
    # averaging across checkpoints within each trial first so trials are weighted equally.
    grouped: dict[tuple, list[np.ndarray]] = collections.defaultdict(list)
    for r in trial_rows:
        curve = np.array([float(r[f"p{i}"]) for i in range(N_STANCE_POINTS)], dtype=np.float64)
        key = (
            r["subject"],
            r["split"],
            r["side"],
            int(r["threshold_n"]),
            r["stage"],
            r["signal"],
            r["mode"],
            r["shoe"],
            r["trial"],
        )
        grouped[key].append(curve)

    def _shoe_mean(subj: str, split: str, side: str, thr: int, stage: str, sig: str, mode: str, shoe: str):
        trial_curves = []
        trials_used = []
        for k, curves in sorted(grouped.items()):
            if k[:8] == (subj, split, side, thr, stage, sig, mode, shoe):
                trial_curves.append(np.mean(curves, axis=0))
                trials_used.append(k[8])
        if not trial_curves:
            return None, []
        return np.mean(trial_curves, axis=0), trials_used

    def _reason_missing(subj: str, split: str, side: str, thr: int, stage: str, missing_shoes: list[str]) -> str:
        src = "sim" if stage == "live_contact" else "human"
        parts = []
        for sh in missing_shoes:
            cnt = 0
            if accepted_counts is not None:
                cnt = max(
                    (
                        v
                        for (s, sr, sp, sho, _tr, sd, th), v in accepted_counts.items()
                        if (s, sr, sp, sho, sd, th) == (subj, src, split, sh, side, thr)
                    ),
                    default=0,
                )
            parts.append(f"{subj} {split} {side} {sh} <{MIN_STRIDES_PER_TRIAL} accepted strides (max={cnt})")
        return "; ".join(parts)

    def _summary_row(
        *,
        entity: str,
        metric_kind: str,
        split: str,
        side: str,
        thr: int,
        stage: str,
        sig: str,
        mode: str,
        available: bool,
        reason: str,
        n_dev3: int,
        n_fr3: int,
        curve: np.ndarray | None,
    ) -> dict[str, Any]:
        c = np.full(N_STANCE_POINTS, np.nan, dtype=np.float64) if curve is None else curve
        row: dict[str, Any] = {
            "entity": entity,
            "metric_kind": metric_kind,
            "split": split,
            "side": side,
            "threshold_n": int(thr),
            "stage": stage,
            "signal": sig,
            "mode": mode,
            "available": bool(available),
            "unavailable_reason": reason,
            "n_trials_dev3": int(n_dev3),
            "n_trials_fr3": int(n_fr3),
            "td": float(c[0]),
            "p25": float(c[25]),
            "p50": float(c[50]),
            "p75": float(c[75]),
            "to": float(c[100]),
            "stance_mean": float(np.nanmean(c)) if np.any(np.isfinite(c)) else float("nan"),
        }
        for i in range(N_STANCE_POINTS):
            row[f"p{i}"] = float(c[i])
        return row

    out: list[dict[str, Any]] = []
    for split in splits:
        for side in sides:
            for thr in thresholds:
                for stage in STAGES:
                    for sig in SIGNALS:
                        if stage == "v3d_export" and sig not in ("ankle_angle_deg", "ankle_coord_deg"):
                            continue
                        for mode in MODES:
                            deltas: dict[str, np.ndarray | None] = {}
                            reasons: dict[str, str] = {}
                            for subj in subjects:
                                dev_c, dev_t = _shoe_mean(subj, split, side, thr, stage, sig, mode, "Dev3")
                                fr_c, fr_t = _shoe_mean(subj, split, side, thr, stage, sig, mode, "FR3")
                                out.append(
                                    _summary_row(
                                        entity=subj,
                                        metric_kind="Dev3_mean",
                                        split=split,
                                        side=side,
                                        thr=thr,
                                        stage=stage,
                                        sig=sig,
                                        mode=mode,
                                        available=dev_c is not None,
                                        reason="" if dev_c is not None else _reason_missing(subj, split, side, thr, stage, ["Dev3"]),
                                        n_dev3=len(dev_t),
                                        n_fr3=len(fr_t),
                                        curve=dev_c,
                                    )
                                )
                                out.append(
                                    _summary_row(
                                        entity=subj,
                                        metric_kind="FR3_mean",
                                        split=split,
                                        side=side,
                                        thr=thr,
                                        stage=stage,
                                        sig=sig,
                                        mode=mode,
                                        available=fr_c is not None,
                                        reason="" if fr_c is not None else _reason_missing(subj, split, side, thr, stage, ["FR3"]),
                                        n_dev3=len(dev_t),
                                        n_fr3=len(fr_t),
                                        curve=fr_c,
                                    )
                                )
                                missing = []
                                if dev_c is None:
                                    missing.append("Dev3")
                                if fr_c is None:
                                    missing.append("FR3")
                                if not missing:
                                    delta_c = dev_c - fr_c
                                    deltas[subj] = delta_c
                                    reasons[subj] = ""
                                    out.append(
                                        _summary_row(
                                            entity=subj,
                                            metric_kind="Delta",
                                            split=split,
                                            side=side,
                                            thr=thr,
                                            stage=stage,
                                            sig=sig,
                                            mode=mode,
                                            available=True,
                                            reason="",
                                            n_dev3=len(dev_t),
                                            n_fr3=len(fr_t),
                                            curve=delta_c,
                                        )
                                    )
                                else:
                                    deltas[subj] = None
                                    reasons[subj] = _reason_missing(subj, split, side, thr, stage, missing)
                                    out.append(
                                        _summary_row(
                                            entity=subj,
                                            metric_kind="Delta",
                                            split=split,
                                            side=side,
                                            thr=thr,
                                            stage=stage,
                                            sig=sig,
                                            mode=mode,
                                            available=False,
                                            reason=reasons[subj],
                                            n_dev3=len(dev_t),
                                            n_fr3=len(fr_t),
                                            curve=None,
                                        )
                                    )

                            if len(subjects) >= 2 and "F06" in subjects and "F11" in subjects:
                                d_f06, d_f11 = deltas.get("F06"), deltas.get("F11")
                                if d_f06 is not None and d_f11 is not None:
                                    out.append(
                                        _summary_row(
                                            entity="F11_minus_F06",
                                            metric_kind="D",
                                            split=split,
                                            side=side,
                                            thr=thr,
                                            stage=stage,
                                            sig=sig,
                                            mode=mode,
                                            available=True,
                                            reason="",
                                            n_dev3=0,
                                            n_fr3=0,
                                            curve=d_f11 - d_f06,
                                        )
                                    )
                                else:
                                    r_comb = "; ".join(x for x in (reasons.get("F11", ""), reasons.get("F06", "")) if x)
                                    out.append(
                                        _summary_row(
                                            entity="F11_minus_F06",
                                            metric_kind="D",
                                            split=split,
                                            side=side,
                                            thr=thr,
                                            stage=stage,
                                            sig=sig,
                                            mode=mode,
                                            available=False,
                                            reason=r_comb,
                                            n_dev3=0,
                                            n_fr3=0,
                                            curve=None,
                                        )
                                    )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _stage_color(stage: str) -> str:
    return {
        "v3d_export": "#174e77",
        "marker_recon": "#2b8cbe",
        "static_leveling": "#7b3294",
        "ik": "#e66101",
        "shod_projection": "#d95f02",
        "calibrated_v42": "#b2182b",
        "live_contact": "#128171",
    }.get(stage, "#333333")


def _stage_style(stage: str) -> tuple[str, float]:
    if stage == "calibrated_v42":
        return ("--", 2.0)
    if stage == "v3d_export":
        return ("-", 2.4)
    return ("-", 1.9)


def _plot_stage_progression(
    summary_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    split: str,
    side: str,
    thr: int,
    mode: str,
) -> None:
    """Plot F06 Delta, F11 Delta, and D across every pipeline stage for all 5 signals."""
    idx = {
        (r["entity"], r["metric_kind"], r["stage"], r["signal"]): r
        for r in summary_rows
        if r["split"] == split and r["side"] == side and int(r["threshold_n"]) == int(thr) and r["mode"] == mode
    }
    x = np.arange(N_STANCE_POINTS)
    fig, axes = plt.subplots(len(SIGNALS), 3, figsize=(14.5, 13.5), sharex=True)
    cols = [
        ("F06", "Delta", "F06  Δ = Dev3 − FR3 (deg)"),
        ("F11", "Delta", "F11  Δ = Dev3 − FR3 (deg)"),
        ("F11_minus_F06", "D", "Interaction  D = ΔF11 − ΔF06 (deg)"),
    ]
    handles_all: dict[str, Any] = {}
    for row_i, sig in enumerate(SIGNALS):
        for col_i, (ent, mk, title) in enumerate(cols):
            ax = axes[row_i, col_i]
            if row_i == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            any_plotted = False
            unavail_msg = ""
            for st in STAGES:
                r = idx.get((ent, mk, st, sig))
                if r is None:
                    continue
                if not r["available"]:
                    if not unavail_msg:
                        unavail_msg = r["unavailable_reason"]
                    continue
                y = np.array([float(r[f"p{k}"]) for k in range(N_STANCE_POINTS)])
                ls, lw = _stage_style(st)
                (line,) = ax.plot(x, y, label=st, color=_stage_color(st), linestyle=ls, linewidth=lw)
                handles_all.setdefault(st, line)
                any_plotted = True
            ax.axhline(0.0, color="#666666", lw=0.8, alpha=0.7)
            ax.axvline(50.0, color="#999999", lw=0.7, ls=":", alpha=0.6)
            ax.grid(True, alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if not any_plotted:
                ax.text(
                    0.5, 0.5, f"Unavailable\n{unavail_msg or 'insufficient strides'}",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8, color="#8b0000",
                )
            if col_i == 0:
                ax.set_ylabel(sig.replace("_deg", "\n(deg)"), fontsize=9)
            if row_i == len(SIGNALS) - 1:
                ax.set_xlabel("Stance (%)")
    if handles_all:
        fig.legend(
            handles_all.values(), handles_all.keys(),
            loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(handles_all), frameon=False, fontsize=9,
        )
    fig.suptitle(
        f"v44.2A Stage Progression ({mode}) — {split} | {side} leg | {thr} N",
        fontsize=13, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_waterfall_D(
    summary_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    split: str,
    side: str,
    thr: int,
) -> None:
    """Bar chart of Delta_F06, Delta_F11, and D across stages at TD (0%) and 50% stance."""
    idx = {
        (r["entity"], r["metric_kind"], r["stage"], r["signal"], r["mode"]): r
        for r in summary_rows
        if r["split"] == split and r["side"] == side and int(r["threshold_n"]) == int(thr)
    }
    panels = [
        ("ankle_coord_deg", "absolute", "td", "Native ankle (absolute) — TD (0%)"),
        ("ankle_coord_deg", "absolute", "p50", "Native ankle (absolute) — 50% stance"),
        ("ankle_angle_deg", "absolute", "p50", "Common lab ankle (absolute) — 50% stance"),
        ("ankle_angle_deg", "excursion", "p50", "Common lab ankle (excursion) — 50% stance"),
        ("shank_pitch_deg", "excursion", "p50", "Lab shank pitch (excursion) — 50% stance"),
        ("calcaneus_pitch_deg", "excursion", "p50", "Lab calcaneus pitch (excursion) — 50% stance"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    w = 0.25
    for ax, (sig, mode, field, title) in zip(axes.flat, panels, strict=True):
        stages_here = [s for s in STAGES if not (s == "v3d_export" and sig not in ("ankle_angle_deg", "ankle_coord_deg"))]
        xs = np.arange(len(stages_here))
        for j, (ent, mk, lbl, col) in enumerate((
            ("F06", "Delta", "F06 Δ", "#1f77b4"),
            ("F11", "Delta", "F11 Δ", "#ff7f0e"),
            ("F11_minus_F06", "D", "D = ΔF11 − ΔF06", "#2ca02c"),
        )):
            vals = []
            for st in stages_here:
                r = idx.get((ent, mk, st, sig, mode))
                vals.append(float(r[field]) if r and r["available"] else np.nan)
            ax.bar(xs + (j - 1) * w, np.nan_to_num(vals, nan=0.0), width=w, label=lbl, color=col, alpha=0.88)
            for xi, v in zip(xs + (j - 1) * w, vals, strict=True):
                if np.isfinite(v):
                    ax.text(xi, v + (0.12 if v >= 0 else -0.35), f"{v:+.1f}", ha="center", fontsize=6.5)
        ax.axhline(0.0, color="#444444", lw=0.8)
        ax.set_xticks(xs, [s.replace("_", "\n") for s in stages_here], fontsize=7.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("deg")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, fontsize=10)
    fig.suptitle(
        f"v44.2A Stage-by-Stage Δ and D Waterfall — {split} | {side} leg | {thr} N",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_per_trial_stages(
    trial_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    split: str,
    side: str,
    thr: int,
) -> None:
    """Plot per-trial ankle curves (Dev3_1, Dev3_2, FR3_1, FR3_2) across key stages for F06 and F11."""
    stages_show = ("v3d_export", "marker_recon", "static_leveling", "ik", "shod_projection", "live_contact")
    trial_colors = {"FR3_1": "#1b7837", "FR3_2": "#5aae61", "Dev3_1": "#c51b7d", "Dev3_2": "#e9a3c9"}
    x = np.arange(N_STANCE_POINTS)
    fig, axes = plt.subplots(2, len(stages_show), figsize=(17.0, 6.8), sharex=True, sharey=True)
    for row_i, subj in enumerate(("F06", "F11")):
        for col_i, st in enumerate(stages_show):
            ax = axes[row_i, col_i]
            if row_i == 0:
                ax.set_title(st, fontsize=9.5, fontweight="bold")
            # Group checkpoints per trial
            by_trial: dict[str, list[np.ndarray]] = collections.defaultdict(list)
            for r in trial_rows:
                if (
                    r["subject"] == subj
                    and r["split"] == split
                    and r["side"] == side
                    and int(r["threshold_n"]) == int(thr)
                    and r["stage"] == st
                    and r["signal"] == "ankle_coord_deg"
                    and r["mode"] == "absolute"
                ):
                    by_trial[r["trial"]].append(np.array([float(r[f"p{k}"]) for k in range(N_STANCE_POINTS)]))
            for tr, curves in sorted(by_trial.items()):
                ax.plot(x, np.mean(curves, axis=0), label=tr, color=trial_colors.get(tr, "#444"), lw=1.8)
            if not by_trial:
                ax.text(0.5, 0.5, "No >=3-stride trials", transform=ax.transAxes, ha="center", va="center", fontsize=8)
            ax.axhline(0.0, color="#666", lw=0.7, alpha=0.6)
            ax.axvline(50.0, color="#999", lw=0.6, ls=":", alpha=0.6)
            ax.grid(True, alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if col_i == 0:
                ax.set_ylabel(f"{subj}\nAnkle angle (deg)")
            if row_i == 1:
                ax.set_xlabel("Stance (%)")
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle(
        f"v44.2A Per-Trial Ankle Trajectories Across Stages — {split} | {side} leg | {thr} N",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_solver_diagnostics(
    diag_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    split: str,
    side: str,
    thr: int,
) -> None:
    """Plot stance-phase solver retries, nfev, joint-limit occupancy, and segment residuals."""
    panels = [
        ("shod_projection", "retry_rate", "Shod solver retry fraction"),
        ("shod_projection", "nfev", "Shod solver evaluations (nfev)"),
        ("shod_projection", "limit_subtalar_angle", "Shod subtalar joint-limit fraction"),
        ("shod_projection", "limit_any", "Shod any-joint-limit fraction"),
        ("ik", "shank_rot_err_deg", "IK shank orientation residual (deg)"),
        ("shod_projection", "shank_rot_err_deg", "Shod shank orientation residual (deg)"),
        ("ik", "calcn_rot_err_deg", "IK calcaneus orientation residual (deg)"),
        ("shod_projection", "calcn_rot_err_deg", "Shod calcaneus orientation residual (deg)"),
    ]
    styles = {
        ("F06", "FR3"): ("#1f77b4", "-"),
        ("F06", "Dev3"): ("#1f77b4", "--"),
        ("F11", "FR3"): ("#d62728", "-"),
        ("F11", "Dev3"): ("#d62728", "--"),
    }
    x = np.arange(N_STANCE_POINTS)
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), sharex=True)
    for ax, (st, metric, title) in zip(axes.flat, panels, strict=True):
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        for (subj, shoe), (col, ls) in styles.items():
            curves = [
                np.array([float(r[f"p{k}"]) for k in range(N_STANCE_POINTS)])
                for r in diag_rows
                if r["subject"] == subj
                and r["split"] == split
                and r["side"] == side
                and int(r["threshold_n"]) == int(thr)
                and r["stage"] == st
                and r["metric"] == metric
                and r["shoe"] == shoe
            ]
            if curves:
                ax.plot(x, np.mean(curves, axis=0), color=col, ls=ls, lw=1.9, label=f"{subj} {shoe}")
        ax.axvline(50.0, color="#999", lw=0.6, ls=":", alpha=0.6)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Stance (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False, fontsize=10)
    fig.suptitle(
        f"v44.2A Solver Diagnostics by Stance Phase — {split} | {side} leg | {thr} N",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _build_summary_json(
    summary_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    clip_metas: list[dict[str, Any]],
    *,
    splits: tuple[str, ...],
    thresholds: tuple[int, ...],
) -> dict[str, Any]:
    """Assemble concise machine-readable findings, Codex parity check, and stage-drop attribution."""
    idx = {
        (r["entity"], r["metric_kind"], r["split"], r["side"], int(r["threshold_n"]), r["stage"], r["signal"], r["mode"]): r
        for r in summary_rows
    }

    def _val(ent, mk, sp, sd, thr, st, sig, mode, field):
        r = idx.get((ent, mk, sp, sd, int(thr), st, sig, mode))
        if r is None or not r["available"]:
            return None
        return round(float(r[field]), 4)

    codex_parity: dict[str, Any] = {}
    if "held-out" in splits and 100 in thresholds:
        for st, ref in CODEX_REFERENCE_HELD_OUT_RIGHT_100N.items():
            got = {
                "F06_td": _val("F06", "Delta", "held-out", "right", 100, st, "ankle_coord_deg", "absolute", "td"),
                "F11_td": _val("F11", "Delta", "held-out", "right", 100, st, "ankle_coord_deg", "absolute", "td"),
                "F06_p50": _val("F06", "Delta", "held-out", "right", 100, st, "ankle_coord_deg", "absolute", "p50"),
                "F11_p50": _val("F11", "Delta", "held-out", "right", 100, st, "ankle_coord_deg", "absolute", "p50"),
                "D_p50": _val("F11_minus_F06", "D", "held-out", "right", 100, st, "ankle_coord_deg", "absolute", "p50"),
                "F11_excursion_p50": _val("F11", "Delta", "held-out", "right", 100, st, "ankle_coord_deg", "excursion", "p50"),
            }
            diffs = {
                k: (round(got[k] - ref[k], 4) if got[k] is not None else None) for k in ref
            }
            codex_parity[st] = {"got": got, "codex_ref": ref, "diff": diffs}

    stage_tables: dict[str, Any] = {}
    for sp in splits:
        for sd in SIDES:
            for thr in thresholds:
                cell_key = f"{sp}_{sd}_{thr}N"
                cell: dict[str, Any] = {}
                r_chk = idx.get(("F11_minus_F06", "D", sp, sd, int(thr), "calibrated_v42", "ankle_coord_deg", "absolute"))
                cell["available_for_D"] = bool(r_chk["available"]) if r_chk else False
                cell["unavailable_reason"] = r_chk["unavailable_reason"] if r_chk and not r_chk["available"] else ""
                for mode in MODES:
                    tbl = {}
                    for st in STAGES:
                        st_entry = {}
                        for sig in SIGNALS:
                            if st == "v3d_export" and sig not in ("ankle_angle_deg", "ankle_coord_deg"):
                                continue
                            st_entry[sig] = {
                                "F06_td": _val("F06", "Delta", sp, sd, thr, st, sig, mode, "td"),
                                "F11_td": _val("F11", "Delta", sp, sd, thr, st, sig, mode, "td"),
                                "D_td": _val("F11_minus_F06", "D", sp, sd, thr, st, sig, mode, "td"),
                                "F06_p50": _val("F06", "Delta", sp, sd, thr, st, sig, mode, "p50"),
                                "F11_p50": _val("F11", "Delta", sp, sd, thr, st, sig, mode, "p50"),
                                "D_p50": _val("F11_minus_F06", "D", sp, sd, thr, st, sig, mode, "p50"),
                            }
                        tbl[st] = st_entry
                    cell[mode] = tbl
                stage_tables[cell_key] = cell

    # Compute stage-to-stage D_p50 step changes for held-out right 100 N (primary attribution).
    attribution: dict[str, Any] = {}
    if "held-out" in splits and 100 in thresholds:
        for sig in ("ankle_coord_deg", "ankle_angle_deg", "shank_pitch_deg", "calcaneus_pitch_deg", "outsole_pitch_deg"):
            for mode in MODES:
                seq = []
                for st in STAGES:
                    v = _val("F11_minus_F06", "D", "held-out", "right", 100, st, sig, mode, "p50")
                    if v is not None:
                        seq.append((st, v))
                steps = []
                for (s0, v0), (s1, v1) in zip(seq, seq[1:], strict=False):
                    steps.append({"from": s0, "to": s1, "d_before": v0, "d_after": v1, "change": round(v1 - v0, 4)})
                attribution[f"{sig}__{mode}"] = steps

    # Solver hotspot summary (mean retry rate and subtalar limit rate during stance).
    solver_hotspots: dict[str, Any] = {}
    for subj in DEFAULT_SUBJECTS:
        for sp in splits:
            for shoe in ("FR3", "Dev3"):
                sub = [
                    r for r in diag_rows
                    if r["subject"] == subj and r["split"] == sp and r["shoe"] == shoe
                    and r["side"] == "right" and int(r["threshold_n"]) == int(thresholds[0])
                ]
                if not sub:
                    continue
                by_key = collections.defaultdict(list)
                for r in sub:
                    by_key[(r["stage"], r["metric"])].append(r)
                solver_hotspots[f"{subj}_{sp}_{shoe}_right_{thresholds[0]}N"] = {
                    f"{st}.{m}": {
                        "stance_mean": round(float(np.mean([x["stance_mean"] for x in rs])), 4),
                        "mid_33_67_mean": round(float(np.mean([x["mid_33_67_mean"] for x in rs])), 4),
                        "stance_p95": round(float(np.mean([x["stance_p95"] for x in rs])), 4),
                    }
                    for (st, m), rs in sorted(by_key.items())
                    if m in ("retry_rate", "retry_safe_rate", "nfev", "limit_subtalar_angle", "limit_ankle_angle", "shank_rot_err_deg", "calcn_rot_err_deg")
                }

    return {
        "codex_parity_held_out_right_100N": codex_parity,
        "stage_tables": stage_tables,
        "held_out_right_100N_D_p50_stage_steps": attribution,
        "solver_hotspots": solver_hotspots,
        "clips": clip_metas,
    }


def run_audit(
    *,
    data_root: Path | None = None,
    out_dir: Path = REPO_ROOT / "logs" / "v44.2a-retarget",
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
    workers: int = 4,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Execute the full v44.2A retargeting stage-by-stage audit and write deliverables to ``out_dir``."""
    root = _default_repo_data_root() if data_root is None else Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events, meta, accepted_counts = load_rejection_events(root, subjects, splits, thresholds)

    # Group human clip tasks so each calibrated_v42 clip is traced once across sides and thresholds.
    human_tasks: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    sim_groups: dict[tuple[str, str, str, str, str, str], dict[tuple[str, int], list[tuple[int, int]]]] = (
        collections.defaultdict(dict)
    )
    for key, ev_list in events.items():
        subj, source, split, ckpt, shoe, trial, file_path, side, thr = key
        if source == "human":
            tkey = (subj, split, shoe, trial, file_path)
            if tkey not in human_tasks:
                human_tasks[tkey] = {
                    "subject": subj,
                    "split": split,
                    "shoe": shoe,
                    "trial": trial,
                    "calibrated_npz": file_path,
                    "subject_root": str(root / "data" / "subjects" / subj),
                    "v3d_dir": meta[key]["v3d_dir"],
                    "sample_offset_k": meta[key]["sample_offset_k"],
                    "events_by_side_thr": {},
                }
            human_tasks[tkey]["events_by_side_thr"][(side, int(thr))] = ev_list
        elif source == "sim":
            skey = (subj, split, ckpt, shoe, trial, file_path)
            sim_groups[skey][(side, int(thr))] = ev_list

    task_list = [human_tasks[k] for k in sorted(human_tasks)]
    trial_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    clip_metas: list[dict[str, Any]] = []
    hull_by_subj_shoe: dict[tuple[str, str], np.ndarray] = {}
    scale_by_subj: dict[str, Any] = {}

    n_workers = max(1, min(int(workers), len(task_list))) if task_list else 1
    if n_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_trace_human_clip_worker, task_list))
    else:
        results = [_trace_human_clip_worker(t) for t in task_list]

    for res in results:
        trial_rows.extend(res["trial_rows"])
        diag_rows.extend(res["diag_rows"])
        cm = res["clip_meta"]
        clip_metas.append(cm)
        hull_by_subj_shoe[(cm["subject"], cm["shoe"])] = np.asarray(res["hull_pitches_deg"], dtype=np.float64)
        if res["subject_scale_json"] is not None:
            scale_by_subj[cm["subject"]] = resolve_subject_scale(res["subject_scale_json"])

    # Process Stage 5 (live_contact) from v44.1 replay archives using the same common lab coordinate frame.
    for (subj, split, ckpt, shoe, trial, rollout_file), ev_map in sorted(sim_groups.items()):
        rollout_path = Path(rollout_file)
        if not rollout_path.is_file():
            continue
        scale = scale_by_subj.get(subj)
        if scale is None:
            sc_path = root / "data" / "subjects" / subj / "subject_scale.json"
            scale = resolve_subject_scale(sc_path) if sc_path.is_file() else None
        hull_p = hull_by_subj_shoe.get((subj, shoe), np.zeros(2, dtype=np.float64))
        live_sigs, live_fz = fk_live_rollout_signals(rollout_path, trial, scale, hull_p)
        for (side, thr), ev_list in sorted(ev_map.items()):
            side_i = 0 if side == "right" else 1
            fz = live_fz[:, side_i]
            for sig_name in SIGNALS:
                curves_abs = resample_stance_curves(live_sigs[sig_name][:, side_i], fz, ev_list, thr)
                if len(curves_abs) < MIN_STRIDES_PER_TRIAL:
                    continue
                for mode, curves in (("absolute", curves_abs), ("excursion", to_excursion(curves_abs))):
                    trial_rows.append(
                        _make_trial_row(
                            subject=subj,
                            split=split,
                            trial=trial,
                            shoe=shoe,
                            side=side,
                            threshold_n=int(thr),
                            stage="live_contact",
                            checkpoint=ckpt,
                            signal=sig_name,
                            mode=mode,
                            n_strides=len(curves),
                            curve=np.mean(curves, axis=0),
                        )
                    )

    summary_rows = compute_stage_summaries(
        trial_rows,
        subjects=subjects,
        splits=splits,
        sides=SIDES,
        thresholds=thresholds,
        accepted_counts=accepted_counts,
    )
    summary_json = _build_summary_json(
        summary_rows, diag_rows, clip_metas, splits=splits, thresholds=thresholds
    )

    _write_csv(out_dir / "per_trial_stages.csv", trial_rows)
    _write_csv(out_dir / "stage_summary.csv", summary_rows)
    _write_csv(out_dir / "solver_diagnostics.csv", diag_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")

    generated_plots: list[str] = []
    if make_plots:
        for sp in splits:
            for sd in SIDES:
                for thr in thresholds:
                    for mode in MODES:
                        p = out_dir / f"stage_curves_{mode}_{sp}_{sd}_{thr}N.png"
                        _plot_stage_progression(summary_rows, p, split=sp, side=sd, thr=thr, mode=mode)
                        generated_plots.append(p.name)
                    pw = out_dir / f"stage_waterfall_D_{sp}_{sd}_{thr}N.png"
                    _plot_waterfall_D(summary_rows, pw, split=sp, side=sd, thr=thr)
                    generated_plots.append(pw.name)
                    pt = out_dir / f"per_trial_{sp}_{sd}_{thr}N.png"
                    _plot_per_trial_stages(trial_rows, pt, split=sp, side=sd, thr=thr)
                    generated_plots.append(pt.name)
                    pd = out_dir / f"solver_diagnostics_{sp}_{sd}_{thr}N.png"
                    _plot_solver_diagnostics(diag_rows, pd, split=sp, side=sd, thr=thr)
                    generated_plots.append(pd.name)

    manifest = {
        "audit": "v44.2A_retarget_stage_trace",
        "data_root": str(root),
        "out_dir": str(out_dir.resolve()),
        "subjects": list(subjects),
        "splits": list(splits),
        "sides": list(SIDES),
        "thresholds_n": [int(t) for t in thresholds],
        "stages": list(STAGES),
        "signals": list(SIGNALS),
        "modes": list(MODES),
        "common_coordinate_system": COMMON_COORD_SPEC,
        "read_only_inputs_preserved": True,
        "deliverables": {
            "manifest": "manifest.json",
            "stage_summary": "stage_summary.csv",
            "per_trial_stages": "per_trial_stages.csv",
            "solver_diagnostics": "solver_diagnostics.csv",
            "summary": "summary.json",
            "plots": generated_plots,
        },
        "row_counts": {
            "per_trial_stages": len(trial_rows),
            "stage_summary": len(summary_rows),
            "solver_diagnostics": len(diag_rows),
        },
        "availability": {
            k: {
                "available_for_D": v["available_for_D"],
                "unavailable_reason": v["unavailable_reason"],
            }
            for k, v in summary_json["stage_tables"].items()
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "summary": summary_json}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None, help="Root containing data/subjects and logs/subjects")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logs" / "v44.2a-retarget", help="Output directory")
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS), help="Subjects to audit")
    parser.add_argument("--splits", nargs="+", choices=("held-out", "train"), default=list(DEFAULT_SPLITS))
    parser.add_argument("--thresholds", nargs="+", type=int, default=list(DEFAULT_THRESHOLDS), help="GRF thresholds [N]")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for clip tracing")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG generation")
    args = parser.parse_args(argv)

    result = run_audit(
        data_root=args.data_root,
        out_dir=args.out,
        subjects=tuple(args.subjects),
        splits=tuple(args.splits),
        thresholds=tuple(args.thresholds),
        workers=args.workers,
        make_plots=not args.no_plots,
    )
    print(f"Wrote v44.2A audit deliverables to {args.out}")
    parity = result["summary"].get("codex_parity_held_out_right_100N", {})
    if parity:
        print("Held-out right 100 N Codex parity (native ankle_coord_deg):")
        for st, info in parity.items():
            print(f"  {st:16s}: got D_p50={info['got']['D_p50']} vs ref={info['codex_ref']['D_p50']} (diff={info['diff']['D_p50']})")


if __name__ == "__main__":
    main()

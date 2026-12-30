"""Train or evaluate a multi-shoe (50/50 FR3 + Dev3) passive-MTP policy with the Physical Neural-Sim prior."""

import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
import yaml

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig, run_train
from mjlab.tasks.registry import load_runner_cls
from muscle_supermimic.tasks.tracking.mdp import rewards as mdp_rewards
from muscle_supermimic.tasks.tracking.mdp.motion import motion_files
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import apply_shoe_mount
from muscle_supermimic.tasks.tracking.scripts.evaluate import _apply_subject_scale_env, build, evaluate

ROOT = Path(__file__).resolve().parents[1]
FR3_CALIBRATION = ROOT / "logs/fr3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
DEV3_CALIBRATION = ROOT / "logs/dev3-feetfinder-plantar-pilot/auto-plantar-v2/summary.json"
ORIGINAL = ROOT / (
    "logs/rsl_rl/mshuman700_digital_shoe_tracking/2026-11-30_23-57-06_fr3-both-rebalanced-wide1-muon-10k/params"
)
FR3_TRAIN = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23_fr3_both/calibrated_fixed/FR3/train.txt"
FR3_HELD = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23_fr3_both/calibrated_fixed/FR3/held_out.txt"
DEV3_TRAIN = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23/calibrated/Dev3-train.txt"
DEV3_HELD = ROOT / "data/f01_scaled_impedance/2026-11-25/cal23/calibrated/Dev3/held-out/Dev3_2.npz"
TASK = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP"
TASK_METABOLIC = (
    "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP-Metabolic"
)

# Legacy CLI defaults when --preset is omitted.
LEGACY_REWARD_DEFAULTS: dict[str, float | bool | None] = {
    "metabolic_weight": 3.5,
    "metabolic_scale": 15.0,
    "metabolic_cot": False,
    "muscle_effort_weight": None,
    "qpos_weight": None,
    "qpos_wexp": None,
    "qpos_controlled_only": None,
    "mimic_scale": None,
    "rpos_weight": None,
    "rpos_wexp": None,
    "rpos_calcn_forefoot_offset_m": None,
    "root_pos_weight": None,
    "root_pos_z_weight": None,
    "root_pos_flight_z_weight": None,
    "rquat_weight": None,
    "rquat_wexp": None,
    "rquat_foot_weight": None,
    "foot_ori_weight": 0.0,
    "foot_ori_wexp": 15.0,
    "mtp_weight": 0.0,
    "mtp_wexp": 10.0,
    "grf_weight": None,
    "grf_scale_bw": None,
    "grf_xy_weight": None,
    "speed_weight": None,
    "speed_scale": None,
    "flight_zero": True,
    "flight_scale_bw": 0.04,
    "balance_shoes": False,
    "episode_length_s": None,
    "disable_clip_phase": False,
    "long_clips": False,
    "impedance_metabolic_reg": None,
    "impedance_metabolic_reg_clip": None,
    "impedance_pgd_iters": None,
    "impedance_reg": None,
    "impedance_cocontract_scale": None,
    "impedance_tau_cap_frac": None,
    "impedance_omega_n": None,
    "impedance_zeta": None,
    "impedance_tau_act": None,
    "qpos_tol_deg": 0.0,
    "rpos_tol_cm": 0.0,
    "rquat_tol_deg": 0.0,
    "foot_ori_tol_deg": 0.0,
    "mtp_tol_deg": 0.0,
    "grf_tol_bw": 0.0,
    "grf_xy_tol_bw": 0.0,
    "action_noise": None,
    "action_noise_tau": None,
    "action_noise_min_frac": None,
    "critic_shoe_info": False,
    "recruitment_knee_target": None,
    "recruitment_bi_multiplier": None,
}

# Named training presets (any explicit CLI flag overrides the preset value).
# v30 balances pelvis-height & foot-orientation accuracy against activation/co-contraction:
#   - mimic_root_pos z-stiffness kappa_z = W * w_exp * z_weight / 3:
#       v28: 3.33 m^-2 (18mm stance pelvis sink)
#       v29: 800  m^-2 (fights foam compression -> +23% mean activation, 18.98 W/kg, 338 N Fz RMSE)
#       v30: 150  m^-2 (W=1.5, z_weight=30: 45x stiffer than v28, 5.3x gentler than v29)
#   - mimic_rquat foot orientation stiffness ~ W * w_exp * foot_weight:
#       v28: 10.0 | v29: 187.5 | v30: 39.4 (W=1.5, w_exp=15, foot_weight=1.75)
_BASE_OPENSIM_PRESET: dict[str, float | bool | None] = {
    "metabolic_weight": 3.0,
    "metabolic_scale": 4.5,
    "metabolic_cot": True,
    "muscle_effort_weight": 1.5,
    "qpos_weight": 3.0,
    "qpos_wexp": 5.0,
    "mtp_weight": 1.5,
    "mtp_wexp": 10.0,
    "grf_weight": 2.5,
    "grf_scale_bw": 0.3,
    "grf_xy_weight": 2.0,
    "speed_weight": 2.0,
    "speed_scale": 0.2,
    "flight_zero": True,
    "flight_scale_bw": 0.04,
    "balance_shoes": True,
}
TRAINING_PRESETS: dict[str, dict[str, float | bool | None]] = {
    "v28": {
        **_BASE_OPENSIM_PRESET,
        "root_pos_weight": 1.0,
        "root_pos_z_weight": 1.0,
        "rquat_weight": 1.0,
        "rquat_wexp": 10.0,
        "rquat_foot_weight": 1.0,
    },
    "v29": {
        **_BASE_OPENSIM_PRESET,
        "root_pos_weight": 2.0,
        "root_pos_z_weight": 120.0,
        "rquat_weight": 2.5,
        "rquat_wexp": 25.0,
        "rquat_foot_weight": 3.0,
    },
    "v30": {
        **_BASE_OPENSIM_PRESET,
        "root_pos_weight": 1.5,
        "root_pos_z_weight": 30.0,
        "rquat_weight": 1.5,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 1.75,
    },
    # v32 combines long steady-state clips (40s train / 20s eval, 12s episodes, phase masked),
    # v30 reward balance, and physiological impedance control (Umberger metabolic QP weighting,
    # 16 FISTA iters, unstiffened tau_cap_frac=0.12, zeta=0.9, 20ms smoothing, stiffness nullspace).
    "v32": {
        **_BASE_OPENSIM_PRESET,
        "root_pos_weight": 1.5,
        "root_pos_z_weight": 30.0,
        "rquat_weight": 1.5,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 1.75,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_pgd_iters": 16,
        "impedance_reg": 5e-3,
        "impedance_cocontract_scale": 0.15,
        "impedance_tau_cap_frac": 0.12,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
    # v33 fixes v32's co-contraction floor (cocontract_scale=0.0), hip-vs-distal kp0 imbalance
    # (omega_n=10.0, tau_cap_frac=0.25), and small-muscle under-penalization
    # (reg=0.01, metabolic_reg_clip=(0.5, 2.5)) on long steady-state clips with v33 shoes.
    "v33": {
        **_BASE_OPENSIM_PRESET,
        "root_pos_weight": 1.5,
        "root_pos_z_weight": 30.0,
        "rquat_weight": 1.5,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 1.75,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_metabolic_reg_clip": (0.5, 2.5),
        "impedance_pgd_iters": 16,
        "impedance_reg": 0.01,
        "impedance_cocontract_scale": 0.0,
        "impedance_tau_cap_frac": 0.25,
        "impedance_omega_n": 10.0,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
    # v34 restores true foot-strike pitch & ankle tracking (eliminating the +23° heel-strike artifact)
    # on top of v33: controlled-only mimic_qpos (w_exp=10), rigid calcn forefoot virtual site (+0.18 m)
    # in mimic_rpos, stronger mimic_rquat (w=3.0, foot_weight=6.0), and gentler flight_scale_bw=0.08/0.06.
    "v34": {
        **_BASE_OPENSIM_PRESET,
        "qpos_weight": 3.0,
        "qpos_wexp": 10.0,
        "qpos_controlled_only": True,
        "rpos_weight": 4.0,
        "rpos_wexp": 100.0,
        "rpos_calcn_forefoot_offset_m": 0.18,
        "root_pos_weight": 1.5,
        "root_pos_z_weight": 30.0,
        "rquat_weight": 3.0,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 6.0,
        "flight_scale_bw": 0.08,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_metabolic_reg_clip": (0.5, 2.5),
        "impedance_pgd_iters": 16,
        "impedance_reg": 0.01,
        "impedance_cocontract_scale": 0.0,
        "impedance_tau_cap_frac": 0.25,
        "impedance_omega_n": 10.0,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
    # v35 uses v34's foot-pitch/controlled-qpos rewards and impedance controller with v35 canonical
    # shoes (equalized outsole rubber shear G_rub=365 kPa -> bsf ~1.0/0.807, k_shoe=0.0, slf=0.10,
    # coronal roll leveling), leaving mounted bristle_shear_fraction and k_shoe untouched.
    "v35": {
        **_BASE_OPENSIM_PRESET,
        "qpos_weight": 3.0,
        "qpos_wexp": 10.0,
        "qpos_controlled_only": True,
        "rpos_weight": 4.0,
        "rpos_wexp": 100.0,
        "rpos_calcn_forefoot_offset_m": 0.18,
        "root_pos_weight": 1.5,
        "root_pos_z_weight": 30.0,
        "rquat_weight": 3.0,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 6.0,
        "flight_scale_bw": 0.08,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_metabolic_reg_clip": (0.5, 2.5),
        "impedance_pgd_iters": 16,
        "impedance_reg": 0.01,
        "impedance_cocontract_scale": 0.0,
        "impedance_tau_cap_frac": 0.25,
        "impedance_omega_n": 10.0,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
    # v38 fixes flight/touchdown pelvis sag and fake heel-strike over-dorsiflexion on top of v35:
    # flight-only vertical root boost (flight_z_weight=180 while mid-stance stays z_weight=30),
    # undiluted world-frame foot orientation reward (mimic_foot_ori w=2.0, w_exp=15.0),
    # balanced rquat_foot_weight=4.0, and gentler metabolic/effort regularization (2.2 / 1.0).
    "v38": {
        **_BASE_OPENSIM_PRESET,
        "metabolic_weight": 2.2,
        "muscle_effort_weight": 1.0,
        "qpos_weight": 3.0,
        "qpos_wexp": 10.0,
        "qpos_controlled_only": True,
        "rpos_weight": 4.0,
        "rpos_wexp": 100.0,
        "rpos_calcn_forefoot_offset_m": 0.18,
        "root_pos_weight": 2.0,
        "root_pos_z_weight": 30.0,
        "root_pos_flight_z_weight": 180.0,
        "rquat_weight": 3.0,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 4.0,
        "foot_ori_weight": 2.0,
        "foot_ori_wexp": 15.0,
        "flight_scale_bw": 0.08,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_metabolic_reg_clip": (0.5, 2.5),
        "impedance_pgd_iters": 16,
        "impedance_reg": 0.01,
        "impedance_cocontract_scale": 0.0,
        "impedance_tau_cap_frac": 0.25,
        "impedance_omega_n": 10.0,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
    # v39 keeps exact v38 reward weights to cleanly isolate the C3 physiological joint/tendon/controller
    # physics fixes (damping, armature, piri F_max, mj_vmax=10*l_opt, compliant-aligned ImpedanceMuscleMapper,
    # gasmed/addmag/recfem/Ps_* overrides, and exact Rajagopal _fp_curve / physiological TorchMetabolicCost).
    "v39": {
        **_BASE_OPENSIM_PRESET,
        "metabolic_weight": 2.2,
        "muscle_effort_weight": 1.0,
        "qpos_weight": 3.0,
        "qpos_wexp": 10.0,
        "qpos_controlled_only": True,
        "rpos_weight": 4.0,
        "rpos_wexp": 100.0,
        "rpos_calcn_forefoot_offset_m": 0.18,
        "root_pos_weight": 2.0,
        "root_pos_z_weight": 30.0,
        "root_pos_flight_z_weight": 180.0,
        "rquat_weight": 3.0,
        "rquat_wexp": 15.0,
        "rquat_foot_weight": 4.0,
        "foot_ori_weight": 2.0,
        "foot_ori_wexp": 15.0,
        "flight_scale_bw": 0.08,
        "long_clips": True,
        "disable_clip_phase": True,
        "episode_length_s": 12.0,
        "impedance_metabolic_reg": True,
        "impedance_metabolic_reg_clip": (0.5, 2.5),
        "impedance_pgd_iters": 16,
        "impedance_reg": 0.01,
        "impedance_cocontract_scale": 0.0,
        "impedance_tau_cap_frac": 0.25,
        "impedance_omega_n": 10.0,
        "impedance_zeta": 0.9,
        "impedance_tau_act": 0.02,
    },
}
# v43_corridor keeps the baseline critic (critic_shoe_info=False), opens C^1 tracking corridors on joints,
# sites, foot orientation, passive MTP, and stance GRFs (keeping speed, root pos, and flight_zero tight),
# and adds temporally correlated (OU) shoe-balanced stratified exploration in impedance space.
TRAINING_PRESETS["v43_corridor"] = {
    **TRAINING_PRESETS["v39"],
    "qpos_tol_deg": 4.0,
    "rpos_tol_cm": 2.0,
    "rquat_tol_deg": 5.0,
    "foot_ori_tol_deg": 5.0,
    "mtp_tol_deg": 6.0,
    "grf_tol_bw": 0.18,
    "grf_xy_tol_bw": 0.08,
    "action_noise": 0.15,
    "action_noise_tau": 0.15,
    "action_noise_min_frac": 0.2,
    "critic_shoe_info": False,
}


RESUME_OVERRIDABLE_FIELDS: tuple[str, ...] = (
    "impedance_metabolic_reg",
    "impedance_metabolic_reg_clip",
    "impedance_pgd_iters",
    "impedance_reg",
    "impedance_cocontract_scale",
    "impedance_tau_cap_frac",
    "impedance_omega_n",
    "impedance_zeta",
    "impedance_tau_act",
    "recruitment_knee_target",
    "recruitment_bi_multiplier",
    "critic_shoe_info",
    "action_noise",
    "action_noise_tau",
    "action_noise_min_frac",
    "wm_batch",
    "pi_batch",
)


def apply_impedance_args(agent_cfg, args: argparse.Namespace) -> None:
    """Apply explicit/preset physiological impedance overrides onto ``SuperMimicRunnerCfg``."""
    specs = (
        ("impedance_metabolic_reg", bool),
        ("impedance_metabolic_reg_clip", lambda v: (float(v[0]), float(v[1]))),
        ("impedance_pgd_iters", int),
        ("impedance_reg", float),
        ("impedance_cocontract_scale", float),
        ("impedance_tau_cap_frac", float),
        ("impedance_omega_n", float),
        ("impedance_zeta", float),
        ("impedance_tau_act", float),
        ("recruitment_knee_target", float),
        ("recruitment_bi_multiplier", float),
    )
    for name, caster in specs:
        val = getattr(args, name, None)
        if val is not None:
            setattr(agent_cfg, name, caster(val))


def collect_resume_overrides(args: argparse.Namespace, agent_cfg) -> dict[str, object]:
    """Collect explicit CLI overrides to preserve across ``runner.load()`` during training resume."""
    explicit = getattr(args, "_explicit_cli_keys", frozenset())
    overrides: dict[str, object] = {}
    for key in RESUME_OVERRIDABLE_FIELDS:
        if key in explicit and getattr(args, key, None) is not None and hasattr(agent_cfg, key):
            overrides[key] = getattr(agent_cfg, key)
    return overrides


def apply_resume_args(agent_cfg, args: argparse.Namespace) -> dict[str, object]:
    """Apply seed, Stage-2 resume controls, and explicit post-load overrides onto ``SuperMimicRunnerCfg``."""
    seed = getattr(args, "seed", None)
    if seed is not None:
        agent_cfg.seed = int(seed)
    agent_cfg.resume_wm_warmup_iters = int(getattr(args, "resume_wm_warmup_iters", 0))
    pi_lr_mult = getattr(args, "resume_pi_lr_mult", None)
    agent_cfg.resume_pi_lr_mult = None if pi_lr_mult is None else float(pi_lr_mult)
    agent_cfg.resume_reset_pi_opt = bool(getattr(args, "resume_reset_pi_opt", False))
    agent_cfg.resume_overrides = collect_resume_overrides(args, agent_cfg) if agent_cfg.resume else {}
    return agent_cfg.resume_overrides


def combined_mount(fr3_cal: dict, dev3_cal: dict) -> dict:
    return {
        "shoes": [
            {**fr3_cal["shoe_mount"], "name": "FR3", "clip_pattern": "/fr3"},
            {**dev3_cal["shoe_mount"], "name": "Dev3", "clip_pattern": "/dev3"},
        ],
    }


def swapped_mount(fr3_cal: dict, dev3_cal: dict) -> dict:
    """Counterfactual 2x2 shoe mount: FR3 clips run on Dev3 shoe, Dev3 clips run on FR3 shoe."""
    return {
        "shoes": [
            {**dev3_cal["shoe_mount"], "name": "Dev3", "clip_pattern": "/fr3"},
            {**fr3_cal["shoe_mount"], "name": "FR3", "clip_pattern": "/dev3"},
        ],
    }


def swap_z_shift_deltas(fr3_cal: dict, dev3_cal: dict) -> dict[str, float]:
    """Return calibrated vertical datum deltas (target_z_shift - source_z_shift) for swapped clips."""
    fr3_z = float(fr3_cal.get("motion_root_z_shift_m", 0.0))
    dev3_z = float(dev3_cal.get("motion_root_z_shift_m", 0.0))
    return {
        "fr3_z_shift_m": fr3_z,
        "dev3_z_shift_m": dev3_z,
        "fr3_to_dev3_z_shift_m": dev3_z - fr3_z,
        "dev3_to_fr3_z_shift_m": fr3_z - dev3_z,
    }


def _clip_shoe_key(path: Path) -> str:
    norm = str(path).replace("\\", "/").lower()
    if "/dev3/" in norm or norm.endswith("/dev3") or "dev3" in path.stem.lower():
        return "dev3"
    if "/fr3/" in norm or norm.endswith("/fr3") or "fr3" in path.stem.lower():
        return "fr3"
    raise ValueError(f"Cannot infer source shoe (FR3/Dev3) for clip: {path}")


def _relative_clip_subpath(path: Path, common_root: Path) -> Path:
    rel = path.relative_to(common_root)
    if rel.parts and rel.parts[0].lower() in ("fr3", "dev3"):
        return rel
    # Preserve a top-level shoe folder so clip_pattern (/fr3, /dev3) and clip names stay invariant.
    for i, part in enumerate(path.parts):
        if part.lower() in ("fr3", "dev3"):
            return Path(*path.parts[i:])
    shoe_dir = "Dev3" if _clip_shoe_key(path) == "dev3" else "FR3"
    return Path(shoe_dir) / rel


def prepare_swapped_clips(
    clip_list: Path | list[Path],
    out_dir: Path,
    fr3_cal: dict,
    dev3_cal: dict,
) -> tuple[Path, dict[str, float]]:
    """Create datum-adjusted copies of clips for ``eval_swap`` without mutating originals.

    Adjusts each swapped clip's reference ``root_pos[:, 2]`` (or ``qpos[:, 2]``) by
    ``target_z_shift - source_z_shift`` so swapped clips match the target shoe's calibrated
    floor datum rather than inheriting the source shoe's outsole offset.
    """
    raw_paths = (
        [Path(p).resolve() for p in clip_list]
        if isinstance(clip_list, (list, tuple))
        else [Path(p).resolve() for p in motion_files(str(clip_list))]
    )
    if not raw_paths:
        raise ValueError("prepare_swapped_clips received an empty clip list")

    shifts = swap_z_shift_deltas(fr3_cal, dev3_cal)
    delta_by_shoe = {
        "fr3": shifts["fr3_to_dev3_z_shift_m"],
        "dev3": shifts["dev3_to_fr3_z_shift_m"],
    }
    common_root = Path(os.path.commonpath([str(p.parent) for p in raw_paths]))
    if common_root.name.lower() in ("fr3", "dev3"):
        common_root = common_root.parent

    swap_root = out_dir / "swapped_clips"
    swapped_paths: list[Path] = []
    for src in raw_paths:
        shoe = _clip_shoe_key(src)
        delta_z = delta_by_shoe[shoe]
        rel = _relative_clip_subpath(src, common_root)
        dst = swap_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with np.load(src, allow_pickle=True) as data:
            payload = {k: data[k].copy() for k in data.files}
        if "root_pos" in payload:
            rp = payload["root_pos"].astype(np.float64, copy=True)
            rp[:, 2] += delta_z
            payload["root_pos"] = rp.astype(payload["root_pos"].dtype)
        elif "qpos" in payload:
            qp = payload["qpos"].astype(np.float64, copy=True)
            qp[:, 2] += delta_z
            payload["qpos"] = qp.astype(payload["qpos"].dtype)
        if "canonical_root_z_shift_m" in payload:
            prev = float(payload["canonical_root_z_shift_m"])
            payload["canonical_root_z_shift_m"] = np.asarray(prev + delta_z, dtype=np.float32)
        payload["swap_root_z_delta_m"] = np.asarray(float(delta_z), dtype=np.float32)
        np.savez_compressed(dst, **payload)
        swapped_paths.append(dst.resolve())

    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / "swapped-clips.txt"
    list_path.write_text("\n".join(str(p) for p in swapped_paths) + "\n", encoding="utf-8")
    return list_path, shifts


def write_all_clips_list(train_list: Path, held_list: Path, out: Path) -> Path:
    """Combine train and held-out clip lists (deduplicated, preserving order) into ``out/all-clips.txt``."""
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    clips: list[str] = []
    for src in (train_list, held_list):
        if not src.is_file():
            continue
        for p in motion_files(str(src)):
            resolved = str(Path(p).resolve())
            if resolved not in seen:
                seen.add(resolved)
                clips.append(resolved)
    all_list = out / "all-clips.txt"
    all_list.write_text("\n".join(clips) + "\n", encoding="utf-8")
    return all_list


def select_last_k_checkpoints(ckpt_or_dir: Path, k: int) -> list[Path]:
    """Return the last ``k`` ``model_*.pt`` checkpoints (ordered by iteration) up to ``ckpt_or_dir``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    target = ckpt_or_dir.resolve()
    run_dir = target if target.is_dir() else target.parent

    def _iter_num(p: Path) -> int:
        m = re.search(r"model_(\d+)\.pt$", p.name)
        return int(m.group(1)) if m else -1

    all_ckpts = sorted((p for p in run_dir.glob("model_*.pt") if _iter_num(p) >= 0), key=_iter_num)
    if not all_ckpts:
        return [target] if target.is_file() else []
    if target.is_file():
        max_it = _iter_num(target)
        if max_it >= 0:
            all_ckpts = [p for p in all_ckpts if _iter_num(p) <= max_it]
        if target not in all_ckpts:
            all_ckpts.append(target)
    return all_ckpts[-k:]


def write_motion_lists(out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    train_list = out / "multi-train.txt"
    held_list = out / "multi-held-out.txt"
    train_clips = motion_files(str(FR3_TRAIN)) + motion_files(str(DEV3_TRAIN))
    held_clips = motion_files(str(FR3_HELD)) + [str(DEV3_HELD.resolve())]
    train_list.write_text("\n".join(str(Path(p).resolve()) for p in train_clips) + "\n", encoding="utf-8")
    held_list.write_text("\n".join(str(Path(p).resolve()) for p in held_clips) + "\n", encoding="utf-8")
    return train_list, held_list


def resolve_subject_paths(
    subject_dir: Path,
    *,
    long_clips: bool = False,
    cal_tag: str | None = None,
    fr3_calibration: Path | None = None,
    dev3_calibration: Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Resolve ``(train_list, held_list, fr3_cal_path, dev3_cal_path)`` for short, long, or tagged calibration modes."""
    sdir = subject_dir.resolve()
    if cal_tag:
        train_list = sdir / f"multi-train-{cal_tag}.txt"
        held_list = sdir / f"multi-held-out-{cal_tag}.txt"
    else:
        train_list = sdir / ("multi-train-long.txt" if long_clips else "multi-train.txt")
        held_list = sdir / ("multi-held-out-long.txt" if long_clips else "multi-held-out.txt")

    def _pick_cal(explicit: Path | None, shoe: str, fallback: Path) -> Path:
        if explicit is not None:
            return explicit
        if cal_tag:
            candidates = [
                sdir / f"shoe_calibrations_{cal_tag}" / f"{shoe}_summary.json",
                sdir / "shoe_calibrations_long" / f"{shoe}_summary.json",
                sdir / "shoe_calibrations" / f"{shoe}_summary.json",
            ]
        elif long_clips:
            candidates = [
                sdir / "shoe_calibrations_long" / f"{shoe}_summary.json",
                sdir / "shoe_calibrations" / f"{shoe}_long_summary.json",
                sdir / "shoe_calibrations" / f"{shoe}_summary.json",
            ]
        else:
            candidates = [sdir / "shoe_calibrations" / f"{shoe}_summary.json"]
        for cand in candidates:
            if cand.is_file():
                return cand
        return fallback

    return (
        train_list,
        held_list,
        _pick_cal(fr3_calibration, "FR3", FR3_CALIBRATION),
        _pick_cal(dev3_calibration, "Dev3", DEV3_CALIBRATION),
    )


def _infer_long_clips_from_motion_file(motion_file: Path | None) -> bool:
    if motion_file is None:
        return False
    norm = str(motion_file).replace("\\", "/").lower()
    return "calibrated_long" in norm or "-long." in norm or "_long." in norm


def _read_env_yaml_include_phase(env_yaml: Path) -> bool:
    if not env_yaml.is_file():
        return True
    saved = yaml.load(env_yaml.read_text(encoding="utf-8"), Loader=yaml.BaseLoader) or {}
    saved_motion = (saved.get("commands") or {}).get("motion") or {}
    if "include_phase" in saved_motion:
        return bool(yaml.safe_load(saved_motion["include_phase"]))
    return True


def balance_shoe_clips(train_list: Path, out: Path) -> Path:
    """Select a 1:1 shoe-balanced, trial- and time-window-matched clip list into ``out/multi-train-balanced.txt``."""
    clips = [Path(p) for p in motion_files(str(train_list))]
    by_shoe_trial: dict[tuple[str, str], list[Path]] = {}
    for p in clips:
        norm = str(p).replace("\\", "/").lower()
        shoe = "dev3" if "/dev3/" in norm else "fr3"
        m = re.search(r"(?:fr3|dev3)_(\d+)", p.stem, re.IGNORECASE) or re.search(r"_(\d+)$", p.stem)
        trial = m.group(1) if m else "0"
        by_shoe_trial.setdefault((shoe, trial), []).append(p)

    fr3_trials = {t for s, t in by_shoe_trial if s == "fr3"}
    dev3_trials = {t for s, t in by_shoe_trial if s == "dev3"}
    shared_trials = sorted(fr3_trials & dev3_trials)

    def _pick_matched(fr_list: list[Path], dv_list: list[Path]) -> tuple[list[Path], list[Path]]:
        k = min(len(fr_list), len(dv_list))
        fr_by_tag = {p.parent.name: p for p in fr_list}
        dv_by_tag = {p.parent.name: p for p in dv_list}
        common_tags = sorted(set(fr_by_tag) & set(dv_by_tag))
        if len(common_tags) >= k:
            chosen = common_tags[:k]
            return [fr_by_tag[t] for t in chosen], [dv_by_tag[t] for t in chosen]
        idx_f = np.linspace(0, len(fr_list) - 1, k, dtype=int)
        idx_d = np.linspace(0, len(dv_list) - 1, k, dtype=int)
        return [fr_list[i] for i in idx_f], [dv_list[i] for i in idx_d]

    selected: list[Path] = []
    if shared_trials:
        for t in shared_trials:
            fs, ds = _pick_matched(sorted(by_shoe_trial[("fr3", t)]), sorted(by_shoe_trial[("dev3", t)]))
            selected.extend(fs)
            selected.extend(ds)
    else:
        fr_all = sorted(p for (s, _), ps in by_shoe_trial.items() if s == "fr3" for p in ps)
        dv_all = sorted(p for (s, _), ps in by_shoe_trial.items() if s == "dev3" for p in ps)
        fs, ds = _pick_matched(fr_all, dv_all)
        selected.extend(fs)
        selected.extend(ds)

    out.mkdir(parents=True, exist_ok=True)
    bal_list = out / "multi-train-balanced.txt"
    bal_list.write_text("\n".join(str(p.resolve()) for p in selected) + "\n", encoding="utf-8")
    n_fr = sum(1 for p in selected if "/fr3/" in str(p).replace("\\", "/").lower())
    n_dv = len(selected) - n_fr
    print(f"[Balance] {len(clips)} -> {len(selected)} clips (FR3={n_fr}, Dev3={n_dv}, shared_trials={shared_trials})", flush=True)
    return bal_list


def evaluate_checkpoint(
    out: Path,
    checkpoint: Path,
    mount: dict,
    subject_scale: dict,
    clip_list: Path,
    *,
    extra_meta: dict | None = None,
    disable_clip_phase: bool = False,
    recruitment_knee_target: float | None = None,
    recruitment_bi_multiplier: float | None = None,
    fixed: bool = False,
    disable_compile: bool = False,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    env_yaml = checkpoint.resolve().parent / "params" / "env.yaml"
    env, runner = build(TASK, str(clip_list), "cuda:0", shoe_mount=mount, subject_scale=subject_scale,
                        env_yaml=env_yaml, disable_compile=disable_compile)
    include_phase = False if disable_clip_phase else _read_env_yaml_include_phase(env_yaml)
    if hasattr(runner.cmd.heads, "include_phase"):
        runner.cmd.heads.include_phase = include_phase
    runner.load(str(checkpoint), load_cfg={"actor": True})
    rec_info = None
    if recruitment_knee_target is not None or recruitment_bi_multiplier is not None:
        rec_info = runner.apply_recruitment_overrides(
            knee_target=recruitment_knee_target,
            bi_multiplier=recruitment_bi_multiplier,
        )
        print(
            f"[Recruitment] override applied: knee_target={rec_info['recruitment_knee_target']:.4f} "
            f"({rec_info['knee_mask_count']} muscles: {rec_info['knee_muscles']}), "
            f"bi_multiplier={rec_info['recruitment_bi_multiplier']:.4f} "
            f"({rec_info['bi_mask_count']} muscles: {rec_info['bi_muscles']})",
            flush=True,
        )
    elif runner.impedance is not None:
        imp = runner.impedance
        rec_info = {
            "recruitment_knee_target": imp.recruitment_knee_target,
            "recruitment_bi_multiplier": imp.recruitment_bi_multiplier,
            "knee_mask_count": int(imp.knee_mask.sum().item()),
            "bi_mask_count": int(imp.bi_mask.sum().item()),
            "knee_muscles": list(imp.knee_muscle_names),
            "bi_muscles": list(imp.bi_muscle_names),
        }
    record = out / "holdout-rollout.npz"
    if runner.cfg.human_mode != "off" and (recruitment_knee_target is not None or recruitment_bi_multiplier is not None):
        raise ValueError("A 2b checkpoint owns its recruitment preferences")
    if fixed and runner.cfg.human_mode != "off":
        raise ValueError("C-fixed requires an unconditioned A checkpoint")
    summary = evaluate(env, runner, record=str(record), record_energy_features=fixed)
    by_shoe = {"FR3": [], "Dev3": []}
    for name, vals in summary.get("per_clip_err", {}).items():
        key = "Dev3" if "dev3" in name.lower() else "FR3"
        by_shoe[key].append((name, vals))
    shoe_summary = {}
    for shoe, items in by_shoe.items():
        if items:
            shoe_summary[shoe] = {
                "clips": [n for n, _ in items],
                "mean_fz_rmse_n": float(np.mean([v["fz_rmse_n"] for _, v in items if "fz_rmse_n" in v])),
                "mean_mpjpe_mm": float(np.mean([v["mpjpe_mm"] for _, v in items if "mpjpe_mm" in v])),
                "mean_return": float(np.mean([summary["per_clip"][n] for n, _ in items])),
            }
    report = {"checkpoint": str(checkpoint.resolve()), "evaluation": summary, "by_shoe": shoe_summary}
    if rec_info is not None:
        report["recruitment"] = rec_info
    if extra_meta:
        report.update(extra_meta)
    (out / "holdout-metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(shoe_summary, indent=2), flush=True)
    env.close()
    return report


def _fixed_readout(args, checkpoint, subject_dir, scale):
    """Fit or score a readout without changing the frozen rollout or its raw report."""
    from analyze_metabolics import analyze_rollout
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale
    from muscle_supermimic.rl.supermimic.human import EnergyResidual, pair_errors, read_pre
    from muscle_supermimic.rl.supermimic.runner import sha256_file

    path = args.out / "holdout-rollout.npz"
    report = analyze_rollout(path, subject_scale=SubjectScale.from_dict(scale), out_dir=args.out / "metabolics")
    if not report["human_power"]["complete"]:
        raise ValueError("C-fixed requires complete strides from every clip")
    subject = subject_dir.name
    actor_hash = sha256_file(checkpoint)
    with np.load(path) as archive:
        data = archive["human_energy"]
        names = archive["names"].tolist()
    samples = []
    raw = []
    dev = []
    for i, name in enumerate(names):
        entry = report["per_clip"][name]
        start, end = entry["umberger2010_uchida2016"]["window_frames"]
        samples.append(torch.as_tensor(data[start:end, i, 2:], device="cuda"))
        raw.append(entry["human_power_w_kg"]["S"])
        dev.append(entry["shoe"] == "Dev3")
    x = torch.cat(samples)
    lengths = [len(row) for row in samples]
    baseline = x.new_tensor(raw)
    mask = torch.tensor(dev, device=x.device)
    code = x.new_zeros(4)
    torch.manual_seed(args.seed if args.seed is not None else 42)
    head = EnergyResidual().to(x.device)

    def predict():
        residual = head(x, code)
        corrected = baseline + torch.stack([part.mean() for part in residual.split(lengths)])
        return torch.stack((corrected[mask].mean(), corrected[~mask].mean())), residual

    if args.fit_fixed_head:
        target = x.new_tensor(read_pre(subject_dir / "experimental_metabolics.json", subject))
        opt = torch.optim.Adam(head.parameters(), lr=0.001)
        for _ in range(1000):
            pair, residual = predict()
            if not bool(torch.isfinite(pair).all() & (pair > 0).all()):
                raise ValueError("Invalid fixed-head estimate")
            loss = sum(pair_errors(pair, target, (pair > 0).all())) + 0.001 * residual.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        torch.save({"actor_hash": actor_hash, "subject": subject, "head": head.state_dict()}, args.out / "fixed-head.pt")
    else:
        saved = torch.load(args.fixed_head_checkpoint, weights_only=True, map_location=x.device)
        if saved["actor_hash"] != actor_hash or saved["subject"] != subject:
            raise ValueError("Readout does not match actor and subject")
        head.load_state_dict(saved["head"])
    with torch.no_grad():
        pair, _ = predict()
        d, f = pair.tolist()
        if not np.isfinite([d, f]).all() or min(d, f) <= 0:
            raise ValueError("Invalid fixed-head score")
    result = {"subject": subject, "actor_hash": actor_hash, "split": "train" if args.fit_fixed_head else "held-out",
              "S": report["human_power"]["S"], "C_S": {"Dev3": d, "FR3": f, "delta_pct": 100 * (d - f) / f}}
    (args.out / "fixed-score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def evaluate_checkpoints_multi(
    out: Path,
    checkpoints: list[Path],
    mount: dict,
    subject_scale: dict,
    clip_list: Path,
    *,
    extra_meta: dict | None = None,
    disable_clip_phase: bool = False,
    recruitment_knee_target: float | None = None,
    recruitment_bi_multiplier: float | None = None,
    disable_compile: bool = False,
) -> dict:
    """Evaluate multiple checkpoints and average their metabolic reports to reduce checkpoint variance."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from analyze_metabolics import analyze_rollout, average_metabolics_reports
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale

    out.mkdir(parents=True, exist_ok=True)
    scale = SubjectScale.from_dict(subject_scale)
    eval_reports: list[dict] = []
    metab_reports: list[dict] = []
    for ckpt in checkpoints:
        sub_out = out / ckpt.stem
        ev = evaluate_checkpoint(
            sub_out,
            ckpt,
            mount,
            subject_scale,
            clip_list,
            extra_meta=extra_meta,
            disable_clip_phase=disable_clip_phase,
            recruitment_knee_target=recruitment_knee_target,
            recruitment_bi_multiplier=recruitment_bi_multiplier, disable_compile=disable_compile,
        )
        eval_reports.append(ev)
        metab = analyze_rollout(sub_out / "holdout-rollout.npz", subject_scale=scale, out_dir=sub_out / "metabolics")
        metab_reports.append(metab)

    avg_metab = average_metabolics_reports(metab_reports, out_dir=out / "metabolics")
    summary = {
        "checkpoints": [str(c.resolve()) for c in checkpoints],
        "n_checkpoints": len(checkpoints),
        "norm_return_mean": float(np.mean([r["evaluation"]["norm_return"] for r in eval_reports])),
        "mpjpe_mm_mean": float(np.mean([r["evaluation"]["mpjpe_mm"] for r in eval_reports])),
        "fz_rmse_n_mean": float(
            np.mean([r["evaluation"]["fz_rmse_n"] for r in eval_reports if "fz_rmse_n" in r["evaluation"]])
        ),
        "metabolics": {k: v for k, v in avg_metab.items() if k != "per_clip"},
    }
    if eval_reports and "recruitment" in eval_reports[-1]:
        summary["recruitment"] = eval_reports[-1]["recruitment"]
    if extra_meta:
        summary.update(extra_meta)
    (out / "multi-ckpt-metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def stress_test(cfg, out: Path, steps: int):
    torch.manual_seed(cfg.agent.seed)
    cfg.env.seed = cfg.agent.seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg.env, device="cuda:0"))
    runner = load_runner_cls(TASK)(env, asdict(cfg.agent), device="cuda:0")
    runner.init_collection()
    counts = dict.fromkeys(("invalid_transitions", "force_limited_steps", "mtp_stop_steps"), 0)
    for first in range(0, steps, 100):
        stats = {key: [] for key in runner.stats_keys}
        runner.collect(min(100, steps - first), stats)
        for key in counts:
            counts[key] += sum(int(x) for x in stats[key])
        print("Stress test", runner.sim_steps, counts, flush=True)
    runner.collector.push_norms()
    max_touch = float(runner.buffer.data["touch1"].amax())
    assert max_touch <= 16.0 * runner.heads.body_weight_n + 0.1
    assert all(torch.isfinite(x).all() for x in runner.wm.state_dict().values())
    assert runner.wm.inc_norm.count.item() > 0.98 * runner.sim_steps
    loss, _, _ = runner.wm_update()
    assert torch.isfinite(loss)
    report = dict(
        sim_steps=runner.sim_steps, max_touch_n=max_touch, wm_loss=float(loss),
        env_shoe_counts=[int((runner.cmd.env_shoe_id == i).sum()) for i in range(runner.cmd.shoe_contact.num_shoes)],
        **counts,
    )
    (out / "stress-check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=sorted(TRAINING_PRESETS.keys()),
        default=None,
        help="Named reward/training preset (e.g. v39, v43_corridor); explicit CLI flags override preset values",
    )
    parser.add_argument(
        "--subject-dir",
        type=Path,
        default=None,
        help="Ingested subject directory from scripts/ingest_subject.py (uses subject_scale.json + multi-*.txt)",
    )
    parser.add_argument("--fr3-calibration", type=Path, default=None)
    parser.add_argument("--dev3-calibration", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=8000)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--utd", type=float, default=1.0, help="Updates-to-data ratio (higher collects less often)")
    parser.add_argument("--wm-batches", type=int, default=12, help="World-model gradient steps per iteration")
    parser.add_argument("--wm-batch", type=int, default=None, help="World-model minibatch size (default: agent.yaml)")
    parser.add_argument("--pi-batch", type=int, default=None, help="Policy/critic imagination batch size (default: agent.yaml)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--eval-checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="Evaluate multiple checkpoints and average metabolic reports (reduces RL checkpoint variance)",
    )
    parser.add_argument(
        "--eval-last-k",
        type=int,
        default=1,
        help="With --eval-checkpoint (file or run dir), evaluate and average the last K checkpoints (e.g. 3)",
    )
    parser.add_argument("--eval-all", action="store_true", help="Evaluate all subject clips (train + held-out)")
    parser.add_argument("--eval-train", action="store_true", help="Evaluate matched training clips only (strictly separate from held-out)")
    parser.add_argument(
        "--eval-swap",
        action="store_true",
        help="Evaluate 2x2 counterfactual shoe swap with calibrated root_pos.z datum adjustment",
    )
    parser.add_argument("--motion-file", type=Path, default=None, help="Optional explicit clip list for evaluation")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override (default: keep agent.yaml seed)")
    parser.add_argument(
        "--resume-wm-warmup-iters",
        type=int,
        default=0,
        help="Optional Stage-2 world-model-only warmup iterations immediately after resume (0: off)",
    )
    parser.add_argument(
        "--resume-pi-lr-mult",
        type=float,
        default=None,
        help="Optional Stage-2 policy LR multiplier override on resume (default: keep checkpoint schedule)",
    )
    parser.add_argument(
        "--resume-reset-pi-opt",
        action="store_true",
        default=False,
        help="Optional Stage-2 policy optimizer state reset on resume (default: keep checkpoint optimizer state)",
    )
    parser.add_argument("--stress-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--no-material", action="store_true", help="Disable per-shoe 14D material descriptor ablation")
    # Preset-controlled reward/exploration flags default to SUPPRESS so explicit CLI overrides win over --preset.
    sup = argparse.SUPPRESS
    parser.add_argument(
        "--critic-shoe-info",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Condition critic on 80D per-shoe descriptors and tanh(imp_state) (default: disabled / baseline critic)",
    )
    parser.add_argument("--action-noise", type=float, default=sup, help="Override exploration action noise std")
    parser.add_argument(
        "--action-noise-tau",
        type=float,
        default=sup,
        help="Temporal correlation time constant [s] for OU impedance exploration noise (0: white noise)",
    )
    parser.add_argument(
        "--action-noise-min-frac",
        type=float,
        default=sup,
        help="Minimum per-env noise multiplier for shoe-balanced stratified exploration in [0, 1]",
    )
    parser.add_argument("--qpos-tol-deg", type=float, default=sup, help="C^1 deadzone tolerance [deg] on mimic_qpos joints")
    parser.add_argument("--rpos-tol-cm", type=float, default=sup, help="C^1 deadzone tolerance [cm] on mimic_rpos sites")
    parser.add_argument("--rquat-tol-deg", type=float, default=sup, help="C^1 deadzone tolerance [deg] on mimic_rquat")
    parser.add_argument("--foot-ori-tol-deg", type=float, default=sup, help="C^1 deadzone tolerance [deg] on mimic_foot_ori")
    parser.add_argument("--mtp-tol-deg", type=float, default=sup, help="C^1 deadzone tolerance [deg] on mimic_passive_mtp")
    parser.add_argument("--grf-tol-bw", type=float, default=sup, help="C^1 stance deadzone tolerance [BW] on mimic_grf")
    parser.add_argument("--grf-xy-tol-bw", type=float, default=sup, help="C^1 stance deadzone tolerance [BW] on mimic_grf_xy")
    parser.add_argument("--metabolic-weight", type=float, default=sup, help="Metabolic cost reward weight (0 disables)")
    parser.add_argument("--metabolic-scale", type=float, default=sup, help="Metabolic reward exponential scale (W/kg or J/kg/m)")
    parser.add_argument("--metabolic-cot", action=argparse.BooleanOptionalAction, default=sup, help="Minimize gross Cost of Transport (J/kg/m) instead of net power (W/kg)")
    parser.add_argument("--muscle-effort-weight", type=float, default=sup, help="Override muscle_effort reward weight")
    parser.add_argument("--qpos-weight", type=float, default=sup, help="Override mimic_qpos reward weight")
    parser.add_argument("--qpos-wexp", type=float, default=sup, help="Override mimic_qpos exponential scale w_exp")
    parser.add_argument(
        "--qpos-controlled-only",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Restrict mimic_qpos to independent controlled joints (excluding dependent knee/patella and passive MTP)",
    )
    parser.add_argument("--mimic-scale", type=float, default=sup, help="Multiplier on kinematic mimic_* reward weights")
    parser.add_argument("--rpos-weight", type=float, default=sup, help="Override mimic_rpos reward weight")
    parser.add_argument("--rpos-wexp", type=float, default=sup, help="Override mimic_rpos exponential scale w_exp")
    parser.add_argument(
        "--rpos-calcn-forefoot-offset-m",
        type=float,
        default=sup,
        help="Rigid calcn +X virtual forefoot site offset [m] for mimic_rpos foot-pitch tracking (e.g. 0.18)",
    )
    parser.add_argument("--root-pos-weight", type=float, default=sup, help="Override mimic_root_pos reward weight")
    parser.add_argument("--root-pos-z-weight", type=float, default=sup, help="Vertical z_weight multiplier in mimic_root_pos")
    parser.add_argument(
        "--root-pos-flight-z-weight",
        type=float,
        default=sup,
        help="Flight-phase vertical flight_z_weight multiplier in mimic_root_pos (0 disables)",
    )
    parser.add_argument("--rquat-weight", type=float, default=sup, help="Override mimic_rquat reward weight")
    parser.add_argument("--rquat-wexp", type=float, default=sup, help="Override mimic_rquat exponential scale w_exp")
    parser.add_argument("--rquat-foot-weight", type=float, default=sup, help="Foot (calcn) multiplier in mimic_rquat")
    parser.add_argument("--foot-ori-weight", type=float, default=sup, help="Dedicated world-frame calcn orientation reward mimic_foot_ori weight (0 disables)")
    parser.add_argument("--foot-ori-wexp", type=float, default=sup, help="Exponential scale w_exp for mimic_foot_ori")
    parser.add_argument("--mtp-weight", type=float, default=sup, help="Soft passive-MTP tracking reward weight (0 disables)")
    parser.add_argument("--mtp-wexp", type=float, default=sup, help="Soft passive-MTP exponential scale w_exp")
    parser.add_argument("--grf-weight", type=float, default=sup, help="Override mimic_grf reward weight")
    parser.add_argument("--grf-scale-bw", type=float, default=sup, help="Override mimic_grf stance scale_bw")
    parser.add_argument("--grf-xy-weight", type=float, default=sup, help="Override mimic_grf_xy reward weight")
    parser.add_argument("--speed-weight", type=float, default=sup, help="Override mimic_forward_speed reward weight")
    parser.add_argument("--speed-scale", type=float, default=sup, help="Override mimic_forward_speed Cauchy width (m/s)")
    parser.add_argument(
        "--flight-zero",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Penalize mid-swing ground contact against 0 on mimic_grf and mimic_grf_xy (default: enabled)",
    )
    parser.add_argument(
        "--flight-scale-bw",
        type=float,
        default=sup,
        help="Sharp BW scale for mid-swing flight_zero penalty on mimic_grf (0 uses stance scale_bw; default: 0.04)",
    )
    parser.add_argument(
        "--balance-shoes",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Train on a 1:1 shoe-balanced, trial-matched subset of clips (written to <out>/multi-train-balanced.txt)",
    )
    parser.add_argument(
        "--episode-length-s",
        type=float,
        default=sup,
        help="Override training episode length [s] (default: keep env.yaml 300.0; e.g. 12.0 for long clips)",
    )
    parser.add_argument(
        "--disable-clip-phase",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Mask trailing clip-phase scalar in goal obs to 0.0 (MotionCommandCfg.include_phase=False)",
    )
    parser.add_argument(
        "--long-clips",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Use long-clip subject lists (multi-train-long.txt / multi-held-out-long.txt) and long calibrations",
    )
    parser.add_argument(
        "--cal-tag",
        type=str,
        default=None,
        help="Optional calibration/clip tag under subject_dir (e.g. 'v42' -> multi-train-v42.txt & shoe_calibrations_v42/)",
    )
    parser.add_argument(
        "--impedance-metabolic-reg",
        action=argparse.BooleanOptionalAction,
        default=sup,
        help="Weight impedance QP diagonal regularizer by Umberger activation/maintenance cost",
    )
    parser.add_argument(
        "--impedance-metabolic-reg-clip",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=sup,
        help="Clamp range (min max) for Umberger metabolic QP regularizer weights (e.g. 0.5 2.5)",
    )
    parser.add_argument("--impedance-pgd-iters", type=int, default=sup, help="FISTA iterations in ImpedanceMuscleMapper")
    parser.add_argument("--impedance-reg", type=float, default=sup, help="Base QP diagonal regularization weight")
    parser.add_argument(
        "--impedance-cocontract-scale",
        type=float,
        default=sup,
        help="Scale mapping excess joint stiffness (relu(tanh(raw_kp))) into torque-nullspace co-contraction",
    )
    parser.add_argument(
        "--impedance-tau-cap-frac",
        type=float,
        default=sup,
        help="Nominal stiffness prior fraction of joint isometric torque capacity",
    )
    parser.add_argument(
        "--impedance-omega-n",
        type=float,
        default=sup,
        help="Nominal natural frequency [rad/s] for inertial stiffness prior (e.g. 10.0 for v33)",
    )
    parser.add_argument("--impedance-zeta", type=float, default=sup, help="Nominal damping ratio prior in impedance mapper")
    parser.add_argument(
        "--impedance-tau-act",
        type=float,
        default=sup,
        help="First-order smoothing time constant [s] for impedance parameters (0 disables)",
    )
    parser.add_argument(
        "--recruitment-knee-target",
        type=float,
        default=sup,
        help="Soft preferred activation target k in [0, 1] for bilateral knee muscles in ImpedanceMuscleMapper (0: off)",
    )
    parser.add_argument(
        "--recruitment-bi-multiplier",
        type=float,
        default=sup,
        help="Regularization weight multiplier b > 0 for bilateral two-joint muscles in ImpedanceMuscleMapper (1: off)",
    )
    parser.add_argument("--rigid-tendons", action="store_true", help="Disable compliant series-elastic tendon physics")
    parser.add_argument(
        "--bristle-shear-fraction",
        type=float,
        default=None,
        help="Override tangential bristle_shear_fraction on all mounted shoes (e.g. 1.0 for true foam G_eq)",
    )
    parser.add_argument("--no-anti-cocontract", action="store_true", help="Disable activation-smoothing / effort preset")
    parser.add_argument("--human-mode", choices=("off", "control", "head", "joint"), default="off")
    parser.add_argument("--human-targets", type=Path)
    parser.add_argument("--human-alpha", type=float, default=0.01)
    parser.add_argument("--human-wm-weight", type=float, default=0.1)
    parser.add_argument("--human-raw-weight", type=float, default=0.25)
    parser.add_argument("--human-phase-bins", type=int, default=8)
    fixed = parser.add_mutually_exclusive_group()
    fixed.add_argument("--fit-fixed-head", action="store_true")
    fixed.add_argument("--fixed-head-checkpoint", type=Path)
    parser.add_argument("--human-dry-run", action="store_true")
    parser.add_argument("--human-audit", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    parser.add_argument("--no-overlap", action="store_true", help="Disable collect/wm stream overlap")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    ns = parser.parse_args(argv)
    explicit_keys = frozenset(vars(ns).keys())
    resolved = dict(LEGACY_REWARD_DEFAULTS)
    if ns.preset is not None:
        resolved.update(TRAINING_PRESETS[ns.preset])
    explicit = vars(ns)
    for key, val in resolved.items():
        if key not in explicit:
            setattr(ns, key, val)
    ns._explicit_cli_keys = explicit_keys
    return ns


def main():
    parser = build_arg_parser()
    args = parse_args()

    fixed = args.fit_fixed_head or args.fixed_head_checkpoint is not None
    if fixed:
        if not args.eval_checkpoint or args.eval_last_k != 1 or args.eval_checkpoints or args.cal_tag != "v45" or not args.subject_dir:
            parser.error("C-fixed requires one --eval-checkpoint and a v45 subject")
        if args.eval_train != args.fit_fixed_head or args.motion_file or args.eval_all or args.eval_swap:
            parser.error("Use --eval-train for fixed-head fitting and default held-out motion for scoring")
    supervised = args.human_mode != "off"
    if supervised:
        if not args.human_targets or not args.subject_dir or args.cal_tag != "v45":
            parser.error("2b requires --subject-dir, --human-targets and --cal-tag v45")
        if args.resume_checkpoint or args.motion_file or args.smoke or args.eval_checkpoint or args.eval_checkpoints:
            parser.error("Use 2b mode for new paired training only. Evaluation restores the checkpoint mode.")
        if args.recruitment_knee_target or args.recruitment_bi_multiplier not in (None, 1.0):
            parser.error("2b requires unmodified base recruitment")
        weights = (args.human_alpha, args.human_wm_weight, args.human_raw_weight)
        if not all(np.isfinite(w) and w >= 0 for w in weights) or args.human_phase_bins < 1:
            parser.error("Invalid 2b weights or phase count")
        args.metabolic_weight = 0.0
    elif args.human_targets or args.human_dry_run or args.human_audit:
        parser.error("Specify a supervised --human-mode")
    checkpoint = None
    has_stage2_resume_flag = (
        args.resume_wm_warmup_iters > 0
        or args.resume_pi_lr_mult is not None
        or args.resume_reset_pi_opt
    )
    if has_stage2_resume_flag and not args.resume_checkpoint:
        parser.error("Stage-2 resume flags require --resume-checkpoint")
    if args.resume_wm_warmup_iters < 0:
        parser.error("--resume-wm-warmup-iters must be >= 0")
    if args.resume_pi_lr_mult is not None and not (np.isfinite(args.resume_pi_lr_mult) and args.resume_pi_lr_mult > 0.0):
        parser.error("--resume-pi-lr-mult must be finite and > 0")
    if args.resume_checkpoint:
        checkpoint = args.resume_checkpoint.resolve()
        if args.eval_checkpoint or args.eval_checkpoints or args.smoke or args.stress_steps:
            parser.error("--resume-checkpoint requires training mode")
        if not checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {checkpoint}")
        if checkpoint.parent.parent != args.out.resolve().parent:
            parser.error("The checkpoint run and output run must share a parent directory")
        if checkpoint.parent == args.out.resolve():
            parser.error("Use a new output directory for the resumed run")

    if args.subject_dir is not None:
        sdir = args.subject_dir.resolve()
        subject_scale = json.loads((sdir / "subject_scale.json").read_text(encoding="utf-8"))
        use_long = bool(args.long_clips or _infer_long_clips_from_motion_file(args.motion_file))
        train_list, held_list, fr3_cal_path, dev3_cal_path = resolve_subject_paths(
            sdir,
            long_clips=use_long,
            cal_tag=args.cal_tag,
            fr3_calibration=args.fr3_calibration,
            dev3_calibration=args.dev3_calibration,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        if args.cal_tag == "v45":
            for shoe, cal in (("FR3", fr3_cal_path), ("Dev3", dev3_cal_path)):
                expected = sdir / "shoe_calibrations_v45" / f"{shoe}_summary.json"
                if cal.resolve() != expected.resolve() or not expected.is_file():
                    parser.error(f"Expected v45 calibration at {expected}")
            for split, manifest in (("train", train_list), ("held-out", held_list)):
                def _norm_p(raw: str) -> Path:
                    if os.name != "nt" and len(raw) >= 3 and raw[1] == ":" and raw[2] in ("\\", "/"):
                        raw = "/mnt/" + raw[0].lower() + "/" + raw[3:].replace("\\", "/")
                    return Path(raw).resolve()
                clips = [_norm_p(p.strip()) for p in manifest.read_text().splitlines() if p.strip()]
                if len(set(clips)) != len(clips) or {_clip_shoe_key(p) for p in clips} != {"fr3", "dev3"}:
                    parser.error(f"Expected unique clips from both shoes in {manifest}")
                for clip in clips:
                    if not clip.is_file() or split not in clip.parts or "calibrated_v45" not in clip.parts:
                        parser.error(f"Wrong v45 {split} clip: {clip}")
        fr3_cal = json.loads(fr3_cal_path.read_text(encoding="utf-8"))
        dev3_cal = json.loads(dev3_cal_path.read_text(encoding="utf-8"))
        if os.name != "nt":
            for cal in (fr3_cal, dev3_cal):
                sm = cal.get("shoe_mount", {})
                for k in ("right_artifact", "left_artifact", "right_plantar_mesh", "left_plantar_mesh"):
                    v = sm.get(k)
                    if isinstance(v, str) and len(v) >= 3 and v[1] == ":" and v[2] in ("\\", "/"):
                        sm[k] = "/mnt/" + v[0].lower() + "/" + v[3:].replace("\\", "/")
        mode_tag = args.cal_tag if args.cal_tag else ("long" if use_long else "short")
        print(
            f"[Subject] {sdir.name} ({mode_tag}): FR3 cal={fr3_cal_path.parent.name}/{fr3_cal_path.name}, "
            f"Dev3 cal={dev3_cal_path.parent.name}/{dev3_cal_path.name}",
            flush=True,
        )
    else:
        fr3_cal = json.loads((args.fr3_calibration or FR3_CALIBRATION).read_text(encoding="utf-8"))
        dev3_cal = json.loads((args.dev3_calibration or DEV3_CALIBRATION).read_text(encoding="utf-8"))
        if fr3_cal["subject_scale"] != dev3_cal["subject_scale"]:
            raise ValueError("FR3 and Dev3 subject_scale must match for shared skeleton multi-shoe training")
        subject_scale = fr3_cal["subject_scale"]
        train_list, held_list = write_motion_lists(args.out)

    mount = swapped_mount(fr3_cal, dev3_cal) if args.eval_swap else combined_mount(fr3_cal, dev3_cal)
    if args.bristle_shear_fraction is not None:
        for entry in mount["shoes"]:
            entry["bristle_shear_fraction"] = float(args.bristle_shear_fraction)
        print(f"[Contact] Overriding bristle_shear_fraction={args.bristle_shear_fraction:.3f} on all shoes", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    _apply_subject_scale_env(subject_scale)

    if args.eval_checkpoint or args.eval_checkpoints:
        if args.eval_train and (args.eval_all or args.eval_swap):
            raise ValueError("--eval-train cannot be combined with --eval-all or --eval-swap")
        eval_clips = (
            args.motion_file.resolve()
            if args.motion_file is not None
            else (
                train_list
                if args.eval_train
                else (write_all_clips_list(train_list, held_list, args.out) if (args.eval_all or args.eval_swap) else held_list)
            )
        )
        extra_meta: dict | None = None
        if args.eval_swap:
            eval_clips, shift_info = prepare_swapped_clips(eval_clips, args.out, fr3_cal, dev3_cal)
            extra_meta = {"eval_swap": True, "swap_datum_adjustment": shift_info}
            print(
                f"[EvalSwap] Adjusted root_pos.z datum: FR3->Dev3 {shift_info['fr3_to_dev3_z_shift_m']*1e3:+.2f}mm, "
                f"Dev3->FR3 {shift_info['dev3_to_fr3_z_shift_m']*1e3:+.2f}mm",
                flush=True,
            )
        ckpts = (
            [c.resolve() for c in args.eval_checkpoints]
            if args.eval_checkpoints
            else select_last_k_checkpoints(args.eval_checkpoint, args.eval_last_k)
        )
        if len(ckpts) == 1:
            evaluate_checkpoint(
                args.out,
                ckpts[0],
                mount,
                subject_scale,
                eval_clips,
                extra_meta=extra_meta,
                disable_clip_phase=args.disable_clip_phase,
                recruitment_knee_target=args.recruitment_knee_target,
                recruitment_bi_multiplier=args.recruitment_bi_multiplier,
                fixed=fixed, disable_compile=args.no_compile or args.cal_tag == "v45",
            )
            if fixed:
                _fixed_readout(args, ckpts[0], sdir, subject_scale)
            elif args.cal_tag == "v45":
                from analyze_metabolics import analyze_rollout
                from muscle_supermimic.assets.robots.mshuman700 import SubjectScale

                report = analyze_rollout(
                    args.out / "holdout-rollout.npz", subject_scale=SubjectScale.from_dict(subject_scale),
                    out_dir=args.out / "metabolics",
                )
                print("[v45] Matched energetic channels", report.get("human_power", "raw only"), flush=True)
        else:
            evaluate_checkpoints_multi(
                args.out,
                ckpts,
                mount,
                subject_scale,
                eval_clips,
                extra_meta=extra_meta,
                disable_clip_phase=args.disable_clip_phase,
                recruitment_knee_target=args.recruitment_knee_target,
                recruitment_bi_multiplier=args.recruitment_bi_multiplier,
                disable_compile=args.no_compile or args.cal_tag == "v45",
            )
        return

    task_id = TASK_METABOLIC if args.metabolic_weight > 0 else TASK
    cfg = TrainConfig.from_task(task_id)
    agent_settings = yaml.full_load((ORIGINAL / "agent.yaml").read_text(encoding="utf-8"))
    for field in fields(cfg.agent):
        if field.name in agent_settings and field.name not in {"experiment_name", "run_name"}:
            setattr(cfg.agent, field.name, agent_settings[field.name])
    prior_env = yaml.load((ORIGINAL / "env.yaml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for name, reward in cfg.env.rewards.items():
        if name not in prior_env["rewards"]:
            continue
        original_reward = prior_env["rewards"][name]
        reward.weight = float(original_reward["weight"])
        reward.params = {key: yaml.safe_load(value) for key, value in original_reward["params"].items()}
    if args.metabolic_weight > 0:
        cfg.env.rewards["metabolic_cost"].weight = float(args.metabolic_weight)
        cfg.env.rewards["metabolic_cost"].params["scale_w_kg"] = float(args.metabolic_scale)
        if args.metabolic_cot:
            cfg.env.rewards["metabolic_cost"].params["use_cot"] = True
    for grf_term, xy_scale in (("mimic_grf", 1.0), ("mimic_grf_xy", 0.75)):
        if grf_term in cfg.env.rewards:
            cfg.env.rewards[grf_term].params["flight_zero"] = bool(args.flight_zero)
            if args.flight_zero and args.flight_scale_bw > 0:
                cfg.env.rewards[grf_term].params["flight_scale_bw"] = float(args.flight_scale_bw * xy_scale)
    if args.qpos_weight is not None:
        cfg.env.rewards["mimic_qpos"].weight = float(args.qpos_weight)
    if args.qpos_wexp is not None:
        cfg.env.rewards["mimic_qpos"].params["w_exp"] = float(args.qpos_wexp)
    if args.qpos_controlled_only is not None and "mimic_qpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_qpos"].params["controlled_only"] = bool(args.qpos_controlled_only)
    if args.qpos_tol_deg > 0.0 and "mimic_qpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_qpos"].params["q_tol_rad"] = float(np.deg2rad(args.qpos_tol_deg))
    if args.mimic_scale is not None:
        for k in ("mimic_qpos", "mimic_qvel", "mimic_root_pos", "mimic_root_vel",
                  "mimic_rpos", "mimic_rquat", "mimic_rvel_rot", "mimic_rvel_lin"):
            if k in cfg.env.rewards:
                cfg.env.rewards[k].weight = float(cfg.env.rewards[k].weight) * float(args.mimic_scale)
    if args.rpos_weight is not None and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].weight = float(args.rpos_weight)
    if args.rpos_wexp is not None and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].params["w_exp"] = float(args.rpos_wexp)
    if args.rpos_calcn_forefoot_offset_m is not None and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].params["calcn_forefoot_offset_m"] = float(args.rpos_calcn_forefoot_offset_m)
    if args.rpos_tol_cm > 0.0 and "mimic_rpos" in cfg.env.rewards:
        cfg.env.rewards["mimic_rpos"].params["tol_m"] = float(args.rpos_tol_cm) * 1.0e-2
    if args.root_pos_weight is not None and "mimic_root_pos" in cfg.env.rewards:
        cfg.env.rewards["mimic_root_pos"].weight = float(args.root_pos_weight)
    if args.root_pos_z_weight is not None and "mimic_root_pos" in cfg.env.rewards:
        cfg.env.rewards["mimic_root_pos"].params["z_weight"] = float(args.root_pos_z_weight)
    if args.root_pos_flight_z_weight is not None and "mimic_root_pos" in cfg.env.rewards:
        cfg.env.rewards["mimic_root_pos"].params["flight_z_weight"] = float(args.root_pos_flight_z_weight)
    if args.rquat_weight is not None and "mimic_rquat" in cfg.env.rewards:
        cfg.env.rewards["mimic_rquat"].weight = float(args.rquat_weight)
    if args.rquat_wexp is not None and "mimic_rquat" in cfg.env.rewards:
        cfg.env.rewards["mimic_rquat"].params["w_exp"] = float(args.rquat_wexp)
    if args.rquat_foot_weight is not None and "mimic_rquat" in cfg.env.rewards:
        cfg.env.rewards["mimic_rquat"].params["foot_weight"] = float(args.rquat_foot_weight)
    if args.rquat_tol_deg > 0.0 and "mimic_rquat" in cfg.env.rewards:
        cfg.env.rewards["mimic_rquat"].params["tol_rad"] = float(np.deg2rad(args.rquat_tol_deg))
    if args.foot_ori_weight is not None and args.foot_ori_weight > 0:
        foot_ori_params = {"command_name": "motion", "w_exp": float(args.foot_ori_wexp)}
        if args.foot_ori_tol_deg > 0.0:
            foot_ori_params["tol_rad"] = float(np.deg2rad(args.foot_ori_tol_deg))
        cfg.env.rewards["mimic_foot_ori"] = RewardTermCfg(
            func=mdp_rewards.mimic_foot_ori,
            weight=float(args.foot_ori_weight),
            params=foot_ori_params,
        )
    if args.mtp_weight > 0:
        mtp_params = {"command_name": "motion", "w_exp": float(args.mtp_wexp)}
        if args.mtp_tol_deg > 0.0:
            mtp_params["tol_rad"] = float(np.deg2rad(args.mtp_tol_deg))
        cfg.env.rewards["mimic_passive_mtp"] = RewardTermCfg(
            func=mdp_rewards.mimic_passive_mtp,
            weight=float(args.mtp_weight),
            params=mtp_params,
        )
    if args.grf_weight is not None and "mimic_grf" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf"].weight = float(args.grf_weight)
    if args.grf_scale_bw is not None and "mimic_grf" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf"].params["scale_bw"] = float(args.grf_scale_bw)
    if args.grf_tol_bw > 0.0 and "mimic_grf" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf"].params["tol_bw"] = float(args.grf_tol_bw)
    if args.grf_xy_weight is not None and "mimic_grf_xy" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf_xy"].weight = float(args.grf_xy_weight)
    if args.grf_xy_tol_bw > 0.0 and "mimic_grf_xy" in cfg.env.rewards:
        cfg.env.rewards["mimic_grf_xy"].params["tol_bw"] = float(args.grf_xy_tol_bw)
    if args.speed_weight is not None and "mimic_forward_speed" in cfg.env.rewards:
        cfg.env.rewards["mimic_forward_speed"].weight = float(args.speed_weight)
    if args.speed_scale is not None and "mimic_forward_speed" in cfg.env.rewards:
        cfg.env.rewards["mimic_forward_speed"].params["scale_mps"] = float(args.speed_scale)
    motion = cfg.env.commands["motion"]
    if args.balance_shoes:
        train_list = balance_shoe_clips(train_list, args.out)
    motion.motion_file = str(train_list)
    motion.compliant_tendons = not args.rigid_tendons
    if args.disable_clip_phase:
        motion.include_phase = False
    if args.episode_length_s is not None:
        cfg.env.episode_length_s = float(args.episode_length_s)
    if not args.no_anti_cocontract:
        # Muscle activation/deactivation (10/40 ms) and 2000 Hz compliant tendons already provide
        # physiological lag; keep activation-aware allocation without double-filtering impedance commands.
        cfg.agent.impedance_tau_act = 0.0
        cfg.agent.impedance_act_aware = True
        cfg.env.rewards["muscle_effort"].weight = (
            float(args.muscle_effort_weight) if args.muscle_effort_weight is not None else 2.0
        )
    elif args.muscle_effort_weight is not None:
        cfg.env.rewards["muscle_effort"].weight = float(args.muscle_effort_weight)
    apply_impedance_args(cfg.agent, args)
    prior_motion = prior_env["commands"]["motion"]
    for key in ("sampling_mode", "lookahead", "stride", "gamma", "bin_seconds", "init_activation", "bin_fix", "fail_reset"):
        setattr(motion, key, yaml.safe_load(prior_motion[key]))
    cfg.env.auto_reset = yaml.safe_load(prior_env["auto_reset"])
    apply_shoe_mount(motion.shoes, mount)
    cfg.env.scene.num_envs = args.envs
    cfg.env.sim.nconmax = 8
    cfg.env.sim.njmax = 64
    cfg.agent.utd = float(args.utd)
    cfg.agent.wm_batches = int(args.wm_batches)
    if args.wm_batch is not None:
        cfg.agent.wm_batch = int(args.wm_batch)
    if args.pi_batch is not None:
        cfg.agent.pi_batch = int(args.pi_batch)
    cfg.agent.wm_shoe_prior = True
    cfg.agent.wm_shoe_material = not args.no_material
    cfg.agent.wm_contact_residual = True
    cfg.agent.critic_shoe_info = bool(args.critic_shoe_info)
    if args.action_noise is not None:
        cfg.agent.action_noise = float(args.action_noise)
    if args.action_noise_tau is not None:
        cfg.agent.action_noise_tau = float(args.action_noise_tau)
    if args.action_noise_min_frac is not None:
        cfg.agent.action_noise_min_frac = float(args.action_noise_min_frac)
    cfg.agent.resume = checkpoint is not None
    if cfg.agent.resume:
        cfg.agent.load_run = re.escape(checkpoint.parent.name) + r"\Z"
        cfg.agent.load_checkpoint = re.escape(checkpoint.name) + r"\Z"
    apply_resume_args(cfg.agent, args)
    cfg.agent.upload_model = False
    cfg.agent.max_iterations = args.iterations
    cfg.agent.run_name = args.out.name
    cfg.agent.log_interval = 10
    cfg.agent.save_interval = args.save_every
    cfg.agent.compile = motion.compile = not args.no_compile
    cfg.agent.overlap_collect = cfg.agent.overlap_wm = not args.no_overlap
    if args.no_cuda_graph:
        cfg.agent.cuda_graph = cfg.agent.collect_graph = False
        cfg.agent.overlap_collect = cfg.agent.overlap_wm = False
    if supervised:
        from muscle_supermimic.rl.supermimic.human import read_pre

        cfg.agent.human_target = read_pre(args.human_targets, sdir.name)
        for key in ("human_mode", "human_alpha", "human_wm_weight", "human_raw_weight", "human_phase_bins"):
            setattr(cfg.agent, key, getattr(args, key))
        cfg.agent.no_sync = bool(cfg.agent.cuda_graph or cfg.agent.collect_graph)
        cfg.agent.wm_only_iters = 0
        cfg.agent.human_audit = args.human_audit
        if args.human_audit:
            cfg.agent.log_interval = 1
        config = {
            "subject": sdir.name, "target": cfg.agent.human_target, "mode": args.human_mode,
            "train": str(train_list), "held_out": str(held_list), "phase_bins": args.human_phase_bins,
            "execution": "cuda_graph" if cfg.agent.cuda_graph else "eager",
            "compile": bool(cfg.agent.compile),
            "cuda_graph": bool(cfg.agent.cuda_graph),
            "collect_graph": bool(cfg.agent.collect_graph),
            "overlap": bool(cfg.agent.overlap_collect or cfg.agent.overlap_wm),
            "target_path": str(args.human_targets.resolve()),
        }
        print("[2b]", config, flush=True)
        (args.out / "human_context.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if args.human_dry_run:
            return
    if args.smoke:
        cfg.agent.wm_only_iters = 0
        cfg.agent.warmup_steps = 64
        cfg.agent.wm_batches = 1
        cfg.agent.wm_batch = 512
        cfg.agent.pi_batch = 16
        cfg.agent.horizon = 4
        cfg.agent.compile = cfg.agent.cuda_graph = cfg.agent.collect_graph = False
        cfg.agent.overlap_collect = cfg.agent.overlap_wm = False
        cfg.agent.no_sync = False
        cfg.agent.log_interval = 1
        motion.compile = False
    if args.stress_steps:
        stress_test(cfg, args.out, args.stress_steps)
        return
    torch.set_float32_matmul_precision("high")
    run_train(task_id, cfg, args.out.resolve())


if __name__ == "__main__":
    main()

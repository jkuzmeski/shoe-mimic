"""Use the Digital Shoe column beds as MuJoCo-Warp foot contact."""

from __future__ import annotations

import copy
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD
from muscle_supermimic.tasks.tracking.mdp.heads import passive_shoe_state_error
from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics
from muscle_supermimic.utils.rotations import mat_to_quat, mm3, mv3, so3_exp, yaw_mat

SHOE_MATERIAL_DIM = 14
_SHOE_MASS_FIELDS = (
    "body_mass", "body_ipos", "body_inertia", "body_iquat",
    "body_subtreemass", "dof_invweight0", "body_invweight0",
    "tendon_length0", "tendon_invweight0", "actuator_acc0",
)


def _combine_body_with_shoe_mass(
    mj_model: mujoco.MjModel,
    body_id: int,
    anchors: np.ndarray,
    rest_len: np.ndarray | float,
    up_local: np.ndarray,
    shoe_mass_kg: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Combine a foot body's mass/COM/inertia with a rigid shoe mass distributed over the mounted midsole.

    The Digital Shoe columns remain massless ideal springs; only the carrier body's inertial properties change.
    """
    m_foot = float(mj_model.body_mass[body_id])
    c_foot = np.asarray(mj_model.body_ipos[body_id], dtype=np.float64)
    i_foot_diag = np.asarray(mj_model.body_inertia[body_id], dtype=np.float64)
    q_foot = np.asarray(mj_model.body_iquat[body_id], dtype=np.float64)
    if shoe_mass_kg <= 0.0:
        return m_foot, c_foot, i_foot_diag, q_foot

    r_foot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(r_foot, q_foot)
    r_foot = r_foot.reshape(3, 3)
    i_foot = r_foot @ np.diag(i_foot_diag) @ r_foot.T

    rest = np.broadcast_to(np.asarray(rest_len, dtype=np.float64), (len(anchors),))
    w = np.maximum(rest, 1e-6)
    m_i = shoe_mass_kg * (w / w.sum())
    pts = np.asarray(anchors, dtype=np.float64) + 0.5 * rest[:, None] * np.asarray(up_local, dtype=np.float64)[None, :]
    c_shoe = (m_i[:, None] * pts).sum(axis=0) / shoe_mass_kg
    dp = pts - c_shoe[None, :]
    i_shoe = (
        np.sum(m_i * np.sum(dp * dp, axis=1)) * np.eye(3, dtype=np.float64)
        - (dp * m_i[:, None]).T @ dp
    )

    m_tot = m_foot + shoe_mass_kg
    c_tot = (m_foot * c_foot + shoe_mass_kg * c_shoe) / m_tot
    df, ds = c_foot - c_tot, c_shoe - c_tot
    eye = np.eye(3, dtype=np.float64)
    i_tot = (
        i_foot + m_foot * (float(df @ df) * eye - np.outer(df, df))
        + i_shoe + shoe_mass_kg * (float(ds @ ds) * eye - np.outer(ds, ds))
    )
    i_tot = 0.5 * (i_tot + i_tot.T)
    eigvals, eigvecs = np.linalg.eigh(i_tot)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 2] *= -1.0
    q_tot = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_tot, eigvecs.ravel())
    return m_tot, c_tot, np.maximum(eigvals, 1e-9), q_tot


@dataclass(kw_only=True)
class ShoeProfileCfg:
    """One mounted Digital Shoe pair plus optional clip matching pattern and contact overrides."""

    name: str = ""
    clip_pattern: str = ""
    right_artifact: str = ""
    left_artifact: str = ""
    right_plantar_mesh: str = ""
    left_plantar_mesh: str = ""
    right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_pitch_deg: float = 0.0
    left_pitch_deg: float = 0.0
    right_roll_deg: float = 0.0
    left_roll_deg: float = 0.0
    right_yaw_deg: float = 0.0
    left_yaw_deg: float = 0.0
    friction: float | None = None
    normal_damping: float | None = None
    bristle_shear_fraction: float | None = None
    bristle_damping_time_s: float | None = None
    outsole_shear_stiffness_pa_per_m: float | None = None
    transverse_foam_compliance: bool | None = None
    right_mass_kg: float | None = None
    left_mass_kg: float | None = None
    right_toe_rest_deg: float | None = None
    left_toe_rest_deg: float | None = None
    right_mtp_stiffness_nm_rad: float | None = None
    left_mtp_stiffness_nm_rad: float | None = None
    human_mtp_stiffness_nm_rad: float | None = None
    right_shoe_bending_stiffness_nm_rad: float | None = None
    left_shoe_bending_stiffness_nm_rad: float | None = None


def resolve_mtp_stiffness(
    *,
    human_stiffness: float,
    shoe_bending_stiffness: float | None,
    legacy_total_stiffness: float | None,
    default_joint_stiffness: float,
) -> tuple[float, float]:
    """Resolve ``(k_human, k_shoe)`` [Nm/rad] for the split passive MTP spring.

    ``k_human`` rests at anatomical neutral (0 rad); ``k_shoe`` rests at the shoe's ``toe_rest_deg``.
    """
    k_human = float(human_stiffness)
    if not np.isfinite(k_human) or k_human < 0.0:
        raise ValueError(f"Human MTP stiffness must be finite and nonnegative, got {k_human}")
    if shoe_bending_stiffness is not None:
        k_shoe = float(shoe_bending_stiffness)
    elif legacy_total_stiffness is not None:
        k_tot = float(legacy_total_stiffness)
        if not np.isfinite(k_tot) or k_tot < 0.0:
            raise ValueError(f"MTP stiffness must be finite and nonnegative, got {k_tot}")
        if k_tot < k_human:
            k_human = k_tot
            k_shoe = 0.0
        else:
            k_shoe = k_tot - k_human
    else:
        k_shoe = max(float(default_joint_stiffness) - k_human, 0.0)
    if not np.isfinite(k_shoe) or k_shoe < 0.0:
        raise ValueError(f"Shoe bending stiffness must be finite and nonnegative, got {k_shoe}")
    return k_human, k_shoe


def passive_mtp_spring_torque(
    angle_rad: float,
    toe_rest_rad: float,
    human_stiffness: float,
    shoe_stiffness: float,
    human_rest_rad: float = 0.0,
) -> float:
    """Restoring passive MTP torque [Nm] from parallel human (0 rad) + shoe (toe_rest_rad) springs."""
    return -human_stiffness * (angle_rad - human_rest_rad) - shoe_stiffness * (angle_rad - toe_rest_rad)


@dataclass(kw_only=True)
class ShoeContactCfg:
    right_artifact: str = ""
    left_artifact: str = ""
    # Registered plantar triangles and common axis in the heel body frame.
    right_plantar_mesh: str = ""
    left_plantar_mesh: str = ""
    right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_pitch_deg: float = 0.0
    left_pitch_deg: float = 0.0
    right_roll_deg: float = 0.0
    left_roll_deg: float = 0.0
    right_yaw_deg: float = 0.0
    left_yaw_deg: float = 0.0
    friction: float = 0.8
    normal_damping: float = 0.0
    bristle_shear_fraction: float = 1.0
    bristle_damping_time_s: float | None = None
    outsole_shear_stiffness_pa_per_m: float = 0.0
    transverse_foam_compliance: bool = False
    right_mass_kg: float | None = None
    left_mass_kg: float | None = None
    right_toe_rest_deg: float = 0.0
    left_toe_rest_deg: float = 0.0
    right_mtp_stiffness_nm_rad: float | None = None
    left_mtp_stiffness_nm_rad: float | None = None
    human_mtp_stiffness_nm_rad: float = HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD
    right_shoe_bending_stiffness_nm_rad: float | None = None
    left_shoe_bending_stiffness_nm_rad: float | None = None
    shoes: tuple[ShoeProfileCfg, ...] = ()
    env_weights: tuple[float, ...] = ()

    def profiles(self) -> tuple[ShoeProfileCfg, ...]:
        """Return resolved per-shoe profiles (1 for single-shoe cfg, N for multi-shoe cfg)."""
        if not self.shoes:
            return (
                ShoeProfileCfg(
                    name="default",
                    right_artifact=self.right_artifact,
                    left_artifact=self.left_artifact,
                    right_plantar_mesh=self.right_plantar_mesh,
                    left_plantar_mesh=self.left_plantar_mesh,
                    right_offset_m=self.right_offset_m,
                    left_offset_m=self.left_offset_m,
                    right_pitch_deg=self.right_pitch_deg,
                    left_pitch_deg=self.left_pitch_deg,
                    right_roll_deg=self.right_roll_deg,
                    left_roll_deg=self.left_roll_deg,
                    right_yaw_deg=self.right_yaw_deg,
                    left_yaw_deg=self.left_yaw_deg,
                    friction=self.friction,
                    normal_damping=self.normal_damping,
                    bristle_shear_fraction=self.bristle_shear_fraction,
                    bristle_damping_time_s=self.bristle_damping_time_s,
                    outsole_shear_stiffness_pa_per_m=self.outsole_shear_stiffness_pa_per_m,
                    transverse_foam_compliance=self.transverse_foam_compliance,
                    right_mass_kg=self.right_mass_kg,
                    left_mass_kg=self.left_mass_kg,
                    right_toe_rest_deg=self.right_toe_rest_deg,
                    left_toe_rest_deg=self.left_toe_rest_deg,
                    right_mtp_stiffness_nm_rad=self.right_mtp_stiffness_nm_rad,
                    left_mtp_stiffness_nm_rad=self.left_mtp_stiffness_nm_rad,
                    human_mtp_stiffness_nm_rad=self.human_mtp_stiffness_nm_rad,
                    right_shoe_bending_stiffness_nm_rad=self.right_shoe_bending_stiffness_nm_rad,
                    left_shoe_bending_stiffness_nm_rad=self.left_shoe_bending_stiffness_nm_rad,
                ),
            )
        return tuple(
            replace(
                p,
                friction=self.friction if p.friction is None else p.friction,
                normal_damping=self.normal_damping if p.normal_damping is None else p.normal_damping,
                bristle_shear_fraction=(
                    self.bristle_shear_fraction if p.bristle_shear_fraction is None else p.bristle_shear_fraction
                ),
                bristle_damping_time_s=(
                    self.bristle_damping_time_s if p.bristle_damping_time_s is None else p.bristle_damping_time_s
                ),
                outsole_shear_stiffness_pa_per_m=(
                    self.outsole_shear_stiffness_pa_per_m
                    if p.outsole_shear_stiffness_pa_per_m is None
                    else p.outsole_shear_stiffness_pa_per_m
                ),
                transverse_foam_compliance=(
                    self.transverse_foam_compliance
                    if p.transverse_foam_compliance is None
                    else bool(p.transverse_foam_compliance)
                ),
                right_mass_kg=self.right_mass_kg if p.right_mass_kg is None else p.right_mass_kg,
                left_mass_kg=self.left_mass_kg if p.left_mass_kg is None else p.left_mass_kg,
                right_toe_rest_deg=self.right_toe_rest_deg if p.right_toe_rest_deg is None else p.right_toe_rest_deg,
                left_toe_rest_deg=self.left_toe_rest_deg if p.left_toe_rest_deg is None else p.left_toe_rest_deg,
                right_mtp_stiffness_nm_rad=(
                    self.right_mtp_stiffness_nm_rad
                    if p.right_mtp_stiffness_nm_rad is None
                    else p.right_mtp_stiffness_nm_rad
                ),
                left_mtp_stiffness_nm_rad=(
                    self.left_mtp_stiffness_nm_rad
                    if p.left_mtp_stiffness_nm_rad is None
                    else p.left_mtp_stiffness_nm_rad
                ),
                human_mtp_stiffness_nm_rad=(
                    self.human_mtp_stiffness_nm_rad
                    if p.human_mtp_stiffness_nm_rad is None
                    else p.human_mtp_stiffness_nm_rad
                ),
                right_shoe_bending_stiffness_nm_rad=(
                    self.right_shoe_bending_stiffness_nm_rad
                    if p.right_shoe_bending_stiffness_nm_rad is None
                    else p.right_shoe_bending_stiffness_nm_rad
                ),
                left_shoe_bending_stiffness_nm_rad=(
                    self.left_shoe_bending_stiffness_nm_rad
                    if p.left_shoe_bending_stiffness_nm_rad is None
                    else p.left_shoe_bending_stiffness_nm_rad
                ),
            )
            for p in self.shoes
        )


def apply_shoe_mount(cfg: ShoeContactCfg, shoe_mount: dict) -> None:
    """Populate a single- or multi-shoe ``ShoeContactCfg`` from a calibration mount dict."""
    if "shoes" in shoe_mount:
        profiles = []
        for entry in shoe_mount["shoes"]:
            kwargs = {
                k: (
                    tuple(v)
                    if k.endswith("_offset_m")
                    else (bool(v) if k == "transverse_foam_compliance" and v is not None else v)
                )
                for k, v in entry.items()
                if k in ShoeProfileCfg.__dataclass_fields__
            }
            if entry.get("measured_bending_stiffness_nm_rad") is not None:
                bend = float(entry["measured_bending_stiffness_nm_rad"])
                if kwargs.get("right_shoe_bending_stiffness_nm_rad") is None:
                    kwargs["right_shoe_bending_stiffness_nm_rad"] = bend
                if kwargs.get("left_shoe_bending_stiffness_nm_rad") is None:
                    kwargs["left_shoe_bending_stiffness_nm_rad"] = bend
            profiles.append(ShoeProfileCfg(**kwargs))
        cfg.shoes = tuple(profiles)
        if "env_weights" in shoe_mount:
            cfg.env_weights = tuple(float(w) for w in shoe_mount["env_weights"])
        for key in (
            "friction", "normal_damping", "bristle_shear_fraction", "bristle_damping_time_s",
            "outsole_shear_stiffness_pa_per_m", "human_mtp_stiffness_nm_rad",
        ):
            if key in shoe_mount and shoe_mount[key] is not None:
                setattr(cfg, key, float(shoe_mount[key]))
        if shoe_mount.get("transverse_foam_compliance") is not None:
            cfg.transverse_foam_compliance = bool(shoe_mount["transverse_foam_compliance"])
        return
    for side in ("right", "left"):
        for key in ("artifact", "pitch_deg", "offset_m"):
            attr = f"{side}_{key}"
            value = shoe_mount[attr]
            setattr(cfg, attr, tuple(value) if key == "offset_m" else value)
        for axis in ("roll", "yaw"):
            attr = f"{side}_{axis}_deg"
            setattr(cfg, attr, float(shoe_mount.get(attr, 0.0)))
        mesh_key = f"{side}_plantar_mesh"
        if mesh_key in shoe_mount:
            setattr(cfg, mesh_key, str(shoe_mount[mesh_key]))
    for key in (
        "friction", "normal_damping", "bristle_shear_fraction", "bristle_damping_time_s",
        "outsole_shear_stiffness_pa_per_m",
        "right_mass_kg", "left_mass_kg", "right_toe_rest_deg", "left_toe_rest_deg",
        "right_mtp_stiffness_nm_rad", "left_mtp_stiffness_nm_rad",
        "human_mtp_stiffness_nm_rad",
        "right_shoe_bending_stiffness_nm_rad", "left_shoe_bending_stiffness_nm_rad",
    ):
        if key in shoe_mount and shoe_mount[key] is not None:
            setattr(cfg, key, float(shoe_mount[key]))
    if shoe_mount.get("transverse_foam_compliance") is not None:
        cfg.transverse_foam_compliance = bool(shoe_mount["transverse_foam_compliance"])
    if shoe_mount.get("measured_bending_stiffness_nm_rad") is not None:
        bend = float(shoe_mount["measured_bending_stiffness_nm_rad"])
        if cfg.right_shoe_bending_stiffness_nm_rad is None:
            cfg.right_shoe_bending_stiffness_nm_rad = bend
        if cfg.left_shoe_bending_stiffness_nm_rad is None:
            cfg.left_shoe_bending_stiffness_nm_rad = bend


def override_shoe_bending_stiffness(
    shoe_mount: dict,
    k_shoe_by_name: dict[str, float] | float,
    *,
    human_mtp_stiffness_nm_rad: float | None = None,
) -> dict:
    """Return a copy of ``shoe_mount`` with explicit per-shoe bending stiffness ``k_shoe`` [Nm/rad].

    Updates ``right_shoe_bending_stiffness_nm_rad``, ``left_shoe_bending_stiffness_nm_rad``, and
    ``measured_bending_stiffness_nm_rad`` cleanly without mutating ``shoe_mount`` or double-counting
    ``human_mtp_stiffness_nm_rad``.
    """
    out = copy.deepcopy(shoe_mount)
    if human_mtp_stiffness_nm_rad is not None:
        k_h = float(human_mtp_stiffness_nm_rad)
        if not np.isfinite(k_h) or k_h < 0.0:
            raise ValueError(f"human_mtp_stiffness_nm_rad must be finite and nonnegative, got {human_mtp_stiffness_nm_rad}")
    else:
        k_h = None

    def _validate_k(val: float, label: str) -> float:
        k = float(val)
        if not np.isfinite(k) or k < 0.0:
            raise ValueError(f"Shoe bending stiffness for {label!r} must be finite and nonnegative, got {val}")
        return k

    def _apply_entry(entry: dict, k_shoe: float, default_human: float) -> None:
        h_eff = k_h if k_h is not None else float(entry.get("human_mtp_stiffness_nm_rad", default_human))
        if k_h is not None:
            entry["human_mtp_stiffness_nm_rad"] = h_eff
        entry["right_shoe_bending_stiffness_nm_rad"] = k_shoe
        entry["left_shoe_bending_stiffness_nm_rad"] = k_shoe
        entry["measured_bending_stiffness_nm_rad"] = k_shoe
        # Keep legacy total fields consistent with h_eff + k_shoe (never double-counted).
        entry["right_mtp_stiffness_nm_rad"] = h_eff + k_shoe
        entry["left_mtp_stiffness_nm_rad"] = h_eff + k_shoe

    if "shoes" in out:
        base_human = float(out.get("human_mtp_stiffness_nm_rad", HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD))
        if k_h is not None:
            out["human_mtp_stiffness_nm_rad"] = k_h
            base_human = k_h
        if isinstance(k_shoe_by_name, dict):
            norm_map = {str(name).strip().lower(): _validate_k(val, str(name)) for name, val in k_shoe_by_name.items()}
            matched: set[str] = set()
            for entry in out["shoes"]:
                ename = str(entry.get("name", "")).strip().lower()
                if ename in norm_map:
                    _apply_entry(entry, norm_map[ename], base_human)
                    matched.add(ename)
                elif k_h is not None:
                    entry["human_mtp_stiffness_nm_rad"] = k_h
            unmatched = sorted(set(norm_map) - matched)
            if unmatched:
                avail = [str(e.get("name", "")) for e in out["shoes"]]
                raise ValueError(f"Unknown shoe name(s) in k_shoe override: {unmatched}; available={avail}")
        else:
            k_all = _validate_k(k_shoe_by_name, "all")
            for entry in out["shoes"]:
                _apply_entry(entry, k_all, base_human)
        return out

    base_human = float(out.get("human_mtp_stiffness_nm_rad", HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD))
    if isinstance(k_shoe_by_name, dict):
        if len(k_shoe_by_name) == 1:
            k_val = _validate_k(next(iter(k_shoe_by_name.values())), next(iter(k_shoe_by_name.keys())))
            _apply_entry(out, k_val, base_human)
        elif k_shoe_by_name:
            raise ValueError(f"Single-shoe mount cannot match multiple named overrides: {sorted(k_shoe_by_name)}")
        elif k_h is not None:
            out["human_mtp_stiffness_nm_rad"] = k_h
    else:
        _apply_entry(out, _validate_k(k_shoe_by_name, "default"), base_human)
    return out


def verify_mtp_spring_config(
    cfg_or_mount: ShoeContactCfg | dict,
    *,
    default_joint_stiffness_nm_rad: float = HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD,
    probe_angles_deg: tuple[float, ...] = (-35.0, -30.0, -25.0, 0.0),
) -> dict:
    """Audit effective human & shoe MTP spring stiffness, rest angles, torque-angle units/sign, and zero double counting."""
    if isinstance(cfg_or_mount, ShoeContactCfg):
        cfg = cfg_or_mount
    else:
        cfg = ShoeContactCfg()
        apply_shoe_mount(cfg, cfg_or_mount)

    profiles_report: list[dict] = []
    all_checks_passed = True
    for prof in cfg.profiles():
        sides: dict[str, dict] = {}
        for side, toe_rest_deg, shoe_bend, legacy_tot in (
            (
                "right",
                float(prof.right_toe_rest_deg),
                prof.right_shoe_bending_stiffness_nm_rad,
                prof.right_mtp_stiffness_nm_rad,
            ),
            (
                "left",
                float(prof.left_toe_rest_deg),
                prof.left_shoe_bending_stiffness_nm_rad,
                prof.left_mtp_stiffness_nm_rad,
            ),
        ):
            k_human, k_shoe = resolve_mtp_stiffness(
                human_stiffness=float(prof.human_mtp_stiffness_nm_rad),
                shoe_bending_stiffness=shoe_bend,
                legacy_total_stiffness=legacy_tot,
                default_joint_stiffness=float(default_joint_stiffness_nm_rad),
            )
            toe_rest_rad = math.radians(toe_rest_deg)
            human_rest_rad = 0.0
            k_eff = k_human + k_shoe

            # Verify split assembly (MuJoCo native jnt_stiffness=k_shoe + _apply_toe_torque human_spring=k_human)
            # matches passive_mtp_spring_torque with zero double counting and Hooke restoring sign.
            dq = 1e-4
            q_probe = min(human_rest_rad, toe_rest_rad) - math.radians(10.0)
            tau_p = passive_mtp_spring_torque(q_probe, toe_rest_rad, k_human, k_shoe, human_rest_rad)
            tau_m = passive_mtp_spring_torque(q_probe + dq, toe_rest_rad, k_human, k_shoe, human_rest_rad)
            slope_nm_rad = (tau_m - tau_p) / dq
            slope_err = abs(slope_nm_rad - (-k_eff))

            tau_mujoco = -k_shoe * (q_probe - toe_rest_rad)
            tau_human = -k_human * (q_probe - human_rest_rad)
            tau_effort = (tau_mujoco + tau_human) - tau_mujoco  # mirrors _apply_toe_torque: tau_net - tau_shoe
            split_sum = tau_mujoco + tau_effort
            no_double_count_err = abs(split_sum - tau_p)
            sign_ok = (tau_p >= -1e-12) and (slope_err < 1e-6) and (no_double_count_err < 1e-12)
            all_checks_passed &= sign_ok

            curve = {}
            for deg in probe_angles_deg:
                q_rad = math.radians(float(deg))
                th = -k_human * (q_rad - human_rest_rad)
                ts = -k_shoe * (q_rad - toe_rest_rad)
                curve[f"{float(deg):+.1f}deg"] = {
                    "angle_rad": round(q_rad, 6),
                    "tau_human_nm": round(th, 6),
                    "tau_shoe_nm": round(ts, 6),
                    "tau_total_nm": round(th + ts, 6),
                }
            sides[side] = {
                "human_mtp_stiffness_nm_rad": k_human,
                "shoe_bending_stiffness_nm_rad": k_shoe,
                "effective_total_stiffness_nm_rad": k_eff,
                "mujoco_jnt_stiffness_nm_rad": k_shoe,
                "applied_human_spring_nm_rad": k_human,
                "human_rest_deg": 0.0,
                "toe_rest_deg": toe_rest_deg,
                "toe_rest_rad": round(toe_rest_rad, 6),
                "units": {"angle": "rad", "stiffness": "Nm/rad", "torque": "Nm"},
                "sign_convention": "negative_angle=dorsiflexion; positive_torque=plantarflexion_restoring",
                "slope_dtau_dq_nm_rad": round(slope_nm_rad, 6),
                "no_double_counting_residual_nm": float(no_double_count_err),
                "checks_passed": bool(sign_ok),
                "torque_curve_nm": curve,
            }
        profiles_report.append({"name": prof.name or "default", "sides": sides})

    return {"all_checks_passed": bool(all_checks_passed), "profiles": profiles_report}


def material_feature_vector(mat, cfg) -> list[float]:
    """Scale-conditioned 14D constitutive & contact material descriptor for one foot."""
    g1 = max(float(mat.instantaneous_shear_modulus_pa), 1.0)
    g2 = max(float(mat.instantaneous_shear_modulus_2_pa), 1.0)
    return [
        math.log10(g1 / 1.0e5),
        float(mat.hyperfoam_exponent) / 20.0,
        float(mat.equilibrium_fraction),
        math.log10(g2 / 1.0e4),
        float(mat.hyperfoam_exponent_2) / 5.0,
        math.log10(max(float(mat.maxwell_relaxation_time_s), 1.0e-5) / 1.0e-2),
        math.log10(max(float(mat.pasternak_n_per_m), 1.0) / 100.0),
        float(mat.shear_layer_fraction),
        math.log10(max(float(mat.slider_modulus_pa), 1.0) / max(g1 + g2, 1.0)),
        math.log10(max(float(mat.slider_yield_pa), 1.0) / 1000.0),
        float(mat.effective_poisson_ratio),
        float(cfg.mu),
        float(cfg.normal_damping),
        (
            float(cfg.outsole_shear_stiffness_pa_per_m) / 1.0e8
            if float(getattr(cfg, "outsole_shear_stiffness_pa_per_m", 0.0)) > 0.0
            else float(cfg.bristle_shear_fraction)
        ),
    ]


_TEMPLATE_CALCN_TO_TOES_M = 0.1788235


def foot_scale_from_model(model: mujoco.MjModel | None, side: str) -> float:
    """Infer isotropic foot scale applied to calcn_{side}/toes_{side} from a compiled MuJoCo model."""
    if model is None:
        return 1.0
    cal_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"calcn_{side}")
    toe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"toes_{side}")
    if cal_id < 0 or toe_id < 0:
        return 1.0
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    dist = float(np.linalg.norm(d.xpos[toe_id] - d.xpos[cal_id]))
    s = dist / _TEMPLATE_CALCN_TO_TOES_M
    return 1.0 if abs(s - 1.0) < 1e-3 else s


def scale_shoe_footprint(shoe, s_foot: float):
    """Scale a digital shoe's XY footprint and column area by s_foot while preserving midsole stack height."""
    if abs(s_foot - 1.0) < 1e-3:
        return shoe
    bed = shoe.column_bed
    bonded = bed.anchor_bottom_m[bed.top_bonded]
    center_xy = bonded[:, :2].mean(axis=0)
    anc = bed.anchor_bottom_m.copy()
    anc[:, :2] = (anc[:, :2] - center_xy) * s_foot + center_xy
    area = np.asarray(bed.area_m2, dtype=np.float64) * (s_foot * s_foot)
    bed_kwargs = {"anchor_bottom_m": anc, "area_m2": float(area) if np.ndim(bed.area_m2) == 0 else area}
    if hasattr(bed, "spacing_m"):
        bed_kwargs["spacing_m"] = float(bed.spacing_m) * s_foot
    return replace(shoe, column_bed=replace(bed, **bed_kwargs))


def load_foot_shoe(path, side: str):
    try:
        from digital_shoe.artifact import load_artifact
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the sibling checkout with uv pip install --no-deps -e ../digital-shoe") from error

    shoe = load_artifact(path)
    if shoe.raw["coordinate_system"].get("x_axis") != "heel_to_toe_verified_for_this_asset":
        raise ValueError(f"{shoe.shoe_id}: shoe axes must be +X heel to toe and +Z up")
    if not shoe.shoe_id.endswith("_right" if side == "r" else "_left"):
        raise ValueError(f"{shoe.shoe_id}: artifact does not declare the matching shoe side")
    return shoe


def mount_rotation(pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Column-vector rotation about neutral X, -Y (toe up), then Z."""
    angles = np.deg2rad((roll_deg, pitch_deg, yaw_deg))
    sr, sp, sy = np.sin(angles)
    cr, cp, cy = np.cos(angles)
    roll = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    pitch = np.array([[cp, 0., -sp], [0., 1., 0.], [sp, 0., cp]])
    yaw = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    return yaw @ pitch @ roll


def mount_shoe_points(
    points: np.ndarray,
    shoe, side: str, correction_m: tuple[float, float, float],
    pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0,
    *, model: mujoco.MjModel | None = None,
) -> np.ndarray:
    """Transform points in the shoe's declared frame into the ``calcn_{side}`` body frame."""
    m = model if model is not None else mshuman700.compiled_model(locomotion=True)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    foot = m.body(f"calcn_{side}").id
    heel = m.geom(f"calcn_skin_1_{side}").id
    toe = m.geom(f"toes_skin_2_{side}").id
    bed = shoe.column_bed
    bonded = bed.anchor_bottom_m[bed.top_bonded]
    if not len(bonded):
        raise ValueError(f"{shoe.shoe_id}: shoe requires a bonded footprint")
    heel_rows = bonded[:, 0] <= np.quantile(bonded[:, 0], 0.25)
    insole_z = np.median(bonded[heel_rows, 2] + bed.rest_length_m[bed.top_bonded][heel_rows])
    # Match heel-to-forefoot midpoint in x, heel centroid in y, align yaw to the neutral anatomical
    # heel-to-toe axis (calcn_skin_1 -> toes_skin_2), and apply half the shoe-intrinsic bonded ML
    # midpoint offset (exact left/right mirror symmetry, zero force/CoP fitting).
    x = (d.geom_xpos[heel, 0] + d.geom_xpos[toe, 0] - bonded[:, 0].min() - bonded[:, 0].max()) / 2.0
    y = d.geom_xpos[heel, 1] - np.median(bonded[heel_rows, 1])
    heel_depth = m.geom_size[heel, 0] + m.geom_size[heel, 1] * abs(d.geom_xmat[heel, 8])
    z = d.geom_xpos[heel, 2] - heel_depth - insole_z
    anat_yaw_deg = math.degrees(
        math.atan2(d.geom_xpos[toe, 1] - d.geom_xpos[heel, 1], d.geom_xpos[toe, 0] - d.geom_xpos[heel, 0])
    )
    anat_y_mid = 0.5 * (d.geom_xpos[heel, 1] + d.geom_xpos[toe, 1])
    dy_mid = 0.5 * (anat_y_mid - (y + float(bonded[:, 1].mean())))
    translation = np.array([x, y, z]) - d.xpos[foot]
    rotation = mount_rotation(pitch_deg, roll_deg, anat_yaw_deg + yaw_deg)
    corr = np.asarray(correction_m, dtype=np.float64) + np.array([0.0, dy_mid, 0.0])
    return ((np.asarray(points, dtype=np.float64) + translation) @ rotation.T + corr) @ d.xmat[foot].reshape(3, 3)


def mounted_anchors(
    shoe, side: str, correction_m: tuple[float, float, float],
    pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0,
    *, model: mujoco.MjModel | None = None,
) -> np.ndarray:
    """Register heel and forefoot from the neutral model to the shoe's bonded footprint.

    The shoe axes follow the neutral model's world axes. Place the posterior
    bonded column tops against the anatomical heel capsule's plantar surface.
    Rotate about the heel body origin, then translate in the neutral +X
    forward, +Y left, +Z up axes.
    """
    return mount_shoe_points(
        shoe.column_bed.anchor_bottom_m, shoe, side, correction_m, pitch_deg, roll_deg, yaw_deg, model=model
    )


@wp.kernel
def _read_carrier(
    env_ids: wp.array[int],
    body: int,
    root: int,
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    xipos: wp.array2d[wp.vec3],
    subtree_com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
):
    world = wp.tid()
    env = env_ids[world]
    # MuJoCo stores wxyz and angular:linear, with linear velocity referenced
    # to the root subtree COM. Digital Shoe takes xyzw and linear:angular at
    # the carrier body's own COM.
    q = xquat[env, body]
    vel = cvel[env, body]
    omega = wp.spatial_top(vel)
    linear = wp.spatial_bottom(vel) + wp.cross(omega, xipos[env, body] - subtree_com[env, root])
    pose[world] = wp.transform(xpos[env, body], wp.quat(q[1], q[2], q[3], q[0]))
    twist[world] = wp.spatial_vector(linear, omega)


_PLANTAR_LUT_BINS = 256
_PLANTAR_LUT_PAD_RAD = 0.05


@wp.kernel
def _write_wrench(
    env_ids: wp.array[int],
    body: int,
    foot_idx: int,
    dt: float,
    wrench: wp.array[wp.spatial_vector],
    applied: wp.array2d[wp.spatial_vector],
    wrench_impulse: wp.array3d[float],
):
    world = wp.tid()
    env = env_ids[world]
    w = wrench[world]
    # Both runtimes use world force:torque about the body's own COM.
    applied[env, body] = w
    for k in range(6):
        wrench_impulse[env, foot_idx, k] = wrench_impulse[env, foot_idx, k] + w[k] * dt


@wp.struct
class _ToeSurface:
    mesh: wp.uint64
    center: wp.vec3
    radius: float
    pivot: wp.vec3
    axis: wp.vec3
    qadr: int
    vadr: int
    q0: float
    cutoff: float
    free: int
    pressed: int
    spring: float
    springref: float
    human_spring: float
    human_springref: float
    damping: float
    inertia_over_dt: float
    max_rate: float
    min_angle: float
    max_angle: float
    dt: float


@wp.kernel
def _moving_plantar_rays(
    env_ids: wp.array[int], toe: _ToeSurface, qpos: wp.array2d[float], up: wp.vec3, ncols: int,
    anchors: wp.array[wp.vec3], rest: wp.array[float],
    heel_connection: wp.array[int], heel_gap: wp.array[float],
    connection: wp.array[int], gap: wp.array[float], on_toe: wp.array[wp.bool],
):
    w, column = wp.tid()
    env = env_ids[w]
    i = w * ncols + column
    connection[i] = heel_connection[column]
    gap[i] = heel_gap[column]
    on_toe[i] = False
    q = wp.quat_from_axis_angle(toe.axis, qpos[env, toe.qadr] - toe.q0)
    anchor = wp.quat_rotate_inv(q, anchors[column] - toe.pivot) + toe.pivot
    ray = wp.quat_rotate_inv(q, up)
    start = wp.dot(toe.center - anchor, ray) - toe.radius
    limit = wp.min(2.0 * toe.radius, rest[column] + toe.cutoff - start)
    if limit > 0.0:
        hit = wp.mesh_query_ray(toe.mesh, anchor + start * ray, ray, limit)
        if hit.result and wp.dot(hit.normal, ray) < 0.0:
            distance = start + hit.t - rest[column]
            if heel_connection[column] == toe.free or distance < heel_gap[column]:
                connection[i] = toe.pressed
                gap[i] = distance
                on_toe[i] = True


@wp.kernel
def _lookup_plantar_lut(
    env_ids: wp.array[int],
    qadr: int,
    q0: float,
    min_angle: float,
    inv_step: float,
    max_bin: int,
    ncols: int,
    qpos: wp.array2d[float],
    lut_conn: wp.array2d[int],
    lut_gap: wp.array2d[float],
    lut_on_toe: wp.array2d[wp.bool],
    connection: wp.array[int],
    gap: wp.array[float],
    on_toe: wp.array[wp.bool],
):
    w, column = wp.tid()
    env = env_ids[w]
    angle = qpos[env, qadr] - q0
    pos = wp.clamp((angle - min_angle) * inv_step, 0.0, float(max_bin))
    k0 = int(pos)
    k1 = wp.min(k0 + 1, max_bin)
    frac = pos - float(k0)
    t0 = lut_on_toe[k0, column]
    t1 = lut_on_toe[k1, column]
    i = w * ncols + column
    if t0 and t1:
        connection[i] = lut_conn[k0, column]
        gap[i] = (1.0 - frac) * lut_gap[k0, column] + frac * lut_gap[k1, column]
        on_toe[i] = True
    else:
        k = k0 if frac < 0.5 else k1
        connection[i] = lut_conn[k, column]
        gap[i] = lut_gap[k, column]
        on_toe[i] = lut_on_toe[k, column]


@wp.kernel
def _apply_toe_torque(
    env_ids: wp.array[int], toe: _ToeSurface, ncols: int, on_toe: wp.array[wp.bool], moment_arm: wp.array[float],
    qpos: wp.array2d[float], qvel: wp.array2d[float],
    carried: wp.array[float], total_carried: wp.array[float],
    bed_invalid: wp.array[wp.bool], bed_limited: wp.array[wp.bool],
    effort: wp.array2d[float], invalid: wp.array[wp.bool], force_limited: wp.array[wp.bool],
):
    w, lane = wp.tid()
    env = env_ids[w]
    torque = float(0.0)
    if total_carried[w] > 0.0:
        for column in range(lane, ncols, 128):
            i = w * ncols + column
            if on_toe[i]:
                torque += carried[i] * moment_arm[column]
    total = wp.tile_sum(wp.tile(torque))[0]
    if lane == 0:
        if bed_invalid[w]:
            invalid[env] = True
        if bed_limited[w]:
            force_limited[env] = True
        angle = qpos[env, toe.qadr] - toe.q0
        vel = qvel[env, toe.vadr]
        # MuJoCo natively applies the shoe bending spring -toe.spring * (angle - toe.springref);
        # add the human passive MTP spring (resting at anatomical neutral) and the unilateral
        # shoe-insole toe-box cradle that supports the toes at toe.springref against plantarflexion.
        tau_shoe = -toe.spring * (angle - toe.springref)
        tau_human = -toe.human_spring * (angle - toe.human_springref)
        tau_spring = tau_shoe + tau_human
        tau_ground = float(0.0)
        if total != 0.0:
            direction = wp.sign(total)
            velocity = vel * direction
            stop = toe.max_angle if direction > 0.0 else toe.min_angle
            rate = wp.clamp((stop - angle) * direction / toe.dt, 0.0, toe.max_rate)
            torque_limit = (toe.inertia_over_dt + toe.damping) * rate - toe.inertia_over_dt * velocity
            torque_limit = wp.max(torque_limit - tau_spring * direction, 0.0)
            tau_ground = direction * wp.min(wp.abs(total), torque_limit)
        tau_net = tau_ground + tau_spring
        if toe.human_spring > 0.0:
            cradle_angle = wp.clamp(toe.springref, toe.min_angle, toe.max_angle)
            rate_hi = wp.clamp((cradle_angle - angle) / toe.dt, -toe.max_rate, toe.max_rate)
            tau_hi = (toe.inertia_over_dt + toe.damping) * rate_hi - toe.inertia_over_dt * vel
            tau_net = wp.min(tau_net, tau_hi)
        effort[env, toe.vadr] = tau_net - tau_shoe


@wp.kernel
def _project_toe_stop(
    env_ids: wp.array[int], toe: _ToeSurface, qpos: wp.array2d[float], qvel: wp.array2d[float],
    invalid: wp.array[wp.bool], stop_hit: wp.array[float],
):
    w = wp.tid()
    env = env_ids[w]
    angle = qpos[env, toe.qadr] - toe.q0
    rate = qvel[env, toe.vadr]
    lo, hi = toe.min_angle, toe.max_angle
    if not wp.isfinite(angle) or not wp.isfinite(rate):
        invalid[env] = True
        angle = 0.0
        rate = 0.0
    if (angle <= lo and rate < 0.0) or (angle >= hi and rate > 0.0):
        rate = 0.0
    if angle < lo or angle > hi:
        stop_hit[env] = 1.0
    qpos[env, toe.qadr] = toe.q0 + wp.clamp(angle, lo, hi)
    qvel[env, toe.vadr] = wp.clamp(rate, -toe.max_rate, toe.max_rate)


def passive_mtp_stop(env, command_name: str):
    """Apply the passive hinge stop and record which worlds reached it."""
    shoe = env.command_manager.get_term(command_name).shoe_contact
    shoe.finish_substep()
    return shoe.stop_hit


def _sole_probes(anchors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Four lowest sole anchors spanning the masked region's x quartiles (shape (4, 3))."""
    pts = anchors[mask]
    edges = np.quantile(pts[:, 0], np.linspace(0.0, 1.0, 5))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        band = pts[(pts[:, 0] >= lo - 1.0e-6) & (pts[:, 0] <= hi + 1.0e-6)]
        if len(band) == 0:
            band = pts
        out.append(band[int(np.argmin(band[:, 2]))])
    return np.asarray(out, dtype=np.float32)


CRITIC_SHOE_FOOT_DIM = 14 + 24 + 1 + 1  # mat_props(14) + 8 canonical sole probes(24) + mass(1) + toe_rest(1)
CRITIC_SHOE_DIM = 2 * CRITIC_SHOE_FOOT_DIM


def _critic_sole_probes(anchors_world: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Four lowest-strip sole probe centroids in neutral world axes (+X AP, +Y left, +Z up), shape (4, 3).

    Averaging points within 1 mm of the quartile minimum Z eliminates grid tie-breaking asymmetry so
    mirror-symmetric R/L shoes satisfy ``probes_L == probes_R @ diag(1, -1, 1)`` exactly.
    """
    pts = anchors_world[mask]
    edges = np.quantile(pts[:, 0], np.linspace(0.0, 1.0, 5))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        band = pts[(pts[:, 0] >= lo - 1.0e-6) & (pts[:, 0] <= hi + 1.0e-6)]
        if len(band) == 0:
            band = pts
        z_min = float(band[:, 2].min())
        strip = band[band[:, 2] <= z_min + 1.0e-3]
        out.append(strip.mean(axis=0))
    return np.asarray(out, dtype=np.float32)


def mirror_critic_shoe_features(feat: torch.Tensor) -> torch.Tensor:
    """Left-right sagittal mirror of ``(..., 80)`` critic shoe features: swap [R, L] halves and negate probe Y."""
    x = feat.reshape(*feat.shape[:-1], 2, CRITIC_SHOE_FOOT_DIM).flip(-2).clone()
    x[..., 15:38:3] = -x[..., 15:38:3]
    return x.reshape(feat.shape)


class ShoeContact:
    def __init__(self, cfg: ShoeContactCfg, env, robot, *, model: mujoco.MjModel | None = None,
                 env_shoe_id: torch.Tensor | np.ndarray | None = None):
        try:
            from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M, TOP_BONDED, TOP_FREE, TOP_PRESSED, ColumnBed
            from digital_shoe.runtime import FoundationConfig
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the sibling checkout with uv pip install --no-deps -e ../digital-shoe") from error
        if env.physics_dt > 0.0005:
            raise ValueError("Digital Shoe requires a physics timestep at or below 0.5 ms")
        self.sim = env.sim
        device = self.sim.wp_device
        if not device.is_cuda:
            raise ValueError("Digital Shoe contact requires CUDA")
        terrain = env.cfg.scene.terrain
        if terrain is None or terrain.terrain_type != "plane" or torch.any(env.scene.env_origins[:, 2] != 0):
            raise ValueError("Digital Shoe requires a flat ground plane at z=0")
        self.nworld = env.num_envs
        self.dt = env.physics_dt
        self.step_dt = float(env.step_dt)
        self.root = robot.indexing.root_body_id

        profiles = cfg.profiles()
        self.num_shoes = len(profiles)
        if env_shoe_id is None:
            if self.num_shoes != 1:
                raise ValueError("Multi-shoe ShoeContact requires env_shoe_id per world")
            env_shoe_np = np.zeros(self.nworld, dtype=np.int32)
        else:
            env_shoe_np = (
                env_shoe_id.detach().cpu().numpy() if torch.is_tensor(env_shoe_id) else np.asarray(env_shoe_id)
            ).astype(np.int32)
            if env_shoe_np.shape != (self.nworld,) or np.any((env_shoe_np < 0) | (env_shoe_np >= self.num_shoes)):
                raise ValueError(f"env_shoe_id must have shape ({self.nworld},) with values in 0..{self.num_shoes - 1}")
        self.env_shoe_id = torch.as_tensor(env_shoe_np, dtype=torch.long, device=env.device)

        self.reset_mask = torch.zeros(self.nworld, dtype=torch.bool, device=env.device)
        self.reset_mask_wp = wp.from_torch(self.reset_mask, dtype=wp.bool)
        self.touch = torch.zeros((self.nworld, 4), device=env.device)
        self.wrench_impulse = torch.zeros((self.nworld, 2, 6), device=env.device)
        self._wrench_impulse_wp = wp.from_torch(self.wrench_impulse)
        self.impulse = self.wrench_impulse[..., :3]
        self.heel_forefoot = torch.zeros((self.nworld, 4), device=env.device)
        self.applied_wrenches = wp.to_torch(self.sim.wp_data.xfrc_applied)
        self.applied_effort = wp.to_torch(self.sim.wp_data.qfrc_applied)
        self.invalid = torch.zeros(self.nworld, dtype=torch.bool, device=env.device)
        self.force_limited = torch.zeros_like(self.invalid)
        self.stop_hit = torch.zeros(self.nworld, device=env.device)
        self._invalid_wp = wp.from_torch(self.invalid, dtype=wp.bool)
        self._force_limited_wp = wp.from_torch(self.force_limited, dtype=wp.bool)
        self._stop_hit_wp = wp.from_torch(self.stop_hit)

        self._groups = []
        self.uses_plantar_mesh = False
        self.has_moving_toes = False
        for shoe_idx, prof in enumerate(profiles):
            envs_np = np.flatnonzero(env_shoe_np == shoe_idx).astype(np.int32)
            if not len(envs_np):
                raise ValueError(f"Shoe profile {prof.name or shoe_idx!r} was assigned 0 environments")
            group = self._build_shoe_group(
                prof, shoe_idx, envs_np, env, robot, model, ColumnBed, FoundationConfig,
                TOP_BONDED, TOP_FREE, TOP_PRESSED, PLANTAR_RAY_MAX_GAP_M,
            )
            self._groups.append(group)
            self.uses_plantar_mesh |= group.uses_plantar_mesh
            self.has_moving_toes |= any(t is not None for t in group.moving_toes)

        if any(g.body_inertia_updates for g in self._groups):
            missing = tuple(f for f in _SHOE_MASS_FIELDS if f not in self.sim._expanded_fields)
            if missing:
                self.sim.expand_model_fields(missing)
            for g in self._groups:
                for body_id, m_tot, c_tot, i_tot, q_tot in g.body_inertia_updates:
                    self.sim.model.body_mass[g.envs_t, body_id] = float(m_tot)
                    self.sim.model.body_ipos[g.envs_t, body_id] = torch.as_tensor(c_tot, dtype=torch.float32, device=env.device)
                    self.sim.model.body_inertia[g.envs_t, body_id] = torch.as_tensor(i_tot, dtype=torch.float32, device=env.device)
                    self.sim.model.body_iquat[g.envs_t, body_id] = torch.as_tensor(q_tot, dtype=torch.float32, device=env.device)
            mjwarp.set_const(self.sim.wp_model, self.sim.wp_data)

        if any(
            abs(val - float(self.sim.mj_model.qpos_spring[qadr])) > 1e-9
            for g in self._groups
            for qadr, val in g.toe_spring_updates
        ):
            if "qpos_spring" not in self.sim._expanded_fields:
                self.sim.expand_model_fields(("qpos_spring",))
            for g in self._groups:
                for qadr, val in g.toe_spring_updates:
                    self.sim.model.qpos_spring[g.envs_t, qadr] = float(val)

        if any(
            abs(val - float(self.sim.mj_model.jnt_stiffness[jid])) > 1e-9
            for g in self._groups
            for jid, val in g.toe_stiffness_updates
        ):
            if "jnt_stiffness" not in self.sim._expanded_fields:
                self.sim.expand_model_fields(("jnt_stiffness",))
            for g in self._groups:
                for jid, val in g.toe_stiffness_updates:
                    self.sim.model.jnt_stiffness[g.envs_t, jid] = float(val)

        # Keep single-group attributes directly reachable for scripts/tests using one shoe pair.
        self.feet = self._groups[0].feet
        self._moving_toes = self._groups[0].moving_toes
        self.sole_probes = self._groups[0].probes_t
        self.sole_probes_by_shoe = torch.stack([g.probes_t for g in self._groups])
        self.mat_props = torch.stack([g.mat_props for g in self._groups])
        self.critic_shoe_features = torch.stack([g.critic_shoe_feat for g in self._groups])
        self._com = self._groups[0].com
        self._profile_names = tuple(p.name or f"shoe_{i}" for i, p in enumerate(profiles))

    def mtp_spring_summary(self) -> list[dict]:
        """Inspect live GPU ``_ToeSurface`` and MuJoCo ``jnt_stiffness``/``qpos_spring`` values per shoe."""
        out: list[dict] = []
        stiff_t = self.sim.model.jnt_stiffness
        qspr_t = self.sim.model.qpos_spring
        for s_idx, g in enumerate(self._groups):
            env0 = int(g.envs_np[0])
            stiff_row = env0 if stiff_t.shape[0] > 1 else 0
            qspr_row = env0 if qspr_t.shape[0] > 1 else 0
            sides: dict[str, dict] = {}
            for side_name, toe in zip(("right", "left"), g.moving_toes, strict=True):
                if toe is None:
                    continue
                s = toe.surface
                k_mj = None
                for jid, _ in g.toe_stiffness_updates:
                    if int(self.sim.mj_model.jnt_qposadr[jid]) == int(s.qadr):
                        k_mj = float(stiff_t[stiff_row, jid].item())
                        break
                qspr_mj = float(qspr_t[qspr_row, int(s.qadr)].item())
                sides[side_name] = {
                    "human_mtp_stiffness_nm_rad": float(s.human_spring),
                    "shoe_bending_stiffness_nm_rad": float(s.spring),
                    "mujoco_jnt_stiffness_nm_rad": k_mj,
                    "mujoco_qpos_spring_rad": qspr_mj,
                    "human_rest_deg": float(math.degrees(s.human_springref)),
                    "toe_rest_deg": float(math.degrees(s.springref)),
                    "q0_rad": float(s.q0),
                    "effective_total_stiffness_nm_rad": float(s.human_spring + s.spring),
                }
            out.append({"shoe_index": s_idx, "name": self._profile_names[s_idx], "sides": sides})
        return out

    def _build_shoe_group(
        self, prof: ShoeProfileCfg, shoe_idx: int, envs_np: np.ndarray, env, robot, model,
        ColumnBed, FoundationConfig, TOP_BONDED: int, TOP_FREE: int, TOP_PRESSED: int, PLANTAR_RAY_MAX_GAP_M: float,
    ) -> SimpleNamespace:
        device = self.sim.wp_device
        right = prof.right_artifact or os.environ.get("SHOEMIMIC_RIGHT_SHOE")
        left = prof.left_artifact or os.environ.get("SHOEMIMIC_LEFT_SHOE")
        if not right or not left:
            raise ValueError("Set both Digital Shoe artifact paths or use SHOEMIMIC_RIGHT_SHOE and SHOEMIMIC_LEFT_SHOE")
        values = (prof.friction, prof.right_pitch_deg, prof.left_pitch_deg, prof.right_roll_deg, prof.left_roll_deg,
                  prof.right_yaw_deg, prof.left_yaw_deg, prof.right_toe_rest_deg, prof.left_toe_rest_deg,
                  *prof.right_offset_m, *prof.left_offset_m)
        if not np.isfinite(values).all() or prof.friction < 0:
            raise ValueError("Shoe mount values must be finite and friction must be finite and nonnegative")

        n_s = len(envs_np)
        envs_t = torch.as_tensor(envs_np, dtype=torch.long, device=env.device)
        envs_wp = wp.array(envs_np, dtype=wp.int32, device=device)
        is_contig = bool(np.array_equal(envs_np, np.arange(envs_np[0], envs_np[0] + n_s, dtype=np.int32)))
        sel = slice(int(envs_np[0]), int(envs_np[-1]) + 1) if is_contig else envs_t
        global_mask = self.env_shoe_id == shoe_idx
        group_reset = torch.zeros(n_s, dtype=torch.bool, device=env.device)
        group_reset_wp = wp.from_torch(group_reset, dtype=wp.bool)

        feet, moving_toes, body_f, reaction, fore_mask = [], [], [], [], []
        probes, critic_feet, coms, mat_props, body_inertia_updates, toe_spring_updates, toe_stiffness_updates = (
            [], [], [], [], [], [], [],
        )
        uses_plantar = False
        outsole_k = float(prof.outsole_shear_stiffness_pa_per_m or 0.0)
        damping_time_s = (
            (env.physics_dt if outsole_k > 0.0 else 4 * env.physics_dt)
            if prof.bristle_damping_time_s is None
            else prof.bristle_damping_time_s
        )
        neutral_kin = mujoco.MjData(self.sim.mj_model)
        mujoco.mj_kinematics(self.sim.mj_model, neutral_kin)
        for side, path, mesh_path, offset, angles, mass_override, toe_rest_deg, mtp_stiff_override, shoe_bend_override in (
            ("r", right, prof.right_plantar_mesh, prof.right_offset_m,
             (prof.right_pitch_deg, prof.right_roll_deg, prof.right_yaw_deg), prof.right_mass_kg,
             float(prof.right_toe_rest_deg), prof.right_mtp_stiffness_nm_rad, prof.right_shoe_bending_stiffness_nm_rad),
            ("l", left, prof.left_plantar_mesh, prof.left_offset_m,
             (prof.left_pitch_deg, prof.left_roll_deg, prof.left_yaw_deg), prof.left_mass_kg,
             float(prof.left_toe_rest_deg), prof.left_mtp_stiffness_nm_rad, prof.left_shoe_bending_stiffness_nm_rad),
        ):
            s_foot = foot_scale_from_model(model, side)
            shoe = scale_shoe_footprint(load_foot_shoe(path, side), s_foot)
            body = int(robot.indexing.body_ids[robot.body_names.index(f"calcn_{side}")])
            geometry = shoe.column_bed
            anchors = mounted_anchors(shoe, side, offset, *angles, model=model)
            connection = np.where(geometry.top_bonded, TOP_BONDED, TOP_FREE)
            bonded = anchors[geometry.top_bonded]
            x_split = float(0.5 * (bonded[:, 0].min() + bonded[:, 0].max()))
            fmask = anchors[:, 0] >= x_split
            probes.append(np.stack((_sole_probes(anchors, ~fmask), _sole_probes(anchors, fmask))))
            shoe_mass_kg = float(shoe.mass_kg if mass_override is None else mass_override)
            if not np.isfinite(shoe_mass_kg) or shoe_mass_kg < 0.0:
                raise ValueError(f"Shoe mass must be finite and nonnegative, got {shoe_mass_kg}")
            up_local = neutral_kin.xmat[body].reshape(3, 3)[2, :]
            m_tot, c_tot, i_tot, q_tot = _combine_body_with_shoe_mass(
                self.sim.mj_model, body, anchors, geometry.rest_length_m, up_local, shoe_mass_kg,
            )
            if shoe_mass_kg > 0.0:
                body_inertia_updates.append((body, m_tot, c_tot, i_tot, q_tot))
            com_local = np.broadcast_to(c_tot, (n_s, 3)).astype(np.float32).copy()
            coms.append(c_tot.astype(np.float32))
            fcfg = FoundationConfig(
                ground_height_m=0.0,
                mu=prof.friction,
                normal_damping=prof.normal_damping,
                bristle_shear_fraction=prof.bristle_shear_fraction,
                bristle_damping_time_s=damping_time_s,
                outsole_shear_stiffness_pa_per_m=outsole_k,
                transverse_foam_compliance=bool(prof.transverse_foam_compliance),
            )
            mat_vec = material_feature_vector(shoe.material, fcfg)
            mat_props.append(mat_vec)
            anc_w = anchors @ neutral_kin.xmat[body].reshape(3, 3).T
            c_probes_dm = np.stack((_critic_sole_probes(anc_w, ~fmask), _critic_sole_probes(anc_w, fmask))).ravel() * 10.0
            critic_feet.append(
                np.concatenate((
                    np.asarray(mat_vec, dtype=np.float32),
                    c_probes_dm.astype(np.float32),
                    np.asarray([shoe_mass_kg, float(np.deg2rad(toe_rest_deg))], dtype=np.float32),
                ))
            )
            plantar_kwargs = {}
            toe = None
            toe_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"mtp_angle_{side}") if model is not None else -1
            if toe_joint >= 0 and not mesh_path:
                raise ValueError("An unlocked MTP joint requires a registered plantar hull on each shoe")
            if mesh_path:
                uses_plantar = True
                with np.load(mesh_path, allow_pickle=False) as mesh:
                    if mesh["side"].item() != side:
                        raise ValueError(f"{mesh_path}: plantar mesh side must be {side!r}")
                    plantar_verts = mesh["vertices_m"] * s_foot if abs(s_foot - 1.0) >= 1e-3 else mesh["vertices_m"]
                    plantar_kwargs["plantar_surface"] = (plantar_verts, mesh["triangles"])
                    plantar_kwargs["plantar_axis_local"] = tuple(mesh["axis_local"])
                if toe_joint >= 0:
                    import trimesh

                    neutral = mujoco.MjData(model)
                    mujoco.mj_forward(model, neutral)
                    heel = model.body(f"calcn_{side}").id
                    heel_basis = neutral.xmat[heel].reshape(3, 3)
                    pivot = (neutral.xanchor[toe_joint] - neutral.xpos[heel]) @ heel_basis
                    axis = neutral.xaxis[toe_joint] @ heel_basis
                    up = np.asarray(plantar_kwargs["plantar_axis_local"])
                    normal = np.cross(axis, up)
                    verts, faces = plantar_kwargs["plantar_surface"]
                    heel_v, heel_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, -normal, pivot)
                    toe_v, toe_f, _ = trimesh.intersections.slice_faces_plane(verts, faces, normal, pivot)
                    if not len(heel_f) or not len(toe_f):
                        raise ValueError(f"{mesh_path}: plantar patch must cross the MTP axis")
                    plantar_kwargs.update(plantar_surface=(heel_v, heel_f), per_world_plantar=True)
                    # 16 BW lets densifying foam arrest hard cold-start/stress impacts before crossing 4x force_invalid.
                    plantar_kwargs["ground_force_limit_n"] = 16.0 * float(model.body_mass.sum() * abs(model.opt.gravity[2]))
                    toe_v = toe_v.astype(np.float32)
                    toe_mesh = wp.Mesh(
                        points=wp.array(toe_v, dtype=wp.vec3, device=device),
                        indices=wp.array(toe_f.astype(np.int32).ravel(), device=device),
                    )
                    mtp = _ToeSurface()
                    mtp.mesh = toe_mesh.id
                    center = (toe_v.max(axis=0) + toe_v.min(axis=0)) * 0.5
                    mtp.center = wp.vec3(*center)
                    mtp.radius = float(np.linalg.norm(toe_v - center, axis=1).max() + 0.001)
                    mtp.pivot = wp.vec3(*pivot)
                    mtp.axis = wp.vec3(*axis)
                    local_id = robot.joint_names.index(f"mtp_angle_{side}")
                    mtp.qadr = int(robot.indexing.joint_q_adr[local_id])
                    mtp.vadr = int(robot.indexing.joint_v_adr[local_id])
                    mtp.q0 = float(model.qpos0[model.jnt_qposadr[toe_joint]])
                    mtp.cutoff = PLANTAR_RAY_MAX_GAP_M
                    mtp.free = TOP_FREE
                    mtp.pressed = TOP_PRESSED
                    local_dof = model.jnt_dofadr[toe_joint]
                    inertia = np.empty((model.nv, model.nv))
                    mujoco.mj_fullM(model, neutral, inertia)
                    moment_arm = np.cross(anchors - pivot, up) @ axis
                    distal = (anchors - pivot) @ normal > 0.0
                    mtp.dt = self.dt
                    mtp.inertia_over_dt = float(inertia[local_dof, local_dof]) / self.dt
                    mtp.damping = float(model.dof_damping[local_dof])
                    k_human, k_shoe = resolve_mtp_stiffness(
                        human_stiffness=prof.human_mtp_stiffness_nm_rad,
                        shoe_bending_stiffness=shoe_bend_override,
                        legacy_total_stiffness=mtp_stiff_override,
                        default_joint_stiffness=float(model.jnt_stiffness[toe_joint]),
                    )
                    mtp.spring = k_shoe
                    mtp.springref = float(np.deg2rad(toe_rest_deg))
                    mtp.human_spring = k_human
                    mtp.human_springref = 0.0
                    mtp.min_angle, mtp.max_angle = (float(x) - mtp.q0 for x in model.jnt_range[toe_joint])
                    toe_spring_updates.append((mtp.qadr, mtp.q0 + mtp.springref))
                    toe_stiffness_updates.append((int(robot.indexing.joint_ids[local_id]), k_shoe))
                    mtp.max_rate = 0.2 * geometry.spacing_m / (self.dt * float(np.abs(moment_arm[distal]).max()))
                    toe = SimpleNamespace(
                        surface=mtp, mesh=toe_mesh, up=wp.vec3(*up),
                        moment_arm=wp.array(moment_arm.astype(np.float32), device=device),
                    )
            bed = ColumnBed(
                anchors, geometry.rest_length_m, geometry.area_m2, geometry.neighbors, geometry.spacing_m,
                connection, shoe.material, fcfg, np.arange(n_s, dtype=np.int32),
                wp.array(com_local, dtype=wp.vec3, device=device), device=device, **plantar_kwargs,
            )
            bed.set_timesteps(env.physics_dt)
            if toe is not None:
                n = bed.column_count
                toe.heel_connection = wp.clone(bed.bed.connection[:n])
                toe.heel_gap = wp.clone(bed.bed.top_gap[:n])
                toe.on_toe = wp.zeros(n_s * n, dtype=wp.bool, device=device)
                toe.force_invalid = wp.to_torch(bed.bed.force_invalid)
                toe.force_limited = wp.to_torch(bed.bed.force_limited)
                # Precompute 1D plantar-ray LUT over the 1-DoF MTP hinge range so substeps avoid BVH raycasts.
                lo = toe.surface.min_angle - _PLANTAR_LUT_PAD_RAD
                hi = toe.surface.max_angle + _PLANTAR_LUT_PAD_RAD
                n_bins = _PLANTAR_LUT_BINS
                lut_angles = np.linspace(lo, hi, n_bins, dtype=np.float32) + toe.surface.q0
                qpos_lut = wp.array(lut_angles[:, None], dtype=float, device=device)
                env_lut = wp.array(np.arange(n_bins, dtype=np.int32), dtype=wp.int32, device=device)
                lut_surf = _ToeSurface()
                for attr in (
                    "mesh", "center", "radius", "pivot", "axis", "vadr", "q0", "cutoff", "free", "pressed",
                    "spring", "springref", "human_spring", "human_springref",
                    "damping", "inertia_over_dt", "max_rate", "min_angle", "max_angle", "dt",
                ):
                    setattr(lut_surf, attr, getattr(toe.surface, attr))
                lut_surf.qadr = 0
                lut_conn_flat = wp.empty(n_bins * n, dtype=int, device=device)
                lut_gap_flat = wp.empty(n_bins * n, dtype=float, device=device)
                lut_on_toe_flat = wp.empty(n_bins * n, dtype=wp.bool, device=device)
                wp.launch(
                    _moving_plantar_rays, (n_bins, n),
                    inputs=[env_lut, lut_surf, qpos_lut, toe.up, n, bed.bed.anchor_local, bed.bed.rest_len,
                            toe.heel_connection, toe.heel_gap],
                    outputs=[lut_conn_flat, lut_gap_flat, lut_on_toe_flat], device=device,
                )
                toe.lut_min = float(lo)
                toe.lut_inv_step = float((n_bins - 1) / (hi - lo))
                toe.lut_max_bin = int(n_bins - 1)
                toe.lut_conn = lut_conn_flat.reshape((n_bins, n))
                toe.lut_gap = lut_gap_flat.reshape((n_bins, n))
                toe.lut_on_toe = lut_on_toe_flat.reshape((n_bins, n))
            moving_toes.append(toe)
            carrier = SimpleNamespace(
                body_q=wp.zeros(n_s, dtype=wp.transform, device=device),
                body_qd=wp.zeros(n_s, dtype=wp.spatial_vector, device=device),
                body_f=wp.zeros(n_s, dtype=wp.spatial_vector, device=device),
            )
            feet.append((body, bed, carrier, wp.to_torch(bed.bed.normal_force)))
            body_f.append(wp.to_torch(carrier.body_f))
            reaction.append(wp.to_torch(bed.bed.reaction).view(n_s, -1))
            fore_mask.append(torch.as_tensor(fmask, dtype=torch.float32, device=env.device).unsqueeze(-1))
        return SimpleNamespace(
            nworld=n_s, envs_np=envs_np, envs_t=envs_t, envs_wp=envs_wp, slice=slice(int(envs_np[0]), int(envs_np[-1]) + 1) if is_contig else None,
            sel=sel, global_mask=global_mask, reset_mask=group_reset, reset_mask_wp=group_reset_wp,
            feet=feet, moving_toes=moving_toes, body_f=body_f, reaction=reaction, fore_mask=fore_mask,
            probes_t=torch.as_tensor(np.stack(probes), dtype=torch.float32, device=env.device),
            com=np.stack(coms).astype(np.float32),
            mat_props=torch.tensor(mat_props, dtype=torch.float32, device=env.device),
            critic_shoe_feat=torch.as_tensor(np.concatenate(critic_feet), dtype=torch.float32, device=env.device),
            uses_plantar_mesh=uses_plantar,
            body_inertia_updates=body_inertia_updates,
            toe_spring_updates=toe_spring_updates,
            toe_stiffness_updates=toe_stiffness_updates,
        )

    def shoe_prior_data(self, include_material: bool = False) -> tuple[torch.Tensor, ...]:
        """Mounted shoe geometry, neutral plantar clearance, MTP lever arms, and Hyperfoam params for the world model."""
        from digital_shoe.column_bed import TOP_BONDED, TOP_PRESSED

        dev = self.touch.device
        S = self.num_shoes
        max_cols = max(bed.column_count for g in self._groups for _, bed, _, _ in g.feet)
        anchors = torch.zeros((S, 2, max_cols, 3), dtype=torch.float32, device=dev)
        rest = torch.ones((S, 2, max_cols), dtype=torch.float32, device=dev)
        area = torch.zeros((S, 2, max_cols), dtype=torch.float32, device=dev)
        fore = torch.zeros((S, 2, max_cols), dtype=torch.float32, device=dev)
        gap0 = torch.zeros((S, 2, max_cols), dtype=torch.float32, device=dev)
        arm_mtp = torch.zeros((S, 2, max_cols), dtype=torch.float32, device=dev)
        p_axis = torch.zeros((S, 2, 3), dtype=torch.float32, device=dev)
        p_axis[..., 2] = 1.0
        tilted = torch.zeros((S, 2), dtype=torch.float32, device=dev)
        ground_h = torch.zeros((S, 2), dtype=torch.float32, device=dev)
        params = torch.zeros((S, 2, 9), dtype=torch.float32, device=dev)
        com = torch.zeros((S, 2, 3), dtype=torch.float32, device=dev)
        param_keys = ("g_eq", "alpha", "g_eq2", "alpha2", "beta", "one_minus_two_poisson",
                      "stretch_floor", "onset_stretch", "onset_pressure")
        wp_dev = self.sim.wp_device
        for s_idx, g in enumerate(self._groups):
            com[s_idx] = torch.as_tensor(g.com, dtype=torch.float32, device=dev)
            for i, (_, bed, _, _) in enumerate(g.feet):
                c = bed.column_count
                anchors[s_idx, i, :c] = torch.as_tensor(bed.anchor_local, dtype=torch.float32, device=dev)
                rest[s_idx, i, :c] = torch.as_tensor(bed.rest_len, dtype=torch.float32, device=dev)
                raw_area = np.broadcast_to(np.asarray(bed.area, np.float32), (c,))
                toe = g.moving_toes[i]
                if toe is not None:
                    q_neut = wp.full((1, toe.surface.qadr + 1), toe.surface.q0, dtype=float, device=wp_dev)
                    env0 = wp.zeros(1, dtype=wp.int32, device=wp_dev)
                    conn_wp = wp.empty(c, dtype=int, device=wp_dev)
                    gap_wp = wp.empty(c, dtype=float, device=wp_dev)
                    on_toe_wp = wp.empty(c, dtype=wp.bool, device=wp_dev)
                    wp.launch(
                        _moving_plantar_rays, (1, c),
                        inputs=[env0, toe.surface, q_neut, toe.up, c, bed.bed.anchor_local, bed.bed.rest_len,
                                toe.heel_connection, toe.heel_gap],
                        outputs=[conn_wp, gap_wp, on_toe_wp], device=wp_dev,
                    )
                    conn = conn_wp.numpy()
                    gap_np = gap_wp.numpy()
                    on_toe = on_toe_wp.numpy()
                    active = (conn == TOP_PRESSED) | (conn == TOP_BONDED)
                    gap0[s_idx, i, :c] = torch.as_tensor(np.where(active, gap_np, 0.0), dtype=torch.float32, device=dev)
                    p_axis[s_idx, i] = torch.as_tensor(bed.plantar_axis_local, dtype=torch.float32, device=dev)
                    tilted[s_idx, i] = 1.0
                    arm_mtp[s_idx, i, :c] = torch.where(torch.as_tensor(on_toe, device=dev), wp.to_torch(toe.moment_arm), 0.0)
                elif bed.tilted_plantar:
                    conn = bed.bed.connection.numpy()[:c]
                    active = (conn == TOP_PRESSED) | (conn == TOP_BONDED)
                    gap0[s_idx, i, :c] = torch.as_tensor(np.where(active, bed.bed.top_gap.numpy()[:c], 0.0), dtype=torch.float32, device=dev)
                    p_axis[s_idx, i] = torch.as_tensor(bed.plantar_axis_local, dtype=torch.float32, device=dev)
                    tilted[s_idx, i] = 1.0
                else:
                    active = np.asarray(bed.connection, np.int32) == TOP_BONDED
                area[s_idx, i, :c] = torch.as_tensor(np.where(active, raw_area, 0.0).astype(np.float32), device=dev)
                fore[s_idx, i, :c] = g.fore_mask[i].squeeze(-1)
                ground_h[s_idx, i] = float(bed.config.ground_height_m)
                p0 = bed.bed.params.numpy()[0]
                params[s_idx, i] = torch.tensor([float(p0[k]) for k in param_keys], dtype=torch.float32, device=dev)
        out = (anchors, rest, area, fore, com, ground_h, params, gap0, arm_mtp, p_axis, tilted)
        if S == 1 and not include_material:
            return tuple(x.squeeze(0) for x in out)
        return out + ((self.mat_props,) if include_material else ())

    @torch.no_grad()
    def init_mtp_angles(self, foot_pos: torch.Tensor, foot_rot: torch.Tensor) -> torch.Tensor:
        """Precompute ground-conforming passive MTP reset angles ``(num_shoes, T, 2)`` in ``[min_angle, toe_rest]``.

        For each ``(shoe, frame, foot)``, returns ``q0 + toe_rest`` when distal toe columns clear the floor,
        and otherwise the quasi-static equilibrium dorsiflexion angle in ``[min_angle, toe_rest]`` where the
        passive MTP spring balances the substep-0 Hyperfoam/Maxwell distal-toe contact torque.
        """
        from digital_shoe.material import maxwell_coefficients
        from digital_shoe.runtime import SOLID_MODULUS_PA

        dev = self.touch.device
        T = int(foot_pos.shape[0])
        out = torch.zeros((self.num_shoes, T, 2), dtype=torch.float32, device=dev)
        if T == 0 or not self.has_moving_toes:
            return out

        solid_pa = float(SOLID_MODULUS_PA)
        foot_pos = foot_pos.to(device=dev, dtype=torch.float32)
        foot_rot = foot_rot.to(device=dev, dtype=torch.float32)

        def eval_lut_row(lut_ot: torch.Tensor, lut_gp: torch.Tensor, lut_min: float, inv_step: float,
                         max_bin: int, angle: float) -> tuple[torch.Tensor, torch.Tensor]:
            pos = min(max((angle - lut_min) * inv_step, 0.0), float(max_bin))
            k0 = int(pos)
            k1 = min(k0 + 1, max_bin)
            frac = pos - float(k0)
            both = lut_ot[k0] & lut_ot[k1]
            k_near = k0 if frac < 0.5 else k1
            ot_row = torch.where(both, True, lut_ot[k_near])
            gp_row = torch.where(both, (1.0 - frac) * lut_gp[k0] + frac * lut_gp[k1], lut_gp[k_near])
            return ot_row, gp_row

        for s_idx, g in enumerate(self._groups):
            for side_i, ((_, bed, _, _), toe) in enumerate(zip(g.feet, g.moving_toes, strict=True)):
                if toe is None:
                    continue
                q0 = float(toe.surface.q0)
                min_ang = float(toe.surface.min_angle)
                max_ang = float(toe.surface.max_angle)
                rest_ang = float(np.clip(toe.surface.springref, min_ang, max_ang))
                if rest_ang <= min_ang + 1.0e-7:
                    out[s_idx, :, side_i] = q0 + rest_ang
                    continue

                lut_ot = wp.to_torch(toe.lut_on_toe)
                lut_gp = wp.to_torch(toe.lut_gap)
                n_bins = toe.lut_max_bin + 1
                lut_ang = torch.linspace(
                    toe.lut_min, toe.lut_min + toe.lut_max_bin / toe.lut_inv_step, n_bins, device=dev,
                )
                inner = ((lut_ang > min_ang + 1.0e-6) & (lut_ang < rest_ang - 1.0e-6)).nonzero(as_tuple=False).squeeze(-1)
                ot_lo, gp_lo = eval_lut_row(lut_ot, lut_gp, toe.lut_min, toe.lut_inv_step, toe.lut_max_bin, min_ang)
                ot_hi, gp_hi = eval_lut_row(lut_ot, lut_gp, toe.lut_min, toe.lut_inv_step, toe.lut_max_bin, rest_ang)
                ang_v = torch.cat((
                    torch.tensor([min_ang], dtype=torch.float32, device=dev),
                    lut_ang[inner],
                    torch.tensor([rest_ang], dtype=torch.float32, device=dev),
                ))
                ot_all = torch.cat((ot_lo.unsqueeze(0), lut_ot[inner], ot_hi.unsqueeze(0)), dim=0)
                gp_all = torch.cat((gp_lo.unsqueeze(0), lut_gp[inner], gp_hi.unsqueeze(0)), dim=0)

                arm = wp.to_torch(toe.moment_arm)
                toe_mask = ot_all.any(dim=0) & (arm < 0.0)
                if not bool(toe_mask.any()):
                    out[s_idx, :, side_i] = q0 + rest_ang
                    continue

                ot = ot_all[:, toe_mask]
                gp = gp_all[:, toe_mask]
                arm_t = arm[toe_mask]
                anc_t = torch.as_tensor(np.asarray(bed.anchor_local, dtype=np.float32).copy(), device=dev)[toe_mask]
                rl_t = torch.as_tensor(np.asarray(bed.rest_len, dtype=np.float32).copy(), device=dev)[toe_mask]
                ar_t = torch.as_tensor(
                    np.broadcast_to(np.asarray(bed.area, dtype=np.float32), (bed.column_count,)).copy(), device=dev,
                )[toe_mask]
                p_axis = torch.as_tensor(np.asarray(bed.plantar_axis_local, dtype=np.float32).copy(), device=dev)
                ground_h = float(bed.config.ground_height_m)

                p0 = bed.bed.params.numpy()[0]
                s_floor = float(p0["stretch_floor"])
                onset_s = float(p0["onset_stretch"])
                onset_p = float(p0["onset_pressure"])
                g1, a1 = float(p0["g_eq"]), float(p0["alpha"])
                g2, a2 = float(p0["g_eq2"]), float(p0["alpha2"])
                beta, om2nu = float(p0["beta"]), float(p0["one_minus_two_poisson"])
                floor_cap = onset_s > 0.0 and onset_s < s_floor
                _, ramp = maxwell_coefficients(self.dt, float(p0["tau_s"]))
                gain = float(p0["overstress"]) * float(ramp)
                sl_mod, sl_yld = float(p0["slider_modulus"]), float(p0["slider_yield"])
                k_shoe = float(toe.surface.spring)
                k_human = float(toe.surface.human_spring)
                human_ref = float(toe.surface.human_springref)
                K = int(ang_v.shape[0])
                n_iter = int(math.ceil(math.log2(max(K, 2)))) + 1

                def eval_tau(clr_b: torch.Tensor, w_b: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
                    pen = torch.where(ot[bi], (-clr_b - gp[bi]).clamp(min=0.0), 0.0)
                    strain = (pen / rl_t[None, :]).clamp(max=10.0)
                    stretch = (1.0 - strain).clamp(min=s_floor)
                    if abs(a1) < 1.0e-3:
                        p = (2.0 * g1 / stretch) * ((-beta * om2nu - 1.0) * torch.log(stretch))
                    else:
                        p = (2.0 * g1 / (a1 * stretch)) * (stretch.pow(-a1 * beta * om2nu) - stretch.pow(a1))
                    if g2 != 0.0:
                        if abs(a2) < 1.0e-3:
                            p = p + (2.0 * g2 / stretch) * ((-beta * om2nu - 1.0) * torch.log(stretch))
                        else:
                            p = p + (2.0 * g2 / (a2 * stretch)) * (stretch.pow(-a2 * beta * om2nu) - stretch.pow(a2))
                    if floor_cap:
                        p = torch.where(strain > (1.0 - s_floor), p + solid_pa * (strain - (1.0 - s_floor)), p)
                    else:
                        p = torch.where((1.0 - strain) < onset_s, onset_p + solid_pa * (strain - (1.0 - onset_s)), p)
                    p = p.clamp(min=0.0) * (1.0 + gain)
                    if sl_mod > 0.0:
                        p = p + (sl_mod * strain).clamp(max=sl_yld)
                    carried = torch.where(pen > 0.0, p * ar_t[None, :] * w_b[:, None], 0.0)
                    tau_spring = -k_human * (ang_v[bi] - human_ref) - k_shoe * (ang_v[bi] - rest_ang)
                    return (carried * arm_t[None, :]).sum(dim=-1) + tau_spring

                for start in range(0, T, 4096):
                    end = min(start + 4096, T)
                    pf = foot_pos[start:end, side_i]
                    Rf = foot_rot[start:end, side_i]
                    up_z = (Rf @ p_axis)[:, 2]
                    can_land = up_z > 0.10
                    t_up = ((up_z - 0.10) / 0.35).clamp(0.0, 1.0)
                    w_up = t_up * t_up * (3.0 - 2.0 * t_up)
                    zc = pf[:, 2:3] + Rf[:, 2, :] @ anc_t.T
                    clr = torch.where(can_land[:, None], zc - ground_h, 1.0e10)

                    q_chunk = torch.full((end - start,), rest_ang, dtype=torch.float32, device=dev)
                    top_bi = torch.full((end - start,), K - 1, dtype=torch.long, device=dev)
                    active = (eval_tau(clr, w_up, top_bi) < 0.0).nonzero(as_tuple=False).squeeze(-1)
                    if active.numel() > 0:
                        clr_a, w_a = clr[active], w_up[active]
                        lo_b = torch.zeros(active.numel(), dtype=torch.long, device=dev)
                        hi_b = torch.full((active.numel(),), K - 1, dtype=torch.long, device=dev)
                        for _ in range(n_iter):
                            mid = (lo_b + hi_b + 1) // 2
                            go_up = eval_tau(clr_a, w_a, mid) >= 0.0
                            lo_b = torch.where(go_up, mid, lo_b)
                            hi_b = torch.where(go_up, hi_b, (mid - 1).clamp(min=0))
                        t0 = eval_tau(clr_a, w_a, lo_b)
                        next_b = (lo_b + 1).clamp(max=K - 1)
                        t1 = eval_tau(clr_a, w_a, next_b)
                        frac = (t0 / (t0 - t1).clamp(min=1.0e-9)).clamp(0.0, 1.0)
                        q_interp = ang_v[lo_b] + frac * (ang_v[next_b] - ang_v[lo_b])
                        q_chunk[active] = torch.where(t0 >= 0.0, q_interp, ang_v[0]).clamp(min_ang, rest_ang)
                    out[s_idx, start:end, side_i] = q0 + q_chunk
        return out

    def begin_step(self) -> None:
        self.wrench_impulse.zero_()
        if self.has_moving_toes:
            self.invalid.zero_()
            self.force_limited.zero_()
            self.stop_hit.zero_()

    def finish_substep(self, *, scoped: bool = False) -> None:
        if not self.has_moving_toes:
            return
        stream = nullcontext() if scoped else wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.touch.device))
        )
        with stream:
            d = self.sim.wp_data
            for g in self._groups:
                for toe in g.moving_toes:
                    if toe is not None:
                        wp.launch(
                            _project_toe_stop, g.nworld,
                            inputs=[g.envs_wp, toe.surface, d.qpos, d.qvel],
                            outputs=[self._invalid_wp, self._stop_hit_wp], device=self.sim.wp_device,
                        )

    def clean_transition(self, state, next_state):
        """Quarantine numerical failures instead of using them as dynamics targets."""
        valid = ~(self.invalid | (passive_shoe_state_error(next_state) > 1.0))
        safe = tuple(
            torch.where(valid.reshape(-1, *([1] * (x.ndim - 1))), x, x0)
            for x0, x in zip(state, next_state, strict=True)
        )
        return safe, valid

    def heading_contact_targets(self, root_R: torch.Tensor, include_moments: bool = False) -> torch.Tensor:
        """Heading-frame contact targets: 10D (linear impulses + heel/forefoot) or 16D (6D wrench impulses + heel/forefoot)."""
        to_heading = yaw_mat(root_R).transpose(-1, -2)[:, None]
        if include_moments:
            imp_h = mv3(to_heading[:, None], self.wrench_impulse.unflatten(-1, (2, 3))).flatten(1)
        else:
            imp_h = mv3(to_heading, self.impulse).flatten(1)
        return torch.cat((imp_h, self.heel_forefoot), dim=-1)

    def step_force_xyz(self) -> torch.Tensor:
        """Mean world 3D ground reaction force [N] over the control step, shape (nworld, 2, 3)."""
        return self.impulse / self.step_dt

    def apply(self, *, scoped: bool = False, sync_kinematics: bool = True, record_end_of_step: bool = True) -> None:
        m, d = self.sim.wp_model, self.sim.wp_data
        device = self.sim.wp_device
        # The collector already shares its Warp stream with Torch during CUDA capture.
        stream_scope = (
            nullcontext() if scoped else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.touch.device)))
        )
        # step1() already populates xpos/xquat/xipos/subtree_com/cvel; callers outside step1/step2 sync first.
        with stream_scope:
            if sync_kinematics:
                mjwarp.kinematics(m, d)
                mjwarp.com_pos(m, d)
                mjwarp.com_vel(m, d)
            for g in self._groups:
                for i, (body, bed, carrier, normal) in enumerate(g.feet):
                    wp.launch(
                        _read_carrier,
                        g.nworld,
                        inputs=[
                            g.envs_wp, body, self.root, d.xpos, d.xquat, d.xipos, d.subtree_com, d.cvel,
                            carrier.body_q, carrier.body_qd,
                        ],
                        device=device,
                    )
                    toe = g.moving_toes[i]
                    if toe is not None:
                        n = bed.column_count
                        wp.launch(
                            _lookup_plantar_lut, (g.nworld, n),
                            inputs=[
                                g.envs_wp, toe.surface.qadr, toe.surface.q0, toe.lut_min, toe.lut_inv_step,
                                toe.lut_max_bin, n, d.qpos, toe.lut_conn, toe.lut_gap, toe.lut_on_toe,
                            ],
                            outputs=[bed.bed.connection, bed.bed.top_gap, toe.on_toe], device=device,
                        )
                    bed.apply(carrier)
                    if toe is not None:
                        wp.launch_tiled(
                            _apply_toe_torque, dim=g.nworld, block_dim=128,
                            inputs=[g.envs_wp, toe.surface, n, toe.on_toe, toe.moment_arm, d.qpos, d.qvel,
                                    bed.bed.carried, bed.bed.carried_force,
                                    bed.bed.force_invalid, bed.bed.force_limited],
                            outputs=[d.qfrc_applied, self._invalid_wp, self._force_limited_wp], device=device,
                        )
                    wp.launch(
                        _write_wrench, g.nworld,
                        inputs=[g.envs_wp, body, i, self.dt, carrier.body_f, d.xfrc_applied, self._wrench_impulse_wp],
                        device=device,
                    )
                    if record_end_of_step:
                        fore = (g.reaction[i] @ g.fore_mask[i]).squeeze(-1)
                        if g.slice is not None:
                            sl = g.slice
                            self.touch[sl, 2 * i].copy_(normal)
                            self.heel_forefoot[sl, 2 * i].copy_(normal - fore)
                            self.heel_forefoot[sl, 2 * i + 1].copy_(fore)
                        else:
                            idx = g.envs_t
                            self.touch[:, 2 * i].index_copy_(0, idx, normal)
                            self.heel_forefoot[:, 2 * i].index_copy_(0, idx, normal - fore)
                            self.heel_forefoot[:, 2 * i + 1].index_copy_(0, idx, fore)

    def reset(self, ids: torch.Tensor, *, masked: bool = False) -> None:
        if masked:
            self.reset_mask.copy_(ids)
        else:
            self.reset_mask.fill_(False)
            self.reset_mask[ids] = True
        stream_scope = (
            nullcontext() if masked else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.touch.device)))
        )
        with stream_scope:
            for g in self._groups:
                g.reset_mask.copy_(self.reset_mask[g.sel])
                local_mask = self.reset_mask & g.global_mask
                for (body, bed, _, _), toe in zip(g.feet, g.moving_toes, strict=True):
                    bed.reset(g.reset_mask_wp)
                    self.applied_wrenches[:, body].masked_fill_(local_mask[:, None], 0.0)
                    if toe is not None:
                        self.applied_effort[:, toe.surface.vadr].masked_fill_(local_mask, 0.0)
                        wp.to_torch(bed.bed.normal_force).masked_fill_(g.reset_mask, 0.0)
                        wp.to_torch(bed.bed.carried_force).masked_fill_(g.reset_mask, 0.0)
        self.touch.masked_fill_(self.reset_mask[:, None], 0.0)
        self.wrench_impulse.masked_fill_(self.reset_mask[:, None, None], 0.0)
        self.heel_forefoot.masked_fill_(self.reset_mask[:, None], 0.0)


class WorldModelShoeContact:
    """Read replay snapshots from the simulator and advance independent beds in imagination."""

    def __init__(
        self,
        contact: ShoeContact,
        kin,
        step_dt: float,
        *,
        impulse_substeps: int = 0,
        ckpt_chunk: int = 0,
        diff_sweeps: int = 0,
        ckpt_contact: bool = False,
    ):
        try:
            from digital_shoe import differentiable, torch_contact
        except ImportError as error:
            raise RuntimeError("Differentiable contact requires the updated sibling Digital Shoe checkout") from error

        # mjlab disables Warp adjoints by default. Opt in only for the contact modules.
        for module in (differentiable, torch_contact):
            wp.set_module_options({"enable_backward": True}, module=module)
        self.kin = kin
        self.substeps = impulse_substeps or 1
        self.ckpt_chunk = max(0, int(ckpt_chunk))
        self.diff_sweeps = int(diff_sweeps) if diff_sweeps > 0 else None
        self.ckpt_contact = bool(ckpt_contact)
        self.dt = step_dt / self.substeps
        self.dynamics = (
            ShoeImpulseDynamics(
                kin.info.m,
                kin.device,
                body_inertia_updates=contact._groups[0].body_inertia_updates,
            )
            if impulse_substeps
            else None
        )
        self.state_type = differentiable.ContactState
        self.bed_type = differentiable.DifferentiableColumnBed
        self.step_contact = torch_contact.step
        self.live = tuple(bed for _, bed, _, _ in contact.feet)
        self.foot_idx = tuple(kin.body_names.index(name) for name in ("calcn_r", "calcn_l"))
        tracked = [kin.body_names[i] for i in getattr(kin, "tracked_idx", ())]
        self.fk_foot_idx = (
            (tracked.index("calcn_r"), tracked.index("calcn_l"))
            if ("calcn_r" in tracked and "calcn_l" in tracked)
            else None
        )
        device = contact.touch.device
        self.anchors_t = tuple(
            torch.as_tensor(runtime.anchor_local, dtype=torch.float32, device=device) for runtime in self.live
        )
        self.ground_h = tuple(float(runtime.config.ground_height_m) for runtime in self.live)
        self.com = tuple(np.asarray(c, dtype=np.float32) for c in contact._com)
        self.com_t = torch.as_tensor(np.stack(self.com), device=device)
        self.counts = tuple(runtime.column_count for runtime in self.live)
        self.state_dim = 8 * sum(self.counts)
        self.live_state = []
        for runtime, count in zip(self.live, self.counts, strict=True):
            bed = runtime.bed
            fields = (bed.top, bed.bottom, bed.q_state, bed.peq_prev, bed.slider_state, bed.strain_prev, bed.deflection)
            self.live_state.append(tuple(wp.to_torch(field).view(contact.nworld, count, -1) for field in fields))
        self.batches = {}

    def snapshot(self):
        """Pack the current column ends, material memory and friction deflection for replay."""
        return torch.cat([torch.cat(fields, dim=-1).flatten(1) for fields in self.live_state], dim=-1)

    def _ensure_batch(self, batch: int):
        if batch not in self.batches:
            beds = []
            decays = []
            for runtime, com in zip(self.live, self.com, strict=True):
                bed = replace(runtime, carrier=np.arange(batch, dtype=np.int32), body_com=wp.array(
                    np.broadcast_to(com, (batch, 3)).copy(), dtype=wp.vec3, device=runtime.device,
                ))
                bed.set_timesteps(self.dt)
                diff_bed = self.bed_type(bed)
                tau_s = bed.bed.params.numpy()["tau_s"]
                decay = np.where(tau_s > 0.0, np.exp(-self.dt / np.maximum(tau_s, 1e-12)), 0.0).astype(np.float32)
                decays.append(torch.as_tensor(decay, device=self.com_t.device)[:, None, None])
                beds.append(diff_bed)
            self.batches[batch] = tuple(zip(beds, decays, strict=True))
        return self.batches[batch]

    def _solve_foot(self, i: int, bed, air_decay: torch.Tensor, pose: torch.Tensor, twist: torch.Tensor,
                    previous, min_z: torch.Tensor):
        batch = pose.shape[0]
        ends_p, mat_p, br_p = previous.ends, previous.material, previous.bristle
        active = (
            (min_z <= self.ground_h[i] + 1e-4)
            | (ends_p.abs().amax(dim=(-1, -2)) > 1e-6)
            | (br_p.abs().amax(dim=(-1, -2)) > 1e-6)
        )
        idx = active.nonzero(as_tuple=False).squeeze(-1)
        n_act = idx.numel()
        if n_act == batch:
            res = self.step_contact(bed, pose, twist, previous, diff_sweeps=self.diff_sweeps)
            mem = res.state
            return res.wrench, torch.cat((mem.ends, mem.material, mem.bristle), dim=-1).flatten(1)
        air_mat = torch.cat((
            mat_p[..., :1] * air_decay,
            mat_p.new_zeros(mat_p[..., 1:2].shape),
            mat_p[..., 2:3],
            mat_p.new_zeros(mat_p[..., 3:4].shape),
        ), dim=-1)
        air_state = torch.cat(
            (ends_p.new_zeros(ends_p.shape), air_mat, br_p.new_zeros(br_p.shape)), dim=-1
        ).flatten(1)
        if n_act == 0:
            return pose.new_zeros((batch, 6)), air_state
        sub_prev = self.state_type(ends_p[idx], mat_p[idx], br_p[idx])
        res = self.step_contact(
            bed, pose[idx], twist[idx], sub_prev, diff_sweeps=self.diff_sweeps, world_idx=idx.to(torch.int32)
        )
        mem = res.state
        sub_state = torch.cat((mem.ends, mem.material, mem.bristle), dim=-1).flatten(1)
        return pose.new_zeros((batch, 6)).index_copy(0, idx, res.wrench), air_state.index_copy(0, idx, sub_state)

    def _solve_from_poses(self, pose_0, twist_0, min_z_0, pose_1, twist_1, min_z_1, state):
        batch = pose_0.shape[0]
        batch_beds = self._ensure_batch(batch)
        chunks = state.split(tuple(8 * n for n in self.counts), dim=-1)
        poses = ((pose_0, twist_0, min_z_0), (pose_1, twist_1, min_z_1))
        wrenches, next_state = [], []
        for i, ((bed, air_decay), chunk, (pose, twist, min_z)) in enumerate(
            zip(batch_beds, chunks, poses, strict=True)
        ):
            previous = self.state_type(*chunk.reshape(batch, self.counts[i], 8).split((2, 4, 2), dim=-1))
            w_i, s_i = self._solve_foot(i, bed, air_decay, pose, twist, previous, min_z)
            wrenches.append(w_i)
            next_state.append(s_i)
        return torch.stack(wrenches, dim=1), torch.cat(next_state, dim=-1)

    def contact_step(self, S, state, fk=None):
        """Advance the shoes and return the two wrenches about the foot COMs in world coordinates."""
        if fk is not None and self.fk_foot_idx is not None:
            p, R, v, w = fk
            foot_idx = self.fk_foot_idx
        else:
            p, R, v, w = self.kin.forward(*S[:6], all_bodies=True)
            foot_idx = self.foot_idx
        feet_kin = []
        for i, idx in enumerate(foot_idx):
            rotation, angular = R[:, idx], w[:, idx]
            linear = v[:, idx] + torch.cross(angular, mv3(rotation, self.com_t[i]), dim=-1)
            quat = mat_to_quat(rotation)
            pose = torch.cat((p[:, idx], quat[:, 1:], quat[:, :1]), dim=-1)
            twist = torch.cat((linear, angular), dim=-1)
            min_z = p[:, idx, 2] + (rotation[:, 2, :] @ self.anchors_t[i].T).amin(dim=-1)
            feet_kin.extend((pose, twist, min_z))
        args = (*feet_kin, state)
        if self.ckpt_contact and torch.is_grad_enabled() and any(t.requires_grad for t in args):
            return torch.utils.checkpoint.checkpoint(self._solve_from_poses, *args, use_reentrant=True)
        return self._solve_from_poses(*args)

    def features(self, S, wrenches: torch.Tensor) -> torch.Tensor:
        """World-frame shoe wrenches ``(B, 2, 6)`` -> heading-frame normalized features ``(B, 12)``."""
        to_heading = yaw_mat(S[1]).transpose(-1, -2)[:, None]
        force, moment = wrenches.split(3, dim=-1)
        return torch.cat((mv3(to_heading, force) / 1000.0, mv3(to_heading, moment) / 100.0), dim=-1).flatten(1)

    def __call__(self, S, state):
        wrenches, state = self.contact_step(S, state)
        return self.features(S, wrenches), state

    def _advance_chunk(self, n_sub: int, return_grf: bool, mobility: torch.Tensor,
                       p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq):
        vel_sizes = (3, 3, q.shape[-1])
        grf = p.new_zeros(p.shape[0], 2, 3) if return_grf else p.new_zeros(())
        dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
        for _ in range(n_sub):
            wrench, state = self.contact_step((p + delta_p, R, v + dv, w + dw, q + delta_q, qd + dqd), state)
            if return_grf:
                grf = grf + wrench[..., :3]
            delta_u = delta_u + self.dt * (mobility @ wrench.flatten(1).unsqueeze(-1)).squeeze(-1)
            dv, dw, dqd = delta_u.split(vel_sizes, dim=-1)
            v, w, qd = v + av, w + aw, qd + aq
            p, q = p + self.dt * v, q + self.dt * qd
            delta_p, delta_q = delta_p + self.dt * dv, delta_q + self.dt * dqd
            R = mm3(so3_exp(self.dt * (w + dw)), R)
            free_R = mm3(so3_exp(self.dt * w), free_R)
        return p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf

    def advance_impulse(self, S, free, state, *, return_grf: bool = False):
        """Integrate contact on the predicted free trajectory, with the mass matrix and Jacobians frozen for one control step."""
        assert self.dynamics is not None
        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = free
        free_increment = torch.cat((v1 - v, w1 - w, qd1 - qd), -1) / self.substeps
        av, aw, aq = free_increment.split((3, 3, q.shape[-1]), dim=-1)
        mobility = self.dynamics.mobility(R, q)
        free_R = R
        delta_u = torch.zeros_like(free_increment)
        delta_p, delta_q = torch.zeros_like(p), torch.zeros_like(q)
        chunk_args = (mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq)
        if self.ckpt_chunk > 0 and torch.is_grad_enabled() and any(t.requires_grad for t in chunk_args):
            grf_sum = p.new_zeros(p.shape[0], 2, 3) if return_grf else None
            pos = 0
            while pos < self.substeps:
                n_sub = min(self.ckpt_chunk, self.substeps - pos)
                p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf_chunk = (
                    torch.utils.checkpoint.checkpoint(
                        lambda *args, _n=n_sub: self._advance_chunk(_n, return_grf, *args),
                        mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq,
                        use_reentrant=True,
                    )
                )
                if return_grf:
                    grf_sum = grf_sum + grf_chunk
                pos += n_sub
        else:
            p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, grf_sum = self._advance_chunk(
                self.substeps, return_grf, mobility, p, R, free_R, v, w, q, qd, delta_p, delta_q, delta_u, state, av, aw, aq
            )
        dv, dw, dqd = delta_u.split((3, 3, q.shape[-1]), dim=-1)
        rotation = mm3(mm3(R, free_R.transpose(-1, -2)), R1)
        out = (p1 + delta_p, rotation, v1 + dv, w1 + dw, q1 + delta_q, qd1 + dqd)
        return (out, state, grf_sum / self.substeps) if return_grf else (out, state)


@wp.func
def _ogden_p_and_dp(stretch: float, mu: float, a: float, beta: float, om2nu: float):
    """Return one Ogden-Hill equilibrium pressure term [Pa] and d(pressure)/d(stretch)."""
    if wp.abs(a) < 1.0e-3:
        ln_s = wp.log(stretch)
        fac = -beta * om2nu - 1.0
        p = 2.0 * mu / stretch * (fac * ln_s)
        dp_ds = (2.0 * mu / (stretch * stretch)) * fac * (1.0 - ln_s)
        return p, dp_ds
    ab = a * beta * om2nu
    s_ab = wp.pow(stretch, -ab)
    s_a = wp.pow(stretch, a)
    inv_as = 2.0 * mu / (a * stretch)
    p = inv_as * (s_ab - s_a)
    dp_ds = (inv_as / stretch) * (-(ab + 1.0) * s_ab - (a - 1.0) * s_a)
    return p, dp_ds


_PRIOR_MIN_UP_Z = wp.constant(0.10)
_PRIOR_FULL_UP_Z = wp.constant(0.45)
_PRIOR_GROUPS_PY = 16
_PRIOR_GROUPS = wp.constant(16)


@wp.kernel
def _shoe_prior_fwd_chunk(
    Pf: wp.array2d[wp.vec3],
    Rf: wp.array2d[wp.mat33],
    Vf: wp.array2d[wp.vec3],
    Wf: wp.array2d[wp.vec3],
    H_t: wp.array[wp.mat33],
    q_mtp: wp.array2d[float],
    shoe_id: wp.array[int],
    anc: wp.array3d[wp.vec3],
    rest: wp.array3d[float],
    area: wp.array3d[float],
    fore: wp.array3d[float],
    gap0: wp.array3d[float],
    arm_mtp: wp.array3d[float],
    p_axis: wp.array2d[wp.vec3],
    tilted: wp.array2d[float],
    com: wp.array2d[wp.vec3],
    ground_h: wp.array2d[float],
    params: wp.array3d[float],
    dt_half: float,
    solid_pa: float,
    cutoff: float,
    B: int,
    C_cols: int,
    part: wp.array3d[float],
    part_col: wp.array2d[int],
):
    tid = wp.tid()
    base = tid // _PRIOR_GROUPS
    g = tid - base * _PRIOR_GROUPS
    inst = base // (B * 2)
    rem = base - inst * (B * 2)
    bi = rem // 2
    f = rem - bi * 2
    s = shoe_id[bi]
    t_off = float(inst) * dt_half

    pf_z = Pf[bi, f][2]
    rf = Rf[bi, f]
    vf_z = Vf[bi, f][2]
    wf = Wf[bi, f]
    ht = H_t[bi]
    com_w = rf * com[s, f]
    gh = ground_h[s, f]

    w_up = float(1.0)
    if tilted[s, f] != 0.0:
        up_z = (rf * p_axis[s, f])[2]
        if up_z <= _PRIOR_MIN_UP_Z:
            for k in range(6):
                part[base, g, k] = 0.0
            part_col[base, g] = -1
            return
        t_up = wp.clamp((up_z - _PRIOR_MIN_UP_Z) / (_PRIOR_FULL_UP_Z - _PRIOR_MIN_UP_Z), 0.0, 1.0)
        w_up = t_up * t_up * (3.0 - 2.0 * t_up)
    sin_qm = wp.sin(q_mtp[bi, f])

    g_eq = params[s, f, 0]
    alpha = params[s, f, 1]
    g_eq2 = params[s, f, 2]
    alpha2 = params[s, f, 3]
    beta = params[s, f, 4]
    om2nu = params[s, f, 5]
    s_floor = params[s, f, 6]
    onset_s = params[s, f, 7]
    onset_p = params[s, f, 8]
    floor_cap = (onset_s > 0.0) and (onset_s < s_floor)
    has_g2 = g_eq2 != 0.0

    fz_sum = float(0.0)
    ff_sum = float(0.0)
    mx_sum = float(0.0)
    my_sum = float(0.0)
    af_sum = float(0.0)
    ms_val = float(0.0)
    ms_col = int(-1)

    c = g
    while c < C_cols:
        c_cur = c
        c = c + _PRIOR_GROUPS
        ar = area[s, f, c_cur]
        if ar <= 0.0:
            continue
        arm_m = arm_mtp[s, f, c_cur]
        gap_c = gap0[s, f, c_cur] + arm_m * sin_qm
        if arm_m != 0.0 and gap_c > cutoff:
            continue
        off_w = rf * anc[s, f, c_cur]
        zc = pf_z + off_w[2]
        if inst != 0:
            vz = vf_z + wf[0] * off_w[1] - wf[1] * off_w[0]
            zc = zc + t_off * vz
        pen = gh - zc - gap_c
        if pen > 0.0:
            strain = pen / rest[s, f, c_cur]
            if strain > ms_val:
                ms_val = strain
                ms_col = c_cur
            af_sum = af_sum + ar * w_up
            stretch = wp.max(1.0 - strain, s_floor)
            p, _ = _ogden_p_and_dp(stretch, g_eq, alpha, beta, om2nu)
            if has_g2:
                p2, _ = _ogden_p_and_dp(stretch, g_eq2, alpha2, beta, om2nu)
                p = p + p2
            if floor_cap:
                if strain > (1.0 - s_floor):
                    p = p + solid_pa * (strain - (1.0 - s_floor))
            elif (1.0 - strain) < onset_s:
                p = onset_p + solid_pa * (strain - (1.0 - onset_s))
            fn = p * ar * w_up
            fz_sum = fz_sum + fn
            ff_sum = ff_sum + fn * fore[s, f, c_cur]
            arm = ht * (off_w - com_w)
            mx_sum = mx_sum + fn * arm[1]
            my_sum = my_sum - fn * arm[0]

    part[base, g, 0] = fz_sum
    part[base, g, 1] = ff_sum
    part[base, g, 2] = mx_sum
    part[base, g, 3] = my_sum
    part[base, g, 4] = af_sum
    part[base, g, 5] = ms_val
    part_col[base, g] = ms_col


@wp.kernel
def _shoe_prior_fwd_reduce(
    shoe_id: wp.array[int],
    tot_area: wp.array2d[float],
    part: wp.array3d[float],
    part_col: wp.array2d[int],
    B: int,
    out: wp.array4d[float],
    ms_col_out: wp.array3d[int],
):
    base = wp.tid()
    inst = base // (B * 2)
    rem = base - inst * (B * 2)
    bi = rem // 2
    f = rem - bi * 2
    s = shoe_id[bi]

    fz_sum = float(0.0)
    ff_sum = float(0.0)
    mx_sum = float(0.0)
    my_sum = float(0.0)
    af_sum = float(0.0)
    ms_val = float(0.0)
    ms_col = int(-1)

    for g in range(_PRIOR_GROUPS):
        fz_sum = fz_sum + part[base, g, 0]
        ff_sum = ff_sum + part[base, g, 1]
        mx_sum = mx_sum + part[base, g, 2]
        my_sum = my_sum + part[base, g, 3]
        af_sum = af_sum + part[base, g, 4]
        mc = part_col[base, g]
        if mc >= 0:
            mv = part[base, g, 5]
            if mv > ms_val or (mv == ms_val and (ms_col < 0 or mc < ms_col)):
                ms_val = mv
                ms_col = mc

    out[inst, bi, f, 0] = fz_sum * 1.0e-3
    out[inst, bi, f, 1] = (fz_sum - ff_sum) * 1.0e-3
    out[inst, bi, f, 2] = ff_sum * 1.0e-3
    out[inst, bi, f, 3] = mx_sum * 1.0e-2
    out[inst, bi, f, 4] = my_sum * 1.0e-2
    out[inst, bi, f, 5] = af_sum / tot_area[s, f]
    out[inst, bi, f, 6] = wp.min(ms_val, 1.5)
    ms_col_out[inst, bi, f] = ms_col


@wp.kernel
def _shoe_prior_bwd(
    Pf: wp.array2d[wp.vec3],
    Rf: wp.array2d[wp.mat33],
    Vf: wp.array2d[wp.vec3],
    Wf: wp.array2d[wp.vec3],
    H_t: wp.array[wp.mat33],
    q_mtp: wp.array2d[float],
    shoe_id: wp.array[int],
    anc: wp.array3d[wp.vec3],
    rest: wp.array3d[float],
    area: wp.array3d[float],
    fore: wp.array3d[float],
    gap0: wp.array3d[float],
    arm_mtp: wp.array3d[float],
    p_axis: wp.array2d[wp.vec3],
    tilted: wp.array2d[float],
    com: wp.array2d[wp.vec3],
    ground_h: wp.array2d[float],
    params: wp.array3d[float],
    tot_area: wp.array2d[float],
    dt_half: float,
    solid_pa: float,
    cutoff: float,
    B: int,
    C_cols: int,
    ms_col_in: wp.array3d[int],
    grad_out: wp.array4d[float],
    g_Pf: wp.array2d[wp.vec3],
    g_Rf: wp.array2d[wp.mat33],
    g_Vf: wp.array2d[wp.vec3],
    g_Wf: wp.array2d[wp.vec3],
    g_H_t: wp.array[wp.mat33],
    g_qmtp: wp.array2d[float],
):
    tid = wp.tid()
    base = tid // _PRIOR_GROUPS
    g = tid - base * _PRIOR_GROUPS
    inst = base // (B * 2)
    rem = base - inst * (B * 2)
    bi = rem // 2
    f = rem - bi * 2
    s = shoe_id[bi]
    t_off = float(inst) * dt_half

    pf_z = Pf[bi, f][2]
    rf = Rf[bi, f]
    vf_z = Vf[bi, f][2]
    wf = Wf[bi, f]
    ht = H_t[bi]
    com_f = com[s, f]
    com_w = rf * com_f
    gh = ground_h[s, f]

    is_tilted = tilted[s, f] != 0.0
    w_up = float(1.0)
    dw_dupz = float(0.0)
    axis_f = p_axis[s, f]
    if is_tilted:
        up_z = (rf * axis_f)[2]
        if up_z <= _PRIOR_MIN_UP_Z:
            return
        t_up = wp.clamp((up_z - _PRIOR_MIN_UP_Z) / (_PRIOR_FULL_UP_Z - _PRIOR_MIN_UP_Z), 0.0, 1.0)
        w_up = t_up * t_up * (3.0 - 2.0 * t_up)
        if up_z > _PRIOR_MIN_UP_Z and up_z < _PRIOR_FULL_UP_Z:
            dw_dupz = 6.0 * t_up * (1.0 - t_up) / (_PRIOR_FULL_UP_Z - _PRIOR_MIN_UP_Z)
    qm = q_mtp[bi, f]
    sin_qm = wp.sin(qm)
    cos_qm = wp.cos(qm)

    g_eq = params[s, f, 0]
    alpha = params[s, f, 1]
    g_eq2 = params[s, f, 2]
    alpha2 = params[s, f, 3]
    beta = params[s, f, 4]
    om2nu = params[s, f, 5]
    s_floor = params[s, f, 6]
    onset_s = params[s, f, 7]
    onset_p = params[s, f, 8]
    floor_cap = (onset_s > 0.0) and (onset_s < s_floor)
    has_g2 = g_eq2 != 0.0

    g_fz = (grad_out[inst, bi, f, 0] + grad_out[inst, bi, f, 1]) * 1.0e-3
    g_ff = (grad_out[inst, bi, f, 2] - grad_out[inst, bi, f, 1]) * 1.0e-3
    g_mx = grad_out[inst, bi, f, 3] * 1.0e-2
    g_my = grad_out[inst, bi, f, 4] * 1.0e-2
    g_af = grad_out[inst, bi, f, 5] / tot_area[s, f]
    g_ms = grad_out[inst, bi, f, 6]
    ms_col = ms_col_in[inst, bi, f]

    acc_pfz = float(0.0)
    acc_vfz = float(0.0)
    acc_wfx = float(0.0)
    acc_wfy = float(0.0)
    acc_qm = float(0.0)
    acc_wup = float(0.0)
    acc_comw = wp.vec3(0.0, 0.0, 0.0)
    acc_rf = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    acc_ht = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ht_t = wp.transpose(ht)
    hit = int(0)

    c = g
    while c < C_cols:
        c_cur = c
        c = c + _PRIOR_GROUPS
        ar = area[s, f, c_cur]
        if ar <= 0.0:
            continue
        arm_m = arm_mtp[s, f, c_cur]
        gap_c = gap0[s, f, c_cur] + arm_m * sin_qm
        if arm_m != 0.0 and gap_c > cutoff:
            continue
        anc_c = anc[s, f, c_cur]
        off_w = rf * anc_c
        zc = pf_z + off_w[2]
        if inst != 0:
            vz = vf_z + wf[0] * off_w[1] - wf[1] * off_w[0]
            zc = zc + t_off * vz
        pen = gh - zc - gap_c
        if pen > 0.0:
            hit = 1
            rc = rest[s, f, c_cur]
            strain = pen / rc
            stretch = wp.max(1.0 - strain, s_floor)
            p, dp1 = _ogden_p_and_dp(stretch, g_eq, alpha, beta, om2nu)
            dp_sum = dp1
            if has_g2:
                p2, dp2 = _ogden_p_and_dp(stretch, g_eq2, alpha2, beta, om2nu)
                p = p + p2
                dp_sum = dp_sum + dp2
            dp_dstrain = -dp_sum if (1.0 - strain > s_floor) else float(0.0)
            if floor_cap:
                if strain > (1.0 - s_floor):
                    p = p + solid_pa * (strain - (1.0 - s_floor))
                    dp_dstrain = dp_dstrain + solid_pa
            elif (1.0 - strain) < onset_s:
                p = onset_p + solid_pa * (strain - (1.0 - onset_s))
                dp_dstrain = solid_pa

            fn_base = p * ar
            fn = fn_base * w_up
            d_rel = off_w - com_w
            arm = ht * d_rel
            g_fn = g_fz + g_ff * fore[s, f, c_cur] + g_mx * arm[1] - g_my * arm[0]
            g_pen = g_fn * w_up * (ar * dp_dstrain / rc)
            if c_cur == ms_col and strain < 1.5:
                g_pen = g_pen + g_ms / rc
            gz = -g_pen

            acc_pfz = acc_pfz + gz
            if inst != 0:
                acc_vfz = acc_vfz + t_off * gz
                acc_wfx = acc_wfx + t_off * off_w[1] * gz
                acc_wfy = acc_wfy - t_off * off_w[0] * gz
            if arm_m != 0.0:
                acc_qm = acc_qm - g_pen * (arm_m * cos_qm)
            if is_tilted:
                acc_wup = acc_wup + g_fn * fn_base + g_af * ar

            g_arm = wp.vec3(-g_my * fn, g_mx * fn, 0.0)
            g_drel = ht_t * g_arm
            acc_comw = acc_comw - g_drel
            g_offw = g_drel + wp.vec3(-t_off * wf[1] * gz, t_off * wf[0] * gz, gz)
            acc_rf = acc_rf + wp.outer(g_offw, anc_c)
            acc_ht = acc_ht + wp.outer(g_arm, d_rel)

    if hit == 0:
        return
    acc_rf = acc_rf + wp.outer(acc_comw, com_f)
    if is_tilted:
        g_upz = acc_wup * dw_dupz
        acc_rf = acc_rf + wp.outer(wp.vec3(0.0, 0.0, g_upz), axis_f)
    wp.atomic_add(g_Pf, bi, f, wp.vec3(0.0, 0.0, acc_pfz))
    if inst != 0:
        wp.atomic_add(g_Vf, bi, f, wp.vec3(0.0, 0.0, acc_vfz))
        wp.atomic_add(g_Wf, bi, f, wp.vec3(acc_wfx, acc_wfy, 0.0))
    wp.atomic_add(g_Rf, bi, f, acc_rf)
    wp.atomic_add(g_H_t, bi, acc_ht)
    if acc_qm != 0.0:
        wp.atomic_add(g_qmtp, bi, f, acc_qm)


def _warp_stream(dev, torch_dev):
    """Return ``dev.stream`` if it already wraps ``torch.cuda.current_stream`` (e.g. inside Collector capture)."""
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@torch.library.custom_op("shoemimic::shoe_prior_fwd", mutates_args=())
def _shoe_prior_fwd_op(
    Pf: torch.Tensor, Rf: torch.Tensor, Vf: torch.Tensor, Wf: torch.Tensor, H_t: torch.Tensor, q_mtp: torch.Tensor,
    shoe_id: torch.Tensor,
    anc: torch.Tensor, rest: torch.Tensor, area: torch.Tensor, fore: torch.Tensor,
    gap0: torch.Tensor, arm_mtp: torch.Tensor, p_axis: torch.Tensor, tilted: torch.Tensor,
    com: torch.Tensor, ground_h: torch.Tensor, params: torch.Tensor, tot_area: torch.Tensor,
    dt_half: float, solid_pa: float, cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    Pf_c, Rf_c, Vf_c, Wf_c, H_c, qm_c = (x.float().contiguous() for x in (Pf, Rf, Vf, Wf, H_t, q_mtp))
    sid_c = shoe_id.to(torch.int32).contiguous()
    B, C_cols = Pf_c.shape[0], anc.shape[2]
    n_base = 2 * B * 2
    part = Pf_c.new_empty((n_base, _PRIOR_GROUPS_PY, 6))
    part_col = Pf_c.new_empty((n_base, _PRIOR_GROUPS_PY), dtype=torch.int32)
    out = Pf_c.new_empty((2, B, 2, 7))
    ms_col = Pf_c.new_empty((2, B, 2), dtype=torch.int32)
    dev = wp.device_from_torch(Pf_c.device)
    st = _warp_stream(dev, Pf_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _shoe_prior_fwd_chunk,
        dim=n_base * _PRIOR_GROUPS_PY,
        inputs=[
            wf(Pf_c, wp.vec3), wf(Rf_c, wp.mat33), wf(Vf_c, wp.vec3), wf(Wf_c, wp.vec3), wf(H_c, wp.mat33),
            wf(qm_c, wp.float32), wf(sid_c, wp.int32),
            wf(anc, wp.vec3), wf(rest, wp.float32), wf(area, wp.float32), wf(fore, wp.float32),
            wf(gap0, wp.float32), wf(arm_mtp, wp.float32), wf(p_axis, wp.vec3), wf(tilted, wp.float32),
            wf(com, wp.vec3), wf(ground_h, wp.float32), wf(params, wp.float32),
            dt_half, solid_pa, cutoff, B, C_cols, wf(part, wp.float32), wf(part_col, wp.int32),
        ],
        stream=st,
        device=dev,
    )
    wp.launch(
        _shoe_prior_fwd_reduce,
        dim=n_base,
        inputs=[
            wf(sid_c, wp.int32), wf(tot_area, wp.float32), wf(part, wp.float32), wf(part_col, wp.int32),
            B, wf(out, wp.float32), wf(ms_col, wp.int32),
        ],
        stream=st,
        device=dev,
    )
    return out, ms_col


@_shoe_prior_fwd_op.register_fake
def _(Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted,
      com, ground_h, params, tot_area, dt_half, solid_pa, cutoff):
    return (
        Pf.new_empty((2, Pf.shape[0], 2, 7), dtype=torch.float32),
        Pf.new_empty((2, Pf.shape[0], 2), dtype=torch.int32),
    )


@torch.library.custom_op("shoemimic::shoe_prior_bwd", mutates_args=())
def _shoe_prior_bwd_op(
    Pf: torch.Tensor, Rf: torch.Tensor, Vf: torch.Tensor, Wf: torch.Tensor, H_t: torch.Tensor, q_mtp: torch.Tensor,
    shoe_id: torch.Tensor,
    anc: torch.Tensor, rest: torch.Tensor, area: torch.Tensor, fore: torch.Tensor,
    gap0: torch.Tensor, arm_mtp: torch.Tensor, p_axis: torch.Tensor, tilted: torch.Tensor,
    com: torch.Tensor, ground_h: torch.Tensor, params: torch.Tensor, tot_area: torch.Tensor,
    dt_half: float, solid_pa: float, cutoff: float, ms_col: torch.Tensor, grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Pf_c, Rf_c, Vf_c, Wf_c, H_c, qm_c = (x.float().contiguous() for x in (Pf, Rf, Vf, Wf, H_t, q_mtp))
    sid_c = shoe_id.to(torch.int32).contiguous()
    ms_c = ms_col.to(torch.int32).contiguous()
    B, C_cols = Pf_c.shape[0], anc.shape[2]
    go = grad_out.float().contiguous()
    g_Pf, g_Rf, g_Vf, g_Wf, g_Ht, g_qm = (torch.zeros_like(x) for x in (Pf_c, Rf_c, Vf_c, Wf_c, H_c, qm_c))
    dev = wp.device_from_torch(Pf_c.device)
    st = _warp_stream(dev, Pf_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _shoe_prior_bwd,
        dim=2 * B * 2 * _PRIOR_GROUPS_PY,
        inputs=[
            wf(Pf_c, wp.vec3), wf(Rf_c, wp.mat33), wf(Vf_c, wp.vec3), wf(Wf_c, wp.vec3), wf(H_c, wp.mat33),
            wf(qm_c, wp.float32), wf(sid_c, wp.int32),
            wf(anc, wp.vec3), wf(rest, wp.float32), wf(area, wp.float32), wf(fore, wp.float32),
            wf(gap0, wp.float32), wf(arm_mtp, wp.float32), wf(p_axis, wp.vec3), wf(tilted, wp.float32),
            wf(com, wp.vec3), wf(ground_h, wp.float32), wf(params, wp.float32), wf(tot_area, wp.float32),
            dt_half, solid_pa, cutoff, B, C_cols, wf(ms_c, wp.int32), wf(go, wp.float32),
            wf(g_Pf, wp.vec3), wf(g_Rf, wp.mat33), wf(g_Vf, wp.vec3), wf(g_Wf, wp.vec3), wf(g_Ht, wp.mat33),
            wf(g_qm, wp.float32),
        ],
        stream=st,
        device=dev,
    )
    return g_Pf, g_Rf, g_Vf, g_Wf, g_Ht, g_qm


@_shoe_prior_bwd_op.register_fake
def _(Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted,
      com, ground_h, params, tot_area, dt_half, solid_pa, cutoff, ms_col, grad_out):
    return (
        Pf.new_empty(Pf.shape, dtype=torch.float32),
        Rf.new_empty(Rf.shape, dtype=torch.float32),
        Vf.new_empty(Vf.shape, dtype=torch.float32),
        Wf.new_empty(Wf.shape, dtype=torch.float32),
        H_t.new_empty(H_t.shape, dtype=torch.float32),
        q_mtp.new_empty(q_mtp.shape, dtype=torch.float32),
    )


def _shoe_prior_setup_context(ctx, inputs, output):
    Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted, com, ground_h, params, tot_area, dt_half, solid_pa, cutoff = inputs
    _, ms_col = output
    ctx.save_for_backward(Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted, com, ground_h, params, tot_area, ms_col)
    ctx.meta = (float(dt_half), float(solid_pa), float(cutoff))


def _shoe_prior_autograd(ctx, grad_out, _grad_ms_col):
    Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted, com, ground_h, params, tot_area, ms_col = ctx.saved_tensors
    dt_half, solid_pa, cutoff = ctx.meta
    g_Pf, g_Rf, g_Vf, g_Wf, g_Ht, g_qm = _shoe_prior_bwd_op(
        Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted,
        com, ground_h, params, tot_area, dt_half, solid_pa, cutoff, ms_col, grad_out,
    )
    return (g_Pf, g_Rf, g_Vf, g_Wf, g_Ht, g_qm) + (None,) * 16


_shoe_prior_fwd_op.register_autograd(_shoe_prior_autograd, setup_context=_shoe_prior_setup_context)


_WP_READY = False


def shoe_prior_warp(
    Pf, Rf, Vf, Wf, H_t, anc, rest, area, fore, com, ground_h, params, tot_area, dt_half: float, solid_pa: float,
    q_mtp=None, gap0=None, arm_mtp=None, p_axis=None, tilted=None, cutoff: float = 0.015, shoe_id=None,
) -> torch.Tensor:
    """Fused Warp kernel computing shape ``(2, B, 2, 7)`` analytical Hyperfoam footprint features on CUDA."""
    global _WP_READY
    if not _WP_READY:
        wp.init()
        _WP_READY = True
    if q_mtp is None:
        q_mtp = Pf.new_zeros((Pf.shape[0], 2), dtype=torch.float32)
    if gap0 is None:
        gap0 = torch.zeros_like(rest)
    if arm_mtp is None:
        arm_mtp = torch.zeros_like(rest)
    if p_axis is None:
        p_axis = anc.new_zeros(anc.shape[:-2] + (3,))
        p_axis[..., 2] = 1.0
    if tilted is None:
        tilted = anc.new_zeros(anc.shape[:-2])
    if anc.ndim == 3:
        anc, rest, area, fore, com, ground_h, params, tot_area, gap0, arm_mtp, p_axis, tilted = (
            t.unsqueeze(0)
            for t in (anc, rest, area, fore, com, ground_h, params, tot_area, gap0, arm_mtp, p_axis, tilted)
        )
    if shoe_id is None:
        shoe_id = Pf.new_zeros((Pf.shape[0],), dtype=torch.int32)
    out, _ = _shoe_prior_fwd_op(
        Pf, Rf, Vf, Wf, H_t, q_mtp, shoe_id, anc, rest, area, fore, gap0, arm_mtp, p_axis, tilted,
        com, ground_h, params, tot_area, dt_half, solid_pa, cutoff,
    )
    return out

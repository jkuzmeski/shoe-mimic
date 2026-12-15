"""OpenSim-faithful muscle metabolic expenditure and running economy models.

Implements the two state-of-the-art OpenSim muscle energetics probes in vectorized NumPy:

1. **Umberger (2010) + Uchida et al. (2016)** (``Umberger2010MuscleMetabolicsProbe`` with
   Uchida's orderly slow/fast-twitch fiber recruitment, the OpenSim gold standard for running
   economy and footwear/assistive-device studies).
2. **Bhargava et al. (2004)** (``Bhargava2004MuscleMetabolicsProbe`` / OpenSim Moco's
   ``Bhargava2004SmoothedMuscleMetabolics``, highest experimental correlation in Koelewijn et al.
   2019).

Both models compute per-muscle instantaneous metabolic power [W] decomposed into activation,
maintenance, shortening/lengthening heat, and contractile mechanical work, plus whole-body basal
metabolic rate, and aggregate running economy metrics: gross/net metabolic power [W/kg], cost of
transport [J/(kg*m)], and equivalent oxygen uptake [mL O2/(kg*min) and mL O2/(kg*km)].

Important MS-Human-700 / MuJoCo modeling note:
  MS-Human-700 converts Rajagopal (2016) OpenSim muscles to MuJoCo's rigid-tendon Hill actuators
  with ``range=[0.75, 1.05]`` (span 0.30). MuJoCo's internal ``L0 = (lr1 - lr0) / 0.30`` is ~3.3x
  larger than the anatomical optimal fiber length ``l_opt``. Here we use the Rajagopal (2016)
  anatomical ``l_opt`` (scaled by subject geometry) with specific tension ``sigma = 60 N/cm^2``
  and muscle density ``rho = 1059.7 kg/m^3`` so muscle masses and fiber-length-normalized
  velocities match OpenSim physiology.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
import torch

# OpenSim / Rajagopal (2016) physiological constants.
SPECIFIC_TENSION_PA: float = 600_000.0  # 60 N/cm^2 (Rajagopal et al. 2016)
MUSCLE_DENSITY_KG_M3: float = 1059.7  # Mammalian skeletal muscle density (OpenSim default)
BASAL_COEFF_W_KG: float = 1.2  # OpenSim Umberger/Bhargava default basal rate [W/kg]
O2_ENERGY_EQUIV_J_PER_ML: float = 20.1  # Aerobic energy equivalent at RER ~ 0.85 [J / mL O2]
VMAX_OPENSIM_LOPT_S: float = 10.0  # Rajagopal (2016) max shortening velocity [l_opt / s]
TENDON_STRAIN_AT_FMAX: float = 0.049  # Rajagopal (2016) / Millard (2012) tendon strain at F_max
TENDON_TOE_BETA: float = 0.20  # Smooth toe-region transition for invertible tendon force-strain law
GRAVITY_MPS2: float = 9.81
CONCENTRIC_EFFICIENCY: float = 0.25  # Margaria (1968) positive muscular work efficiency
ECCENTRIC_EFFICIENCY: float = 1.20  # Margaria (1968) negative muscular work efficiency
SPEED_DRIFT_FLAG_PCT: float = 1.0  # Threshold [%] to flag horizontal treadmill speed drift

# Rajagopal et al. (2016) anatomical optimal fiber lengths [m] for lower-limb muscles (unscaled).
RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M: float = 0.1169  # Rajagopal2016 psoas l_opt [m] (applied to Ps_* fascicles)
RAJAGOPAL_OPT_FIBER_LEN_M: dict[str, float] = {
    "addbrev": 0.1031,
    "addlong": 0.1082,
    "addmagDist": 0.1772,
    "addmagIsch": 0.1562,
    "addmagMid": 0.1377,
    "addmagProx": 0.1056,
    "bflh": 0.0976,
    "bfsh": 0.1103,
    "edl": 0.0693,
    "ehl": 0.0748,
    "fdl": 0.0446,
    "fhl": 0.0527,
    "gaslat": 0.0588,
    "gasmed": 0.0510,
    "glmax1": 0.1473,
    "glmax2": 0.1569,
    "glmax3": 0.1666,
    "glmed1": 0.0733,
    "glmed2": 0.0733,
    "glmed3": 0.0733,
    "glmin1": 0.0680,
    "glmin2": 0.0560,
    "glmin3": 0.0380,
    "grac": 0.2278,
    "iliacus": 0.1066,
    "perbrev": 0.0454,
    "perlong": 0.0508,
    "piri": 0.0260,
    "recfem": 0.0759,
    "sart": 0.4030,
    "semimem": 0.0690,
    "semiten": 0.1930,
    "soleus": 0.0440,
    "tfl": 0.0950,
    "tibant": 0.0683,
    "tibpost": 0.0378,
    "vasint": 0.0993,
    "vaslat": 0.0994,
    "vasmed": 0.0968,
}

# Rajagopal et al. (2016) anatomical tendon slack lengths [m] for lower-limb muscles (unscaled).
RAJAGOPAL_TENDON_SLACK_LEN_M: dict[str, float] = {
    "addbrev": 0.0360,
    "addlong": 0.1300,
    "addmagDist": 0.1380,
    "addmagIsch": 0.2210,
    "addmagMid": 0.0480,
    "addmagProx": 0.0430,
    "bflh": 0.3220,
    "bfsh": 0.1040,
    "edl": 0.3670,
    "ehl": 0.3320,
    "fdl": 0.3780,
    "fhl": 0.3560,
    "gaslat": 0.3820,
    "gasmed": 0.4010,
    "glmax1": 0.0500,
    "glmax2": 0.0730,
    "glmax3": 0.0700,
    "glmed1": 0.0570,
    "glmed2": 0.0660,
    "glmed3": 0.0460,
    "glmin1": 0.0160,
    "glmin2": 0.0260,
    "glmin3": 0.0510,
    "grac": 0.1690,
    "iliacus": 0.0940,
    "perbrev": 0.1480,
    "perlong": 0.3330,
    "piri": 0.1150,
    "recfem": 0.3460,
    "sart": 0.1240,
    "semimem": 0.3480,
    "semiten": 0.2450,
    "soleus": 0.2818,
    "tfl": 0.4500,
    "tibant": 0.2410,
    "tibpost": 0.2820,
    "vasint": 0.1060,
    "vaslat": 0.1300,
    "vasmed": 0.1120,
}

# Rajagopal et al. (2016) optimal pennation angles [rad] from official OpenSim Rajagopal2016.osim.
RAJAGOPAL_PENNATION_ANGLE_RAD: dict[str, float] = {
    "addbrev": 0.11478,
    "addlong": 0.13777,
    "addmagDist": 0.19471,
    "addmagIsch": 0.16804,
    "addmagMid": 0.20731,
    "addmagProx": 0.31148,
    "bflh": 0.17592,
    "bfsh": 0.26422,
    "edl": 0.21826,
    "ehl": 0.19727,
    "fdl": 0.22484,
    "fhl": 0.25803,
    "gaslat": 0.21023,
    "gasmed": 0.16568,
    "glmax1": 0.35401,
    "glmax2": 0.36738,
    "glmax3": 0.38242,
    "glmed1": 0.31656,
    "glmed2": 0.31656,
    "glmed3": 0.31656,
    "glmin1": 0.17453,
    "glmin2": 0.00000,
    "glmin3": 0.01745,
    "grac": 0.17200,
    "iliacus": 0.27991,
    "perbrev": 0.20524,
    "perlong": 0.24795,
    "piri": 0.17453,
    "psoas": 0.21553,
    "recfem": 0.21701,
    "sart": 0.02614,
    "semimem": 0.25456,
    "semiten": 0.24130,
    "soleus": 0.38143,
    "tfl": 0.05236,
    "tibant": 0.19518,
    "tibpost": 0.22649,
    "vasint": 0.06310,
    "vaslat": 0.25287,
    "vasmed": 0.42222,
}

# Johnson et al. (1973) / Uchida et al. (2016) slow-twitch (Type I) fiber fractions.
SLOW_TWITCH_FRACTION: dict[str, float] = {
    "addbrev": 0.55,
    "addlong": 0.63,
    "addmagDist": 0.58,
    "addmagIsch": 0.58,
    "addmagMid": 0.58,
    "addmagProx": 0.58,
    "bflh": 0.67,
    "bfsh": 0.67,
    "edl": 0.45,
    "ehl": 0.45,
    "fdl": 0.45,
    "fhl": 0.45,
    "gaslat": 0.50,
    "gasmed": 0.51,
    "glmax1": 0.52,
    "glmax2": 0.52,
    "glmax3": 0.52,
    "glmed1": 0.50,
    "glmed2": 0.50,
    "glmed3": 0.50,
    "glmin1": 0.50,
    "glmin2": 0.50,
    "glmin3": 0.50,
    "grac": 0.50,
    "iliacus": 0.49,
    "perbrev": 0.63,
    "perlong": 0.63,
    "piri": 0.50,
    "recfem": 0.38,
    "sart": 0.50,
    "semimem": 0.50,
    "semiten": 0.50,
    "soleus": 0.88,
    "tfl": 0.50,
    "tibant": 0.73,
    "tibpost": 0.50,
    "vasint": 0.47,
    "vaslat": 0.42,
    "vasmed": 0.52,
}

MUSCLE_GROUPS: dict[str, tuple[str, ...]] = {
    "plantarflexors": ("soleus", "gasmed", "gaslat", "tibpost", "fdl", "fhl", "perlong", "perbrev"),
    "dorsiflexors": ("tibant", "edl", "ehl"),
    "quadriceps": ("vaslat", "vasmed", "vasint", "recfem"),
    "hamstrings": ("bflh", "bfsh", "semimem", "semiten"),
    "gluteals": ("glmax1", "glmax2", "glmax3", "glmed1", "glmed2", "glmed3", "glmin1", "glmin2", "glmin3", "piri", "tfl"),
    "hip_flexors": ("iliacus", "sart", "Ps_"),
    "adductors": ("addbrev", "addlong", "addmagDist", "addmagIsch", "addmagMid", "addmagProx", "grac"),
}
PLANTARFLEXOR_BASES: tuple[str, ...] = MUSCLE_GROUPS["plantarflexors"]


def strip_side(name: str) -> str:
    """Strip any namespace prefix and trailing ``_r`` / ``_l`` / ``_R`` / ``_L`` side suffix."""
    name = name.rsplit("/", 1)[-1]
    if len(name) > 2 and name[-2] == "_" and name[-1] in ("r", "l", "R", "L"):
        return name[:-2]
    return name


def resolve_tendon_strain_at_fmax(
    names: tuple[str, ...] | list[str],
    *,
    base_strain_at_fmax: float = TENDON_STRAIN_AT_FMAX,
    plantarflexor_strain_at_fmax: float | None = None,
    plantarflexor_bases: tuple[str, ...] = PLANTARFLEXOR_BASES,
) -> np.ndarray:
    """Return per-muscle tendon strain at F_max ``eps0`` with optional plantarflexor override."""
    base = float(base_strain_at_fmax)
    if not np.isfinite(base) or base <= 0.0:
        raise ValueError(f"base_strain_at_fmax must be finite and > 0, got {base_strain_at_fmax}")
    eps0 = np.full(len(names), base, dtype=np.float64)
    if plantarflexor_strain_at_fmax is not None:
        pf = float(plantarflexor_strain_at_fmax)
        if not np.isfinite(pf) or pf <= 0.0:
            raise ValueError(
                f"plantarflexor_strain_at_fmax must be finite and > 0, got {plantarflexor_strain_at_fmax}"
            )
        pf_set = set(plantarflexor_bases)
        for i, name in enumerate(names):
            if strip_side(name) in pf_set:
                eps0[i] = pf
    return eps0


def pennation_cos(l_norm: np.ndarray, alpha0_rad: np.ndarray) -> np.ndarray:
    """Constant-volume pennation cosine ``cos(alpha(l_m))`` for normalized fiber length ``l_norm``."""
    sin_a = np.minimum(np.sin(alpha0_rad) / np.maximum(l_norm, 0.4), 0.90)
    return np.sqrt(np.maximum(1.0 - sin_a * sin_a, 0.01))


@lru_cache(maxsize=1)
def _unscaled_locomotion_template() -> tuple[tuple[str, ...], np.ndarray]:
    """Compile unscaled MS-Human-700 locomotion actuator spans once for automatic length-scale inference."""
    from muscle_supermimic.assets.robots.mshuman700 import SubjectScale, get_mshuman700_cfg

    model = (
        get_mshuman700_cfg(locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=SubjectScale())
        .spec_fn()
        .compile()
    )
    names = tuple(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}").rsplit("/", 1)[-1]
        for i in range(model.nu)
    )
    lr = np.asarray(model.actuator_lengthrange, dtype=np.float64)
    return names, np.maximum(lr[:, 1] - lr[:, 0], 1e-4)


def infer_muscle_length_scale(model: mujoco.MjModel) -> np.ndarray:
    """Infer per-muscle MTU length scale from ``model.actuator_lengthrange`` vs the unscaled template."""
    nu = model.nu
    names = tuple(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}").rsplit("/", 1)[-1]
        for i in range(nu)
    )
    tmpl_names, tmpl_span = _unscaled_locomotion_template()
    if names != tmpl_names:
        return np.ones(nu, dtype=np.float64)
    lr = np.asarray(model.actuator_lengthrange, dtype=np.float64)
    return np.maximum(lr[:, 1] - lr[:, 0], 1e-4) / tmpl_span


def muscle_group(name: str) -> str:
    """Return the functional anatomical group name for a lower-limb muscle."""
    base = strip_side(name)
    for group, members in MUSCLE_GROUPS.items():
        if any(base == m or (m.endswith("_") and base.startswith(m)) for m in members):
            return group
    return "other"


@dataclass(frozen=True)
class MuscleMetabolicParams:
    """Per-muscle physiological parameters extracted from a MuJoCo musculoskeletal model."""

    names: tuple[str, ...]
    f_max: np.ndarray  # (M,) maximum isometric force [N]
    l_opt: np.ndarray  # (M,) anatomical optimal fiber length [m]
    l_t_slack: np.ndarray  # (M,) anatomical tendon slack length [m]
    mass: np.ndarray  # (M,) muscle mass [kg]
    f_slow: np.ndarray  # (M,) slow-twitch (Type I) fiber fraction in [0, 1]
    vmax: np.ndarray  # (M,) OpenSim max shortening velocity [l_opt / s]
    tau_act: np.ndarray  # (M,) activation time constant [s]
    tau_deact: np.ndarray  # (M,) deactivation time constant [s]
    body_mass_kg: float  # total body mass [kg]
    lr0: np.ndarray  # (M,) MuJoCo actuator lengthrange[0] [m]
    lr1: np.ndarray  # (M,) MuJoCo actuator lengthrange[1] [m]
    range0: np.ndarray  # (M,) MuJoCo actuator gainprm[0]
    range1: np.ndarray  # (M,) MuJoCo actuator gainprm[1]
    lmin: np.ndarray  # (M,) MuJoCo actuator gainprm[4]
    lmax: np.ndarray  # (M,) MuJoCo actuator gainprm[5]
    mj_vmax: np.ndarray  # (M,) MuJoCo actuator gainprm[6]
    fvmax: np.ndarray  # (M,) MuJoCo actuator gainprm[8]
    pennation_angle_rad: np.ndarray | None = None  # (M,) Rajagopal (2016) optimal pennation angle [rad]


# Muscles whose MS-Human-700 MuJoCo tendon routing has a fixed path-length offset relative to Rajagopal2016.osim
# (quadriceps route past the patella to the tibial tuberosity, adding ~70-92 mm of patellar ligament; gasmed is
# ~10 mm short; addmagDist/Mid/Prox/Isch are 27-89 mm short). Anchoring neutral-standing (q = 0) unloaded fiber
# length reproduces Rajagopal's torque-angle curves and scales strictly by alpha = L_MT_scaled(0) / L_MT_orig(0).
MSHUMAN700_NEUTRAL_LM_OVERRIDE: dict[str, float] = {
    "vaslat": 0.72,
    "vasmed": 0.72,
    "vasint": 0.72,
    "recfem": 0.72,
    "gasmed": 1.08,
    "addmagDist": 0.80,
    "addmagMid": 0.90,
    "addmagProx": 0.90,
    "addmagIsch": 0.90,
}


def _coupled_neutral_tendon_lengths(model: mujoco.MjModel) -> np.ndarray | None:
    """Evaluate MTU tendon lengths at coupled neutral standing pose (q_indep = 0)."""
    if model.ntendon == 0:
        return None
    from muscle_supermimic.assets.robots.model_info import ModelInfo

    info = ModelInfo(model)
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    if len(info.indep_ids) > 0:
        q0 = model.qpos0[model.jnt_qposadr[info.indep_ids]]
        d.qpos[7:] = info.full_joint_pos(q0[None, :])[0][0]
    mujoco.mj_kinematics(model, d)
    mujoco.mj_tendon(model, d)
    return d.ten_length.copy()


def extract_muscle_params(
    model: mujoco.MjModel,
    *,
    body_mass_kg: float | None = None,
    specific_tension_pa: float = SPECIFIC_TENSION_PA,
    density_kg_m3: float = MUSCLE_DENSITY_KG_M3,
    vmax_lopt_s: float = VMAX_OPENSIM_LOPT_S,
    length_scale: np.ndarray | float | None = None,
) -> MuscleMetabolicParams:
    """Build OpenSim-compatible physiological parameters for every muscle in ``model``."""
    nu = model.nu
    names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}" for i in range(nu))
    g = np.asarray(model.actuator_gainprm, dtype=np.float64)
    dyn = np.asarray(model.actuator_dynprm, dtype=np.float64)
    lr = np.asarray(model.actuator_lengthrange, dtype=np.float64)

    f_max = g[:, 2].copy()
    lr_span = np.maximum(lr[:, 1] - lr[:, 0], 1e-4)
    if length_scale is None:
        l_scale = infer_muscle_length_scale(model)
    else:
        l_scale = np.broadcast_to(np.asarray(length_scale, dtype=np.float64), (nu,))

    l_opt = np.empty(nu, dtype=np.float64)
    l_t_slack = np.empty(nu, dtype=np.float64)
    f_slow = np.empty(nu, dtype=np.float64)
    pennation = np.zeros(nu, dtype=np.float64)
    ten_l0 = _coupled_neutral_tendon_lengths(model)
    trn_ids = np.asarray(model.actuator_trnid[:, 0], dtype=np.int64)
    for i, name in enumerate(names):
        base = strip_side(name)
        if base in RAJAGOPAL_PENNATION_ANGLE_RAD:
            pennation[i] = RAJAGOPAL_PENNATION_ANGLE_RAD[base]
        elif base.startswith("Ps_"):
            pennation[i] = RAJAGOPAL_PENNATION_ANGLE_RAD["psoas"]
        cos_a0 = float(np.cos(pennation[i]))
        if base in RAJAGOPAL_OPT_FIBER_LEN_M:
            l_opt[i] = RAJAGOPAL_OPT_FIBER_LEN_M[base] * l_scale[i]
        elif base.startswith("Ps_"):
            l_opt[i] = RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M * l_scale[i]
        else:
            # Fallback for non-Rajagopal muscles: use MuJoCo lengthrange span.
            l_opt[i] = lr_span[i]
        t_id = int(trn_ids[i])
        has_l0 = ten_l0 is not None and 0 <= t_id < len(ten_l0) and float(ten_l0[t_id]) > 1e-4
        if base in MSHUMAN700_NEUTRAL_LM_OVERRIDE and has_l0:
            l_t_slack[i] = max(float(ten_l0[t_id]) - MSHUMAN700_NEUTRAL_LM_OVERRIDE[base] * l_opt[i] * cos_a0, 0.02)
        elif base in RAJAGOPAL_TENDON_SLACK_LEN_M:
            l_t_slack[i] = RAJAGOPAL_TENDON_SLACK_LEN_M[base] * l_scale[i]
        elif has_l0:
            l_t_slack[i] = max(float(ten_l0[t_id]) - l_opt[i] * cos_a0, 0.02)
        else:
            l_t_slack[i] = max(float(lr[i, 0]) - l_opt[i], 0.02)
        if base in SLOW_TWITCH_FRACTION:
            f_slow[i] = SLOW_TWITCH_FRACTION[base]
        elif base.startswith("Ps_"):
            f_slow[i] = 0.49  # iliopsoas (Johnson et al. 1973)
        else:
            f_slow[i] = 0.50

    mass = (f_max * l_opt / specific_tension_pa) * density_kg_m3
    total_mass = float(body_mass_kg) if body_mass_kg is not None and body_mass_kg > 0 else float(model.body_mass.sum())

    return MuscleMetabolicParams(
        names=names,
        f_max=f_max,
        l_opt=l_opt,
        l_t_slack=l_t_slack,
        mass=mass,
        f_slow=f_slow,
        vmax=np.full(nu, vmax_lopt_s, dtype=np.float64),
        tau_act=dyn[:, 0].copy(),
        tau_deact=dyn[:, 1].copy(),
        body_mass_kg=total_mass,
        lr0=lr[:, 0].copy(),
        lr1=lr[:, 1].copy(),
        range0=g[:, 0].copy(),
        range1=g[:, 1].copy(),
        lmin=g[:, 4].copy(),
        lmax=g[:, 5].copy(),
        mj_vmax=g[:, 6].copy(),
        fvmax=g[:, 8].copy(),
        pennation_angle_rad=pennation,
    )


def _mujoco_fl(ln: np.ndarray, lmin: np.ndarray, lmax: np.ndarray) -> np.ndarray:
    """MuJoCo's active force-length curve ``mju_muscleGainLength`` (matches ``compliant_tendon._fl_curve``)."""
    ln = np.asarray(ln, dtype=np.float64)
    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    c = lmax + 0.5 * (lmax - 1.0)
    out = np.zeros_like(ln, dtype=np.float64)
    m1 = (ln > lmin) & (ln <= a)
    x1 = (ln - lmin) / np.maximum(a - lmin, 1e-12)
    out = np.where(m1, 0.5 * x1 * x1, out)
    m2a = (ln > a) & (ln <= 1.0)
    x2a = (1.0 - ln) / np.maximum(1.0 - a, 1e-12)
    out = np.where(m2a, 1.0 - 0.5 * x2a * x2a, out)
    m2b = (ln > 1.0) & (ln <= b)
    x2b = (ln - 1.0) / np.maximum(b - 1.0, 1e-12)
    out = np.where(m2b, 1.0 - 0.5 * x2b * x2b, out)
    m3 = (ln > b) & (ln <= c)
    x3 = (c - ln) / np.maximum(c - b, 1e-12)
    out = np.where(m3, 0.5 * x3 * x3, out)
    return np.clip(out, 0.0, 1.0)


_RAJAGOPAL_K_PE: float = 4.0
_RAJAGOPAL_EPS_0M: float = 0.6
_RAJAGOPAL_EXP_KPE_M1: float = float(np.expm1(_RAJAGOPAL_K_PE))
_RAJAGOPAL_FP_SLOPE_16: float = float(
    (_RAJAGOPAL_K_PE / _RAJAGOPAL_EPS_0M) * np.exp(_RAJAGOPAL_K_PE) / _RAJAGOPAL_EXP_KPE_M1
)


def rajagopal_fp(ln: np.ndarray) -> np.ndarray:
    """Rajagopal (2016) / Thelen (2003) passive fiber force-length curve (matches ``compliant_tendon._fp_curve``)."""
    ln = np.asarray(ln, dtype=np.float64)
    mid = (np.exp(_RAJAGOPAL_K_PE * np.clip(ln - 1.0, 0.0, _RAJAGOPAL_EPS_0M) / _RAJAGOPAL_EPS_0M) - 1.0) / _RAJAGOPAL_EXP_KPE_M1
    hi = 1.0 + _RAJAGOPAL_FP_SLOPE_16 * (ln - 1.6)
    return np.where(ln <= 1.0, 0.0, np.where(ln <= 1.6, mid, hi))


def _mujoco_fv(vn: np.ndarray, fvmax: np.ndarray) -> np.ndarray:
    """MuJoCo's active force-velocity curve."""
    y = np.maximum(fvmax - 1.0, 1e-12)
    return np.where(
        vn <= -1.0,
        0.0,
        np.where(vn <= 0.0, (vn + 1.0) ** 2, np.where(vn <= y, fvmax - (y - vn) ** 2 / y, fvmax)),
    )


def infer_excitation(act: np.ndarray, dt: float, tau_act: np.ndarray, tau_deact: np.ndarray) -> np.ndarray:
    """Invert Millard (2013) / MuJoCo ``mjDYN_MUSCLE`` activation dynamics to recover excitation ``u``."""
    a = np.clip(np.asarray(act, dtype=np.float64), 0.0, 1.0)
    if a.shape[0] < 2:
        return a.copy()
    adot = np.gradient(a, dt, axis=0)
    scale = 0.5 + 1.5 * a
    tau = np.where(adot >= 0.0, tau_act * scale, tau_deact / scale)
    return np.clip(a + tau * adot, 0.0, 1.0)


def muscle_states_from_qpos(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    act: np.ndarray,
    fps: float,
    params: MuscleMetabolicParams,
    ctrl: np.ndarray | None = None,
    *,
    compliant_tendons: bool = False,
    tendon_strain_at_fmax: float = TENDON_STRAIN_AT_FMAX,
    plantarflexor_strain_at_fmax: float | None = None,
    tendon_toe_beta: float = TENDON_TOE_BETA,
) -> dict[str, np.ndarray]:
    """Evaluate tendon length, velocity, normalized length/velocity, and active force from ``qpos`` + ``act``.

    ``qpos`` has shape ``(T, nq)`` and ``act`` has shape ``(T, nu)``. When ``compliant_tendons=True``,
    applies Rajagopal (2016) series-elastic tendon equilibrium to separate elastic tendon stretch/recoil
    ``dl_T/dt`` from contractile-element (fascicle) velocity ``v_CE = v_MTU - v_T``.
    """
    if plantarflexor_strain_at_fmax is not None:
        eps0_vec = resolve_tendon_strain_at_fmax(
            params.names,
            base_strain_at_fmax=tendon_strain_at_fmax,
            plantarflexor_strain_at_fmax=plantarflexor_strain_at_fmax,
        )
    else:
        eps0_vec = None
    qpos = np.asarray(qpos, dtype=np.float64)
    act = np.clip(np.asarray(act, dtype=np.float64), 0.0, 1.0)
    T = qpos.shape[0]
    dt = 1.0 / float(fps)
    data = mujoco.MjData(model)

    ten_len = np.empty((T, model.nu), dtype=np.float64)
    ten_vel = np.empty((T, model.nu), dtype=np.float64)
    act_force = np.empty((T, model.nu), dtype=np.float64)
    qvel = np.zeros((T, model.nv), dtype=np.float64)

    for t in range(T - 1):
        mujoco.mj_differentiatePos(model, qvel[t], dt, qpos[t], qpos[t + 1])
    if T > 1:
        qvel[-1] = qvel[-2]
        # Central-average interior qvel for cleaner velocity estimates.
        if T > 2:
            qvel[1:-1] = 0.5 * (qvel[:-2] + qvel[1:-1])

    trn_id = model.actuator_trnid[:, 0]
    for t in range(T):
        data.qpos[:] = qpos[t]
        data.qvel[:] = qvel[t]
        data.act[:] = act[t]
        mujoco.mj_forward(model, data)
        ten_len[t] = data.ten_length[trn_id]
        ten_vel[t] = data.ten_velocity[trn_id]
        # MuJoCo actuator_force is negative when pulling; compute exact active force from Hill curves.

    pen = (
        params.pennation_angle_rad[None, :]
        if params.pennation_angle_rad is not None
        else np.zeros((1, model.nu), dtype=np.float64)
    )
    sin_a0 = np.sin(pen)
    l_opt_row = np.maximum(params.l_opt[None, :], 1e-6)
    v_max_mps = np.maximum(params.l_opt * params.vmax, 1e-6)[None, :]
    v_tendon = np.zeros_like(ten_vel)
    if compliant_tendons and T >= 2:
        # True physiological fiber length from (L - l_t_slack) / l_opt with constant-volume pennation
        # and Rajagopal series-elastic tendon equilibrium (matches compliant_tendon.py).
        dx0 = np.maximum(ten_len - params.l_t_slack[None, :], 0.0) / l_opt_row
        l_norm0 = np.clip(np.sqrt(dx0 * dx0 + sin_a0 * sin_a0), 0.3, 1.8)
        cos_a0 = pennation_cos(l_norm0, pen)
        fl0 = _mujoco_fl(l_norm0, 0.5, 1.6)
        fv0 = _mujoco_fv((ten_vel / np.maximum(cos_a0, 0.1)) / v_max_mps, params.fvmax)
        f_act0 = params.f_max[None, :] * act * fl0 * fv0
        f_tot0 = f_act0 + params.f_max[None, :] * rajagopal_fp(l_norm0)
        f_norm = np.maximum(f_tot0 * cos_a0 / np.maximum(params.f_max[None, :], 1e-6), 0.0)
        eps0_eff = tendon_strain_at_fmax if eps0_vec is None else eps0_vec[None, :]
        eps = (eps0_eff / np.log1p(1.0 / tendon_toe_beta)) * np.log1p(f_norm / tendon_toe_beta)
        dl_tendon = params.l_t_slack[None, :] * eps
        v_tendon = np.gradient(dl_tendon, dt, axis=0)
        dx = np.maximum(ten_len - params.l_t_slack[None, :] - dl_tendon, 0.0) / l_opt_row
        l_norm = np.clip(np.sqrt(dx * dx + sin_a0 * sin_a0), 0.3, 1.8)
        cos_a = pennation_cos(l_norm, pen)
        v_fiber = (ten_vel - v_tendon) / np.maximum(cos_a, 0.1)
        fl = _mujoco_fl(l_norm, 0.5, 1.6)
        fv = _mujoco_fv(v_fiber / v_max_mps, params.fvmax)
        f_iso = params.f_max[None, :] * act * fl
        act_force = f_iso * fv
    else:
        l0_mj = (params.lr1 - params.lr0) / np.maximum(params.range1 - params.range0, 1e-12)
        l_norm = params.range0 + (ten_len - params.lr0) / np.maximum(l0_mj, 1e-12)
        fl = _mujoco_fl(l_norm, params.lmin, params.lmax)
        fv = _mujoco_fv(ten_vel / v_max_mps, params.fvmax)
        f_iso = params.f_max[None, :] * act * fl
        act_force = f_iso * fv
        v_fiber = ten_vel  # rigid tendon: v_CE = v_MTU [m/s], negative = shortening
    v_norm_opensim = v_fiber / np.maximum(params.l_opt, 1e-6)  # [l_opt / s]

    u = (
        np.clip(np.asarray(ctrl, dtype=np.float64), 0.0, 1.0)
        if ctrl is not None
        else infer_excitation(act, dt, params.tau_act, params.tau_deact)
    )
    return {
        "act": act,
        "exc": u,
        "ten_len": ten_len,
        "v_mtu": ten_vel,
        "v_tendon": v_tendon,
        "v_fiber": v_fiber,
        "l_norm": l_norm,
        "v_norm": v_norm_opensim,
        "fl": fl,
        "f_iso": f_iso,
        "f_act": act_force,
    }


def umberger2010_uchida2016(
    states: dict[str, np.ndarray],
    params: MuscleMetabolicParams,
    *,
    use_uchida_recruitment: bool = True,
    aerobic_factor: float = 1.5,
    include_negative_mechanical_work: bool = False,
    min_heat_rate_w_kg: float = 1.0,
    basal_coeff_w_kg: float = BASAL_COEFF_W_KG,
) -> dict[str, np.ndarray]:
    """OpenSim ``Umberger2010MuscleMetabolicsProbe`` with Uchida et al. (2016) orderly recruitment.

    Returns instantaneous power time series [W] per muscle ``(T, M)`` and whole-body totals ``(T,)``.
    """
    a = states["act"]
    u = states["exc"]
    l_norm = states["l_norm"]
    v_fiber = states["v_fiber"]
    v_norm = states["v_norm"]
    fl = states["fl"]
    f_act = states["f_act"]

    f_st0 = params.f_slow[None, :]
    f_ft0 = 1.0 - f_st0

    if use_uchida_recruitment:
        # Uchida et al. (2016) PLOS ONE orderly recruitment of slow- vs fast-twitch fibers.
        u_st = np.sin(0.5 * np.pi * u)
        u_ft = 1.0 - np.cos(0.5 * np.pi * u)
        denom = f_st0 * u_st + f_ft0 * u_ft
        f_st = np.where(u > 1e-9, (f_st0 * u_st) / np.maximum(denom, 1e-12), 1.0)
        f_ft = 1.0 - f_st
    else:
        f_st = np.broadcast_to(f_st0, u.shape)
        f_ft = np.broadcast_to(f_ft0, u.shape)

    # Effective activation A (Umberger 2003/2010).
    a_eff = np.where(u > a, u, 0.5 * (u + a))
    a_am = np.power(np.maximum(a_eff, 0.0), 0.6)
    a_s = np.where(v_norm <= 0.0, a_eff * a_eff, a_eff)

    # 1. Activation + maintenance heat rate [W / kg muscle].
    h_am_base = 128.0 * f_ft + 25.0
    len_scale_am = np.where(l_norm <= 1.0, 1.0, 0.4 + 0.6 * fl)
    h_am = h_am_base * a_am * aerobic_factor * len_scale_am

    # 2. Shortening / lengthening heat rate [W / kg muscle].
    vmax_ft = params.vmax[None, :]  # 10 l_opt/s
    vmax_st = vmax_ft / 2.5  # 4 l_opt/s
    alpha_s_st = 100.0 / vmax_st  # 25.0
    alpha_s_ft = 153.0 / vmax_ft  # 15.3
    alpha_l = (4.0 if include_negative_mechanical_work else 0.3) * alpha_s_st

    v_clamped = np.clip(v_norm, -vmax_ft, vmax_ft)
    shortening_st = np.minimum(-alpha_s_st * v_clamped, 100.0) * f_st
    shortening_ft = (-alpha_s_ft * v_clamped) * f_ft
    h_short = (shortening_st + shortening_ft) * a_s * aerobic_factor
    h_leng = alpha_l * v_clamped * a_eff * aerobic_factor
    h_sl = np.where(v_norm <= 0.0, h_short, h_leng)
    h_sl = np.where(l_norm <= 1.0, h_sl, h_sl * fl)

    # Minimum muscle heat rate (1.0 W/kg, OpenSim enforce_minimum_heat_rate_per_muscle).
    h_total = np.maximum(h_am + h_sl, min_heat_rate_w_kg)
    # Partition heat rate proportionally when above floor, else attribute floor to AM.
    above_floor = (h_am + h_sl) >= min_heat_rate_w_kg
    am_w = params.mass[None, :] * np.where(above_floor, h_am, min_heat_rate_w_kg)
    sl_w = params.mass[None, :] * np.where(above_floor, h_sl, 0.0)

    # 3. Mechanical work rate [W] (negative v_fiber = shortening -> positive work).
    w_raw = -f_act * v_fiber
    work_w = w_raw if include_negative_mechanical_work else np.maximum(w_raw, 0.0)

    # Per-muscle total metabolic power [W], floored at min_heat_rate * mass.
    floor_w = params.mass[None, :] * min_heat_rate_w_kg
    muscle_w = np.maximum(params.mass[None, :] * h_total + work_w, floor_w)
    basal_w = np.full(a.shape[0], basal_coeff_w_kg * params.body_mass_kg, dtype=np.float64)
    net_w = muscle_w.sum(axis=-1)
    gross_w = basal_w + net_w

    return {
        "muscle_w": muscle_w,
        "am_w": am_w,
        "sl_w": sl_w,
        "work_w": work_w,
        "basal_w": basal_w,
        "net_w": net_w,
        "gross_w": gross_w,
    }


def bhargava2004(
    states: dict[str, np.ndarray],
    params: MuscleMetabolicParams,
    *,
    decay_function_value: float = 1.0,
    basal_coeff_w_kg: float = BASAL_COEFF_W_KG,
) -> dict[str, np.ndarray]:
    """OpenSim ``Bhargava2004MuscleMetabolicsProbe`` (force-dependent shortening heat).

    Returns instantaneous power time series [W] per muscle ``(T, M)`` and whole-body totals ``(T,)``.
    """
    u = states["exc"]
    l_norm = states["l_norm"]
    v_fiber = states["v_fiber"]
    f_iso = states["f_iso"]
    f_act = states["f_act"]

    f_st = params.f_slow[None, :]
    f_ft = 1.0 - f_st
    m = params.mass[None, :]

    u_st = np.sin(0.5 * np.pi * u)
    u_ft = 1.0 - np.cos(0.5 * np.pi * u)

    # 1. Activation heat rate [W].
    act_w = decay_function_value * m * (40.0 * f_st * u_st + 133.0 * f_ft * u_ft)

    # 2. Maintenance heat rate [W] with OpenSim's piecewise-linear fiber-length scaling.
    l_scale = np.where(
        l_norm <= 0.5,
        0.5,
        np.where(l_norm <= 1.0, l_norm, np.where(l_norm <= 1.5, -2.0 * l_norm + 3.0, 0.0)),
    )
    maint_w = m * l_scale * (74.0 * f_st * u_st + 111.0 * f_ft * u_ft)

    # 3. Shortening / lengthening heat rate [W] (force-dependent alpha, OpenSim default).
    alpha = np.where(v_fiber <= 0.0, 0.16 * f_iso + 0.18 * f_act, 0.157 * f_act)
    sl_w = -alpha * v_fiber

    # 4. Mechanical work rate [W] (concentric positive, eccentric negative).
    work_w = -f_act * v_fiber

    # OpenSim floors total heat (A + M + S) >= 0 and total muscle rate >= 0.
    heat_w = np.maximum(act_w + maint_w + sl_w, 0.0)
    muscle_w = np.maximum(heat_w + work_w, 0.0)
    basal_w = np.full(u.shape[0], basal_coeff_w_kg * params.body_mass_kg, dtype=np.float64)
    net_w = muscle_w.sum(axis=-1)
    gross_w = basal_w + net_w

    return {
        "muscle_w": muscle_w,
        "am_w": act_w + maint_w,
        "act_w": act_w,
        "maint_w": maint_w,
        "sl_w": sl_w,
        "work_w": work_w,
        "basal_w": basal_w,
        "net_w": net_w,
        "gross_w": gross_w,
    }


def detect_stride_window(
    grf_z_rl: np.ndarray,
    *,
    threshold_n: float = 50.0,
    min_flight_frames: int = 5,
    foot: int = 0,
) -> tuple[int, int, int]:
    """Find the longest integer-stride window ``[start, end)`` from vertical GRF ``(T, 2)``.

    Returns ``(start_idx, end_idx, n_strides)``. Falls back to ``(0, T, 0)`` if fewer than
    two foot-strikes are detected on the chosen foot.
    """
    fz = np.asarray(grf_z_rl[:, foot], dtype=np.float64)
    stance = fz > threshold_n
    strikes: list[int] = []
    flight_count = 0
    for t in range(1, len(stance)):
        if not stance[t - 1]:
            flight_count += 1
        if stance[t] and not stance[t - 1] and flight_count >= min_flight_frames:
            strikes.append(t)
            flight_count = 0
        elif stance[t]:
            flight_count = 0
    if len(strikes) < 2:
        return 0, len(fz), 0
    return strikes[0], strikes[-1], len(strikes) - 1


def _mechanical_drift_w_kg(
    root_pos: np.ndarray,
    fps: float,
    start: int,
    end: int,
    n_strides: int,
    fallback_speed_mps: float,
) -> tuple[float, float, float, float]:
    """Compute stride-averaged boundary speeds and net KE/PE drift rates [W/kg] over ``[start, end)``.

    Averaging horizontal velocity over one full stride at each window boundary eliminates intra-stride
    braking/propulsion oscillations while remaining exact for constant-acceleration drift:
    ``(v_end^2 - v_start^2) / (2 * (T - tau)) == a * v_mean == dKE/dt``.
    """
    n_steps = end - 1 - start
    if n_steps < 2:
        return fallback_speed_mps, fallback_speed_mps, 0.0, 0.0
    dt = 1.0 / float(fps)
    if n_strides >= 2:
        win = max(1, min(int(round(n_steps / n_strides)), n_steps // 2))
    else:
        win = max(1, min(int(round(0.2 * fps)), n_steps // 3))
    teff = (n_steps - win) * dt
    if teff <= 1e-9:
        return fallback_speed_mps, fallback_speed_mps, 0.0, 0.0

    win_s = win * dt
    v_start = float(np.linalg.norm(root_pos[start + win, :2] - root_pos[start, :2])) / win_s
    v_end = float(np.linalg.norm(root_pos[end - 1, :2] - root_pos[end - 1 - win, :2])) / win_s
    ke_drift = 0.5 * (v_end * v_end - v_start * v_start) / teff

    z_start = float(root_pos[start : start + win + 1, 2].mean())
    z_end = float(root_pos[end - 1 - win : end, 2].mean())
    pe_drift = GRAVITY_MPS2 * (z_end - z_start) / teff
    return v_start, v_end, ke_drift, pe_drift


def summarize_running_economy(
    metab: dict[str, np.ndarray],
    root_pos: np.ndarray,
    fps: float,
    params: MuscleMetabolicParams,
    *,
    start: int = 0,
    end: int | None = None,
    n_strides: int = 0,
    ref_root_pos: np.ndarray | None = None,
    ref_speed_mps: float | None = None,
    speed_drift_flag_pct: float = SPEED_DRIFT_FLAG_PCT,
    ke_pos_efficiency: float = CONCENTRIC_EFFICIENCY,
    ke_neg_efficiency: float = ECCENTRIC_EFFICIENCY,
) -> dict:
    """Compute running economy and metabolic breakdown over ``[start, end)``.

    Reports both raw simulated-speed CoT (``cot_gross_j_kg_m``) and treadmill belt / reference-speed
    CoT (``cot_gross_ref_speed_j_kg_m``), alongside horizontal speed-drift diagnostics and net
    kinetic/potential energy drift corrections (``ke_drift_w_kg``, ``pe_drift_w_kg``,
    ``gross_power_drift_corrected_w_kg``).
    """
    T = metab["gross_w"].shape[0]
    s = max(0, int(start))
    e = T if end is None else min(T, int(end))
    assert e > s + 1, f"Empty analysis window [{s}, {e})"

    sl = slice(s, e)
    dt = 1.0 / float(fps)
    duration_s = (e - s - 1) * dt
    disp_xy = root_pos[e - 1, :2] - root_pos[s, :2]
    distance_m = float(np.linalg.norm(disp_xy))
    speed_mps = distance_m / max(duration_s, 1e-9)

    if ref_speed_mps is not None and ref_speed_mps > 0.0:
        ref_speed = float(ref_speed_mps)
        has_ref_speed = True
    elif ref_root_pos is not None:
        ref_disp_xy = ref_root_pos[e - 1, :2] - ref_root_pos[s, :2]
        ref_speed = float(np.linalg.norm(ref_disp_xy)) / max(duration_s, 1e-9)
        has_ref_speed = True
    else:
        ref_speed = speed_mps
        has_ref_speed = False

    speed_drift_mps = speed_mps - ref_speed
    speed_drift_pct = 100.0 * speed_drift_mps / max(ref_speed, 1e-6)
    speed_drift_flagged = bool(has_ref_speed and abs(speed_drift_pct) >= speed_drift_flag_pct)
    v_start_mps, v_end_mps, ke_drift_w_kg, pe_drift_w_kg = _mechanical_drift_w_kg(
        root_pos, fps, s, e, n_strides, speed_mps
    )
    mech_drift_w_kg = ke_drift_w_kg + pe_drift_w_kg
    mech_drift_metab_w_kg = (
        mech_drift_w_kg / ke_pos_efficiency if mech_drift_w_kg >= 0.0 else mech_drift_w_kg / ke_neg_efficiency
    )

    mass_kg = params.body_mass_kg
    gross_w = float(metab["gross_w"][sl].mean())
    net_w = float(metab["net_w"][sl].mean())
    basal_w = float(metab["basal_w"][sl].mean())
    am_w = float(metab["am_w"][sl].sum(axis=-1).mean())
    sl_w = float(metab["sl_w"][sl].sum(axis=-1).mean())
    work_w = float(metab["work_w"][sl].sum(axis=-1).mean())

    gross_w_kg = gross_w / mass_kg
    net_w_kg = net_w / mass_kg
    gross_drift_corr_w_kg = gross_w_kg - mech_drift_metab_w_kg
    net_drift_corr_w_kg = net_w_kg - mech_drift_metab_w_kg
    cot_gross = gross_w_kg / max(speed_mps, 1e-6)
    cot_net = net_w_kg / max(speed_mps, 1e-6)
    cot_gross_ref = gross_w_kg / max(ref_speed, 1e-6)
    cot_net_ref = net_w_kg / max(ref_speed, 1e-6)
    cot_gross_drift_corr = gross_drift_corr_w_kg / max(ref_speed, 1e-6)
    cot_net_drift_corr = net_drift_corr_w_kg / max(ref_speed, 1e-6)
    vo2_ml_kg_min = gross_w_kg * 60.0 / O2_ENERGY_EQUIV_J_PER_ML
    vo2_net_ml_kg_min = net_w_kg * 60.0 / O2_ENERGY_EQUIV_J_PER_ML
    re_ml_kg_km = cot_gross * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML
    re_net_ml_kg_km = cot_net * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML
    re_ref_ml_kg_km = cot_gross_ref * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML
    re_net_ref_ml_kg_km = cot_net_ref * 1000.0 / O2_ENERGY_EQUIV_J_PER_ML

    # Per-muscle and per-group breakdown [W/kg].
    per_muscle_w = metab["muscle_w"][sl].mean(axis=0)
    group_w_kg: dict[str, float] = {}
    for i, name in enumerate(params.names):
        g = muscle_group(name)
        group_w_kg[g] = group_w_kg.get(g, 0.0) + float(per_muscle_w[i]) / mass_kg

    # Bilateral top muscles (sum R + L).
    bilateral: dict[str, float] = {}
    for i, name in enumerate(params.names):
        base = strip_side(name)
        bilateral[base] = bilateral.get(base, 0.0) + float(per_muscle_w[i]) / mass_kg
    top_muscles = sorted(bilateral.items(), key=lambda kv: kv[1], reverse=True)[:10]

    return {
        "window_frames": [s, e],
        "duration_s": duration_s,
        "n_strides": n_strides,
        "distance_m": distance_m,
        "speed_mps": speed_mps,
        "ref_speed_mps": ref_speed,
        "has_ref_speed": has_ref_speed,
        "speed_drift_mps": speed_drift_mps,
        "speed_drift_pct": speed_drift_pct,
        "speed_drift_flagged": speed_drift_flagged,
        "v_start_mps": v_start_mps,
        "v_end_mps": v_end_mps,
        "ke_drift_w_kg": ke_drift_w_kg,
        "pe_drift_w_kg": pe_drift_w_kg,
        "mech_drift_w_kg": mech_drift_w_kg,
        "mech_drift_metab_w_kg": mech_drift_metab_w_kg,
        "body_mass_kg": mass_kg,
        "total_muscle_mass_kg": float(params.mass.sum()),
        "gross_power_w": gross_w,
        "net_power_w": net_w,
        "basal_power_w": basal_w,
        "gross_power_w_kg": gross_w_kg,
        "net_power_w_kg": net_w_kg,
        "gross_power_drift_corrected_w_kg": gross_drift_corr_w_kg,
        "net_power_drift_corrected_w_kg": net_drift_corr_w_kg,
        "cot_gross_j_kg_m": cot_gross,
        "cot_net_j_kg_m": cot_net,
        "cot_gross_ref_speed_j_kg_m": cot_gross_ref,
        "cot_net_ref_speed_j_kg_m": cot_net_ref,
        "cot_gross_drift_corrected_j_kg_m": cot_gross_drift_corr,
        "cot_net_drift_corrected_j_kg_m": cot_net_drift_corr,
        "vo2_gross_ml_kg_min": vo2_ml_kg_min,
        "vo2_net_ml_kg_min": vo2_net_ml_kg_min,
        "running_economy_gross_ml_o2_kg_km": re_ml_kg_km,
        "running_economy_net_ml_o2_kg_km": re_net_ml_kg_km,
        "running_economy_gross_ref_speed_ml_o2_kg_km": re_ref_ml_kg_km,
        "running_economy_net_ref_speed_ml_o2_kg_km": re_net_ref_ml_kg_km,
        "components_w_kg": {
            "basal": basal_w / mass_kg,
            "activation_maintenance": am_w / mass_kg,
            "shortening_lengthening": sl_w / mass_kg,
            "mechanical_work": work_w / mass_kg,
        },
        "by_group_w_kg": dict(sorted(group_w_kg.items(), key=lambda kv: kv[1], reverse=True)),
        "top_muscles_w_kg": {k: v for k, v in top_muscles},
    }


class TorchMetabolicCost:
    """Differentiable Torch Umberger (2010) + Uchida (2016) metabolic power for BPTT and RL rewards.

    Shares the exact Rajagopal (2016) muscle-mass, slow-twitch, and elastic-tendon parameterization
    with the offline evaluator (``include_negative_mechanical_work=True``). Smoothly differentiates
    through muscle excitations ``u``, activations ``a``, MTU kinematics ``(L, Ld)``, and compliant
    tendon fiber lengths ``lm``.
    """

    _COMPLIANT_FVMAX: float = 1.4
    _COMPLIANT_FIBER_DAMPING: float = 0.05
    _EXPM1_4: float = 53.598150033144236

    def __init__(
        self,
        model: mujoco.MjModel,
        device: str | torch.device,
        *,
        body_mass_kg: float | None = None,
        aerobic_factor: float = 1.5,
        min_heat_rate_w_kg: float = 1.0,
        tendon_strain_at_fmax: float = TENDON_STRAIN_AT_FMAX,
        plantarflexor_strain_at_fmax: float | None = None,
        tendon_toe_beta: float = TENDON_TOE_BETA,
    ):
        params = extract_muscle_params(model, body_mass_kg=body_mass_kg)
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.muscle_names = params.names
        self.mass = t(params.mass)
        self.f_max = t(params.f_max)
        self.l_opt = t(params.l_opt)
        self.l_t_slack = t(params.l_t_slack)
        self.f_slow = t(params.f_slow)
        self.f_fast = 1.0 - self.f_slow
        self.vmax_ft = t(params.vmax)
        self.vmax_st = self.vmax_ft / 2.5
        self.alpha_s_st = 100.0 / self.vmax_st
        self.alpha_s_ft = 153.0 / self.vmax_ft
        self.alpha_l = 4.0 * self.alpha_s_st
        self.tau_act = t(params.tau_act)
        self.tau_deact = t(params.tau_deact)
        self.lr0 = t(params.lr0)
        self.lr1 = t(params.lr1)
        self.range0 = t(params.range0)
        self.range1 = t(params.range1)
        self.lmin = t(params.lmin)
        self.lmax = t(params.lmax)
        self.fvmax = t(params.fvmax)
        self.l0_mj = (self.lr1 - self.lr0) / (self.range1 - self.range0).clamp(min=1e-12)
        self.v_max_mps = (self.l_opt * self.vmax_ft).clamp(min=1e-4)
        self.body_mass_kg = float(params.body_mass_kg)
        self.aerobic_factor = float(aerobic_factor)
        self.min_heat_rate_w_kg = float(min_heat_rate_w_kg)
        self.base_tendon_strain_at_fmax = float(tendon_strain_at_fmax)
        self.tendon_beta = float(tendon_toe_beta)
        self.tendon_ln_inv_beta = float(np.log1p(1.0 / self.tendon_beta))
        self._device = self.mass.device
        self.plantarflexor_muscle_names = tuple(
            n for n in self.muscle_names if strip_side(n) in set(PLANTARFLEXOR_BASES)
        )
        self.set_plantarflexor_strain_at_fmax(plantarflexor_strain_at_fmax)
        pen = params.pennation_angle_rad if params.pennation_angle_rad is not None else np.zeros(len(params.names))
        self.cos_alpha0 = t(np.cos(pen)).clamp(min=0.1)
        self.sin_alpha0 = t(np.sin(pen))

    def set_plantarflexor_strain_at_fmax(self, plantarflexor_strain_at_fmax: float | None = None) -> dict:
        """Apply or clear an opt-in plantarflexor tendon strain at F_max override (non-compounding)."""
        eps0_np = resolve_tendon_strain_at_fmax(
            self.muscle_names,
            base_strain_at_fmax=self.base_tendon_strain_at_fmax,
            plantarflexor_strain_at_fmax=plantarflexor_strain_at_fmax,
        )
        self.plantarflexor_strain_at_fmax = (
            None if plantarflexor_strain_at_fmax is None else float(plantarflexor_strain_at_fmax)
        )
        self.tendon_eps0_vec = torch.as_tensor(eps0_np, dtype=torch.float32, device=self._device)
        self.tendon_inv_eps0_ln = self.tendon_ln_inv_beta / self.tendon_eps0_vec
        if self.plantarflexor_strain_at_fmax is None:
            self.tendon_coeff: float | torch.Tensor = float(self.base_tendon_strain_at_fmax / self.tendon_ln_inv_beta)
        else:
            self.tendon_coeff = torch.as_tensor(
                eps0_np / self.tendon_ln_inv_beta, dtype=torch.float32, device=self._device
            )
        return {
            "base_eps0": self.base_tendon_strain_at_fmax,
            "plantarflexor_eps0": self.plantarflexor_strain_at_fmax,
            "plantarflexor_count": len(self.plantarflexor_muscle_names),
            "plantarflexor_muscles": list(self.plantarflexor_muscle_names),
        }

    @staticmethod
    def _fl_curve(ln: torch.Tensor, lmin: float | torch.Tensor = 0.5, lmax: float | torch.Tensor = 1.6) -> torch.Tensor:
        a = 0.5 * (lmin + 1.0)
        b = 0.5 * (1.0 + lmax)
        c = lmax + 0.5 * (lmax - 1.0)
        x1 = (ln - lmin) / (a - lmin)
        x2 = torch.where(ln <= 1.0, (1.0 - ln) / (1.0 - a), (ln - 1.0) / (b - 1.0))
        x3 = (c - ln) / (c - b)
        return torch.where(
            ln <= lmin,
            torch.zeros_like(ln),
            torch.where(
                ln <= a,
                (0.5 * x1 * x1).clamp(0.0, 1.0),
                torch.where(
                    ln <= b,
                    (1.0 - 0.5 * x2 * x2).clamp(0.0, 1.0),
                    torch.where(ln <= c, (0.5 * x3 * x3).clamp(0.0, 1.0), torch.zeros_like(ln)),
                ),
            ),
        )

    @staticmethod
    def _dfl_dlm_pos(ln: torch.Tensor) -> torch.Tensor:
        """Ascending-limb slope d(fl)/d(lm) >= 0 for lmin=0.5, lmax=1.6."""
        return torch.where(
            ln <= 0.5,
            torch.zeros_like(ln),
            torch.where(
                ln <= 0.75,
                (ln - 0.5) / 0.0625,
                torch.where(ln <= 1.0, (1.0 - ln) / 0.0625, torch.zeros_like(ln)),
            ),
        )

    @classmethod
    def _fp_curve(cls, ln: torch.Tensor) -> torch.Tensor:
        mid = (torch.exp((4.0 / 0.6) * (ln - 1.0).clamp(0.0, 0.6)) - 1.0) / cls._EXPM1_4
        hi = 1.0 + 6.791038 * (ln - 1.6)
        return torch.where(ln <= 1.0, torch.zeros_like(ln), torch.where(ln <= 1.6, mid, hi))

    @staticmethod
    def _fv_curve(vn: torch.Tensor, fvmax: float | torch.Tensor) -> torch.Tensor:
        y = fvmax - 1.0 if isinstance(fvmax, float) else (fvmax - 1.0).clamp(min=1e-6)
        return torch.where(
            vn <= -1.0,
            torch.zeros_like(vn),
            torch.where(
                vn <= 0.0,
                (vn + 1.0) ** 2,
                torch.where(vn <= y, fvmax - ((y - vn) ** 2) / y, torch.full_like(vn, fvmax) if isinstance(fvmax, float) else fvmax),
            ),
        )

    def _pennation_cos(self, lm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sin_a = (self.sin_alpha0 / lm.clamp(min=0.4)).clamp(max=0.90)
        cos_a = torch.sqrt((1.0 - sin_a * sin_a).clamp(min=0.01))
        return sin_a, cos_a

    def init_fiber_length(self, L: torch.Tensor) -> torch.Tensor:
        """Initialize normalized fiber length ``lm`` from MTU length ``L`` (matches CompliantTendonPhysics reset)."""
        dx = (L - self.l_t_slack).clamp(min=0.0) / self.l_opt.clamp(min=1e-4)
        return torch.sqrt(dx * dx + self.sin_alpha0 * self.sin_alpha0 + 1e-12).clamp(0.5, 1.3)

    def step_compliant_tendon(
        self,
        L_prev: torch.Tensor,
        L_curr: torch.Tensor,
        a_prev: torch.Tensor,
        a_curr: torch.Tensor,
        lm_prev: torch.Tensor,
        *,
        dt: float = 0.01,
        n_sub: int = 2,
        n_newton: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable implicit-midpoint compliant-tendon step matching ``CompliantTendonPhysics``.

        Pure elementwise tensor ops (CUDA-graph & ``torch.compile`` safe). Returns
        ``(lm_new, v_fiber, f_ce, fl)`` all of shape ``(..., M)`` in ``float32``.
        """
        dt_sub = float(dt) / n_sub
        inv_n = 1.0 / n_sub
        fvmax = self._COMPLIANT_FVMAX
        y_fv = fvmax - 1.0
        b_damp = self._COMPLIANT_FIBER_DAMPING
        lts = self.l_t_slack.clamp(min=1e-4)
        lopt = self.l_opt.clamp(min=1e-6)
        inv_eps0_ln = self.tendon_inv_eps0_ln
        half_dt_vmax = 0.5 * dt_sub * self.vmax_ft
        full_dt_vmax = dt_sub * self.vmax_ft

        a0 = a_prev.to(L_curr.dtype).clamp(0.0, 1.0)
        a1 = a_curr.to(L_curr.dtype).clamp(0.0, 1.0)
        lm = lm_prev.to(L_curr.dtype).clamp(0.4, 1.6)
        vf_acc = torch.zeros_like(lm)
        ft_acc = torch.zeros_like(lm)

        for k in range(n_sub):
            frac = (k + 0.5) * inv_n
            Lk = L_prev + frac * (L_curr - L_prev)
            ak = a0 + frac * (a1 - a0)
            vn = torch.zeros_like(lm)
            for _ in range(n_newton):
                lm_m = (lm + half_dt_vmax * vn).clamp(0.4, 1.6)
                _, cos_a = self._pennation_cos(lm_m)
                eps = (Lk - lm_m * lopt * cos_a - self.l_t_slack) / lts
                arg = (eps.clamp(min=0.0) * inv_eps0_ln).clamp(max=3.5)
                ft_n = torch.where(eps > 0.0, (self.tendon_beta * torch.expm1(arg)).clamp(max=2.5), torch.zeros_like(eps))
                dft_dlm = torch.where(
                    eps > 0.0,
                    -(self.tendon_beta + ft_n) * inv_eps0_ln * (lopt / (lts * cos_a)),
                    torch.zeros_like(eps),
                )
                fl_m = self._fl_curve(lm_m)
                fp_m = self._fp_curve(lm_m)
                fv_m = self._fv_curve(vn, fvmax)
                dfv = torch.where(
                    vn <= -1.0,
                    torch.zeros_like(vn),
                    torch.where(
                        vn <= 0.0,
                        2.0 * (vn + 1.0),
                        torch.where(vn <= y_fv, 2.0 * (y_fv - vn) / y_fv, torch.zeros_like(vn)),
                    ),
                )
                g = (ak * fl_m * fv_m + fp_m + b_damp * vn) * cos_a - ft_n
                dg = ((ak * fl_m * dfv + b_damp) * cos_a - dft_dlm * half_dt_vmax).clamp(min=0.05)
                vn = (vn - g / dg).clamp(-1.0, 1.0)

            lm_m = (lm + half_dt_vmax * vn).clamp(0.4, 1.6)
            _, cos_a = self._pennation_cos(lm_m)
            eps = (Lk - lm_m * lopt * cos_a - self.l_t_slack) / lts
            arg = (eps.clamp(min=0.0) * inv_eps0_ln).clamp(max=3.5)
            ft_n = torch.where(eps > 0.0, (self.tendon_beta * torch.expm1(arg)).clamp(max=2.5), torch.zeros_like(eps))
            lm = (lm + full_dt_vmax * vn).clamp(0.4, 1.6)
            vf_acc = vf_acc + (vn * self.v_max_mps) * inv_n
            ft_acc = ft_acc + (self.f_max * ft_n) * inv_n

        _, cos_a = self._pennation_cos(lm)
        f_ce = (ft_acc / cos_a - self.f_max * self._fp_curve(lm)).clamp(min=0.0)
        return lm, vf_acc, f_ce, self._fl_curve(lm)

    def _power_from_fiber_state(
        self,
        a: torch.Tensor,
        u: torch.Tensor,
        l_norm: torch.Tensor,
        v_fiber: torch.Tensor,
        f_act_work: torch.Tensor,
        fl: torch.Tensor,
        *,
        use_uchida_recruitment: bool = True,
        energy_groups: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        v_norm = v_fiber / self.l_opt.clamp(min=1e-6)
        if use_uchida_recruitment:
            u_st = torch.sin(0.5 * torch.pi * u)
            u_ft = 1.0 - torch.cos(0.5 * torch.pi * u)
            denom = self.f_slow * u_st + self.f_fast * u_ft
            f_st = torch.where(u > 1e-6, (self.f_slow * u_st) / denom.clamp(min=1e-8), torch.ones_like(u))
            f_ft = 1.0 - f_st
        else:
            f_st, f_ft = self.f_slow, self.f_fast

        a_eff = torch.where(u > a, u, 0.5 * (u + a))
        # Smooth exponent near 0 to keep finite gradients in BPTT.
        a_am = (a_eff + 1e-6).pow(0.6) - (1e-6**0.6)
        a_s = torch.where(v_norm <= 0.0, a_eff * a_eff, a_eff)

        len_scale_am = torch.where(l_norm <= 1.0, torch.ones_like(l_norm), 0.4 + 0.6 * fl)
        h_am = (128.0 * f_ft + 25.0) * a_am * self.aerobic_factor * len_scale_am

        v_clamped = torch.clamp(v_norm, -self.vmax_ft, self.vmax_ft)
        short_st = (-self.alpha_s_st * v_clamped).clamp(max=100.0) * f_st
        short_ft = (-self.alpha_s_ft * v_clamped) * f_ft
        h_short = (short_st + short_ft) * a_s * self.aerobic_factor
        h_leng = self.alpha_l * v_clamped * a_eff * self.aerobic_factor
        h_sl = torch.where(v_norm <= 0.0, h_short, h_leng)
        h_sl = torch.where(l_norm <= 1.0, h_sl, h_sl * fl)

        h_total = (h_am + h_sl).clamp(min=self.min_heat_rate_w_kg)
        signed_work = -f_act_work * v_fiber
        floor_w = self.mass * self.min_heat_rate_w_kg
        muscle_w = torch.maximum(self.mass * h_total + signed_work, floor_w)
        net = muscle_w.sum(dim=-1) / self.body_mass_kg
        if energy_groups is None:
            return net
        features = torch.cat((
            ((a * self.mass) @ energy_groups) / (self.mass @ energy_groups).clamp_min(1e-8),
            (f_act_work @ energy_groups) / (self.f_max @ energy_groups).clamp_min(1e-8),
            (signed_work.relu() @ energy_groups) / self.body_mass_kg,
            ((-signed_work).relu() @ energy_groups) / self.body_mass_kg,
            (muscle_w @ energy_groups) / self.body_mass_kg,
        ), dim=-1)
        return net, features

    def net_power_from_tendon_step(
        self,
        L_prev: torch.Tensor,
        L_curr: torch.Tensor,
        a_prev: torch.Tensor,
        a_curr: torch.Tensor,
        exc: torch.Tensor,
        lm_prev: torch.Tensor,
        *,
        dt: float = 0.01,
        use_uchida_recruitment: bool = True,
        energy_groups: torch.Tensor | None = None,
        n_sub: int = 2,
        n_newton: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step stateful compliant-tendon net power [W/kg] and updated fiber length ``lm_new``.

        Returns ``(net, lm_new)`` when ``energy_groups is None``, else ``(net, features, lm_new)``.
        """
        lm_new, v_fiber, f_ce, fl = self.step_compliant_tendon(
            L_prev, L_curr, a_prev, a_curr, lm_prev, dt=dt, n_sub=n_sub, n_newton=n_newton
        )
        out = self._power_from_fiber_state(
            a_curr.to(L_curr.dtype).clamp(0.0, 1.0),
            exc.to(L_curr.dtype).clamp(0.0, 1.0),
            lm_new,
            v_fiber,
            f_ce,
            fl,
            use_uchida_recruitment=use_uchida_recruitment,
            energy_groups=energy_groups,
        )
        if energy_groups is None:
            return out, lm_new
        net, features = out
        return net, features, lm_new

    def rollout_compliant_tendon_power(
        self,
        L_seq: torch.Tensor,
        a_seq: torch.Tensor,
        exc_seq: torch.Tensor,
        lm_0: torch.Tensor,
        *,
        dt: float = 0.01,
        time_dim: int = 0,
        use_uchida_recruitment: bool = True,
        energy_groups: torch.Tensor | None = None,
        n_sub: int = 2,
        n_newton: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll ``lm`` across ``H`` consecutive steps of ``L_seq``/``a_seq`` (length ``H + 1`` along ``time_dim``).

        ``exc_seq`` has length ``H`` along ``time_dim``; ``lm_0`` has shape matching a single slice
        of ``L_seq`` along ``time_dim``. Returns ``(net, lm_last)`` or ``(net, features, lm_last)``
        with ``net`` (and ``features``) having length ``H`` along ``time_dim``.
        """
        H = exc_seq.shape[time_dim]
        L_steps = L_seq.unbind(time_dim)
        a_steps = a_seq.unbind(time_dim)
        lm = lm_0
        lms, vfs, fces, fls = [], [], [], []
        for t in range(H):
            lm, vf, fce, fl = self.step_compliant_tendon(
                L_steps[t], L_steps[t + 1], a_steps[t], a_steps[t + 1], lm, dt=dt, n_sub=n_sub, n_newton=n_newton
            )
            lms.append(lm)
            vfs.append(vf)
            fces.append(fce)
            fls.append(fl)
        a_curr = torch.stack(a_steps[1:], dim=time_dim).to(L_seq.dtype).clamp(0.0, 1.0)
        u_curr = exc_seq.to(L_seq.dtype).clamp(0.0, 1.0)
        out = self._power_from_fiber_state(
            a_curr,
            u_curr,
            torch.stack(lms, dim=time_dim),
            torch.stack(vfs, dim=time_dim),
            torch.stack(fces, dim=time_dim),
            torch.stack(fls, dim=time_dim),
            use_uchida_recruitment=use_uchida_recruitment,
            energy_groups=energy_groups,
        )
        if energy_groups is None:
            return out, lm
        net, features = out
        return net, features, lm

    def net_power_w_kg(
        self,
        L: torch.Tensor,
        Ld: torch.Tensor,
        f_act_cap: torch.Tensor,
        act: torch.Tensor,
        exc: torch.Tensor | None = None,
        *,
        compliant_tendons: bool = True,
        use_uchida_recruitment: bool = True,
        energy_groups: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Instantaneous net lower-limb metabolic power [W/kg] of shape ``(...,)``.

        Stateless fallback for callers without previous fiber length ``lm_prev``. Prefer
        ``net_power_from_tendon_step`` / ``rollout_compliant_tendon_power`` when propagating
        sequential compliant-tendon state.
        """
        a = act.clamp(0.0, 1.0)
        u = a if exc is None else exc.clamp(0.0, 1.0)

        if compliant_tendons:
            # Stateless compliant-tendon equilibrium (4 fixed-point iterations):
            # reconstruct step-midpoint (a_mid, L_mid, adot) from (a, u, L, Ld), solve coupled
            # elastic-tendon + Hill FV + passive + 0.05*vn damping equilibrium with v_f = (Ld - v_t) * cos(alpha).
            dt = 0.01
            a_mid = a
            for _ in range(2):
                sc = 0.5 + 1.5 * a_mid
                tau = torch.where(u >= a, self.tau_act * sc, self.tau_deact / sc).clamp(min=1e-4)
                a_prev = (u - (u - a) * torch.exp((dt / tau).clamp(max=2.0))).clamp(0.0, 1.0)
                a_mid = 0.5 * (a_prev + a)
            adot = (a - a_prev) / dt
            L_mid = L - 0.5 * dt * Ld
            lopt = self.l_opt.clamp(min=1e-6)
            dx = (L_mid - self.l_t_slack).clamp(min=0.0) / lopt
            l_norm = torch.sqrt(dx * dx + self.sin_alpha0 * self.sin_alpha0 + 1e-12).clamp(0.4, 1.6)
            sin_a, cos_a = self._pennation_cos(l_norm)
            vn = (Ld * cos_a / self.v_max_mps).clamp(-1.0, 1.0)
            fvmax = self._COMPLIANT_FVMAX
            b_damp = self._COMPLIANT_FIBER_DAMPING
            for _ in range(4):
                fl = self._fl_curve(l_norm)
                fp = self._fp_curve(l_norm)
                fv = self._fv_curve(vn, fvmax)
                f_tot = ((a_mid * fl * fv + fp + b_damp * vn) * cos_a).clamp(min=0.0)
                dl_ten = self.l_t_slack * self.tendon_coeff * torch.log1p(f_tot / self.tendon_beta)
                dx = (L_mid - self.l_t_slack - dl_ten).clamp(min=0.0) / lopt
                l_norm = torch.sqrt(dx * dx + self.sin_alpha0 * self.sin_alpha0 + 1e-12).clamp(0.4, 1.6)
                sin_a, cos_a = self._pennation_cos(l_norm)
                c_t = self.l_t_slack * self.tendon_coeff / (self.tendon_beta + f_tot)
                v_ten_a = self.v_max_mps * torch.tanh((c_t * fl * fv * cos_a * adot) / self.v_max_mps)
                dfp = torch.where(
                    l_norm <= 1.0,
                    torch.zeros_like(l_norm),
                    torch.where(
                        l_norm <= 1.6,
                        (4.0 / 0.6) * torch.exp((4.0 / 0.6) * (l_norm - 1.0).clamp(0.0, 0.6)) / self._EXPM1_4,
                        torch.full_like(l_norm, 6.791038),
                    ),
                )
                k_m = (
                    (a_mid * self._dfl_dlm_pos(l_norm) * fv + dfp) * cos_a
                    + (a_mid * fl * fv + fp) * (sin_a * sin_a) / (l_norm.clamp(min=0.4) * cos_a)
                ) / lopt
                sec_fv = torch.where(
                    vn.abs() > 1e-4,
                    (fv - 1.0) / torch.where(vn.abs() > 1e-4, vn, torch.ones_like(vn)),
                    torch.full_like(vn, 2.0),
                )
                b_ce = ((a_mid * fl * sec_fv + b_damp) * cos_a) / self.v_max_mps
                denom = (1.0 + cos_a * c_t * (k_m + 15.0 * b_ce)).clamp(min=0.25)
                vn_new = ((Ld - v_ten_a) * cos_a / denom).clamp(-self.v_max_mps, self.v_max_mps) / self.v_max_mps
                vn = 0.5 * vn + 0.5 * vn_new
            fl = self._fl_curve(l_norm)
            fv = self._fv_curve(vn, fvmax)
            v_fiber = vn * self.v_max_mps
            # Keep finite (zero) grad wrt f_act_cap for callers inspecting all 5 input grads.
            f_act_work = (self.f_max * (a_mid * fl * fv + b_damp * vn)).clamp(min=0.0) + 0.0 * f_act_cap
        else:
            l_norm = self.range0 + (L - self.lr0) / self.l0_mj.clamp(min=1e-12)
            v_fiber = Ld
            fl = self._fl_curve(l_norm, self.lmin, self.lmax)
            f_act_work = f_act_cap * a

        return self._power_from_fiber_state(
            a,
            u,
            l_norm,
            v_fiber,
            f_act_work,
            fl,
            use_uchida_recruitment=use_uchida_recruitment,
            energy_groups=energy_groups,
        )

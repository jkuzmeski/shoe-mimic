"""``EntityCfg`` for the free-floating MS-Human-700, plus the joint/muscle bookkeeping the task needs.

The upstream file is loaded through ``MjSpec`` and changed in these ways:

1. the six pelvis DoF become one free joint, so the root has no gimbal lock and its state is the
   (p, R, v, w) tuple SuperMimic works with (mjlab also requires a free joint for a floating base);
2. the standalone-scene decoration (floor, lights, cameras, keyframe, ``<size>`` hints) goes, since
   mjlab's ``SceneCfg`` owns the ground and the solver budget;
3. optionally (default), robot-robot contacts are disabled while robot-ground contacts stay, as in
   SuperMimic;
4. optionally (``lock_hands``), the hand + wrist DoF are deleted (each hand welded to its radius in
   the neutral pose) together with their couplers and the muscles that act on nothing else.

Otherwise muscles, wrapping tendons, ``<equality>`` couplers, joint damping/stiffness are upstream.
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700.mshuman700_constants import (
    FREE_JOINT,
    INIT_POS,
    INIT_ROT,
    MSHUMAN700_ROOT,
    MUSCLE_TENDON_EXPR,
    PELVIS_JOINTS,
    ROOT_BODY,
    WRIST_ROOT_BODIES,
    require_mshuman700_xml,
)

# Functional shod/push-off MTP hinge angle from the mediolateral axis (medial anterior to lateral).
# Replaces OpenSim's 35.5 deg oblique cadaver axis (locked upstream) so the hinge passes through
# the 1st (~72% length) and 5th (~66% length) MTP heads rather than slicing the hallux & midfoot.
MTP_AXIS_OBLIQUITY_DEG = 12.0

# Physiological passive human MTP / plantar-fascia dorsiflexion stiffness [Nm/rad] about anatomical neutral (0 deg).
HUMAN_PASSIVE_MTP_STIFFNESS_NM_RAD = 15.0

# Physiological passive joint viscous damping [Nm*s/rad] and numerical armature floor [kg*m^2] for
# shod locomotion (replaces MS-Human-700 XML's 1.0/0.5 Nm*s/rad damping that dissipated 89-139 W in swing
# and 0.01 kg*m^2 armature that inflated ankle/subtalar inertias by 3x-4x).
# Coupled knee/patella mjEQ_JOINT DoFs MUST keep 0.01 armature: MuJoCo equality compliance scales with
# dof_invweight0, so lowering coupled armature to 1e-4 inflates invweight0 90x-100x on beta_rotation1
# and translation{2,3}, detaching the patella under quad load while 0.01 adds only ~1.4% knee inertia.
LOCOMOTION_JOINT_DAMPING: dict[str, float] = {
    "hip_flexion": 0.10,
    "hip_adduction": 0.10,
    "hip_rotation": 0.10,
    "knee_angle": 0.10,
    "ankle_angle": 0.05,
    "subtalar_angle": 0.05,
}
LOCOMOTION_JOINT_ARMATURE: dict[str, float] = {
    "hip_flexion": 5.0e-4,
    "hip_adduction": 5.0e-4,
    "hip_rotation": 5.0e-4,
    "knee_angle": 5.0e-4,
    "ankle_angle": 2.0e-3,
    "subtalar_angle": 2.0e-3,
    "mtp_angle": 2.0e-3,
}
LOCOMOTION_COUPLED_ARMATURE: float = 0.01
# Tighten coupled knee/patella mjEQ_JOINT equalities to 2*dt (4 ms) instead of MuJoCo's 20 ms default:
# at 20 ms, stance loads (~1800 N GRF + ~5000 N quad pull) telescope the tibia +7.6 mm into the femur,
# shortening vasti by ~10-15 mm (-0.10..0.14 l_opt) and dissipating ~125-133 W inside the knee constraints.
LOCOMOTION_COUPLED_EQ_SOLREF: tuple[float, float] = (0.004, 1.0)
# Upstream MS-Human-700-Locomotion.xml doubles piriformis F_max (1030 N vs Rajagopal 2016's 514 N).
PIRIFORMIS_FMAX_SCALE: float = 514.0 / 1030.0


def _apply_physiological_locomotion_physics(spec: mujoco.MjSpec) -> None:
    """Fix unphysiological joint damping/armature, knee equality stiffness, piriformis F_max, and Hill vmax."""
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        RAJAGOPAL_OPT_FIBER_LEN_M,
        RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M,
        VMAX_OPENSIM_LOPT_S,
        strip_side,
    )

    for joint in spec.joints:
        if joint.name == FREE_JOINT:
            continue
        base = strip_side(joint.name)
        if base in LOCOMOTION_JOINT_DAMPING:
            joint.damping[0] = LOCOMOTION_JOINT_DAMPING[base]
        if base in LOCOMOTION_JOINT_ARMATURE:
            joint.armature = LOCOMOTION_JOINT_ARMATURE[base]
        else:
            joint.armature = LOCOMOTION_COUPLED_ARMATURE

    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_JOINT:
            eq.solref[:] = LOCOMOTION_COUPLED_EQ_SOLREF

    for act in spec.actuators:
        base = strip_side(act.name)
        if base == "piri":
            if act.gainprm[2] > 0:
                act.gainprm[2] *= PIRIFORMIS_FMAX_SCALE
            if act.biasprm[2] > 0:
                act.biasprm[2] *= PIRIFORMIS_FMAX_SCALE
        lr0, lr1 = float(act.lengthrange[0]), float(act.lengthrange[1])
        span_r = max(float(act.gainprm[1]) - float(act.gainprm[0]), 1e-6)
        l0_mj = max((lr1 - lr0) / span_r, 1e-6)
        if base in RAJAGOPAL_OPT_FIBER_LEN_M:
            l_opt = RAJAGOPAL_OPT_FIBER_LEN_M[base]
        elif base.startswith("Ps_"):
            l_opt = RAJAGOPAL_PSOAS_OPT_FIBER_LEN_M
        else:
            l_opt = max(lr1 - lr0, 1e-4)
        vmax_mj = (VMAX_OPENSIM_LOPT_S * l_opt) / l0_mj
        act.gainprm[6] = vmax_mj
        act.biasprm[6] = vmax_mj


def _walk(body: mujoco.MjsBody):
    yield body
    for child in body.bodies:
        yield from _walk(child)


def _strip_scene(spec: mujoco.MjSpec) -> None:
    """Remove what mjlab's scene provides itself (same surgery as muscle-mjlab's MS-Human-700 config)."""
    spec.njmax = -1
    spec.nconmax = -1
    spec.nkey = 0
    spec.nuser_jnt = -1
    spec.visual.map.znear = mujoco.MjSpec().visual.map.znear
    for key in list(spec.keys):
        spec.delete(key)
    for geom in list(spec.worldbody.geoms):  # the floor plane
        spec.delete(geom)
    for body in _walk(spec.worldbody):
        for light in list(body.lights):
            spec.delete(light)
        for camera in list(body.cameras):
            spec.delete(camera)
    for texture in list(spec.textures):
        spec.delete(texture)
    for material in list(spec.materials):
        spec.delete(material)


SUBJECT_SCALE_ENV = "SHOEMIMIC_SUBJECT_SCALE"


@dataclass(frozen=True)
class SubjectScale:
    """Subject-specific anthropometric scale factors for MS-Human-700 Locomotion.

    Segment length scales apply isotropically in each bone's local frame so tendon
    wrap spheres/cylinders remain well-conditioned, while ``pelvis_width_scale`` scales
    the pelvis's mediolateral axis (OpenSim local Z) to match hip joint spacing.
    """

    mass_kg: float = 0.0
    pelvis_width_scale: float = 1.0
    femur_scale: tuple[float, float] = (1.0, 1.0)
    tibia_scale: tuple[float, float] = (1.0, 1.0)
    foot_scale: tuple[float, float] = (1.0, 1.0)

    def is_identity(self) -> bool:
        return (
            self.mass_kg <= 0.0
            and self.pelvis_width_scale == 1.0
            and self.femur_scale == (1.0, 1.0)
            and self.tibia_scale == (1.0, 1.0)
            and self.foot_scale == (1.0, 1.0)
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SubjectScale:
        return cls(
            mass_kg=float(data.get("mass_kg", 0.0)),
            pelvis_width_scale=float(data.get("pelvis_width_scale", 1.0)),
            femur_scale=tuple(float(v) for v in data.get("femur_scale", (1.0, 1.0))),
            tibia_scale=tuple(float(v) for v in data.get("tibia_scale", (1.0, 1.0))),
            foot_scale=tuple(float(v) for v in data.get("foot_scale", (1.0, 1.0))),
        )

    @classmethod
    def from_json(cls, source: str | Path) -> SubjectScale:
        s = str(source).strip()
        data = json.loads(s) if s.startswith("{") else json.loads(Path(s).read_text(encoding="utf-8-sig"))
        return cls.from_dict(data)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def resolve_subject_scale(subject_scale: SubjectScale | str | Path | dict | None = None) -> SubjectScale | None:
    if isinstance(subject_scale, SubjectScale):
        return None if subject_scale.is_identity() else subject_scale
    if isinstance(subject_scale, dict):
        s = SubjectScale.from_dict(subject_scale)
        return None if s.is_identity() else s
    if isinstance(subject_scale, (str, Path)) and str(subject_scale).strip():
        s = SubjectScale.from_json(subject_scale)
        return None if s.is_identity() else s
    env_val = os.environ.get(SUBJECT_SCALE_ENV, "").strip()
    if env_val:
        s = SubjectScale.from_json(env_val)
        return None if s.is_identity() else s
    return None


def _neutral_tendon_lengths(model: mujoco.MjModel) -> np.ndarray:
    """MTU tendon lengths at the coupled neutral standing pose (q_indep = 0)."""
    info = ModelInfo(model)
    d = mujoco.MjData(model)
    q0 = model.qpos0[model.jnt_qposadr[info.indep_ids]]
    d.qpos[:] = model.qpos0
    d.qpos[7:] = info.full_joint_pos(q0[None, :])[0][0]
    mujoco.mj_kinematics(model, d)
    mujoco.mj_tendon(model, d)
    return d.ten_length.copy()


# Rajagopal et al. (2016) reference adult body mass for MS-Human-700's 100 lower-limb muscle F_max values
# (soleus = 6194.8 N, vaslat = 5148.8 N, gasmed = 3115.5 N; bilateral lower-limb muscle mass = 15.33 kg = 20.35% BW).
RAJAGOPAL_REF_MASS_KG = 75.337


def _apply_subject_scale(spec: mujoco.MjSpec, scale: SubjectScale) -> None:
    """Apply OpenSim-faithful anthropometric segment/mass/strength scaling and MTU length scaling."""
    orig_model = spec.compile()
    ten_orig_0 = _neutral_tendon_lengths(orig_model)

    seg_scales: dict[str, float] = {}
    pw = float(scale.pelvis_width_scale)
    if pw != 1.0:
        pelvis = spec.body("pelvis")
        for s_name in ("femur_r", "femur_l"):
            spec.body(s_name).pos[2] *= pw
        for site in pelvis.sites:
            site.pos[2] *= pw
        for geom in pelvis.geoms:
            if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                geom.pos[2] *= pw
        for mesh in spec.meshes:
            if mesh.name in ("r_pelvis", "l_pelvis"):
                mesh.scale[2] *= pw

    def _scale_body_isotropic(body_name: str, s: float, mesh_names: tuple[str, ...]) -> None:
        if s == 1.0:
            return
        body = spec.body(body_name)
        seg_scales[body_name] = s
        if body.mass > 0:
            body.ipos *= s
        for child in body.bodies:
            child.pos *= s
        for site in body.sites:
            site.pos *= s
        for jnt in body.joints:
            jnt.pos *= s
        for geom in body.geoms:
            if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                geom.pos *= s
                if geom.type == mujoco.mjtGeom.mjGEOM_SPHERE:
                    geom.size[0] *= s
                elif geom.type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                    geom.size[:2] *= s
                elif geom.type == mujoco.mjtGeom.mjGEOM_BOX:
                    geom.size[:3] *= s
        for mesh in spec.meshes:
            if mesh.name in mesh_names:
                mesh.scale *= s

    for i, side in enumerate(("r", "l")):
        sf = float(scale.femur_scale[i])
        st = float(scale.tibia_scale[i])
        sfoot = float(scale.foot_scale[i])
        _scale_body_isotropic(f"femur_{side}", sf, (f"{side}_femur",))
        _scale_body_isotropic(f"patella_{side}", sf, (f"{side}_patella",))
        if sf != 1.0:
            for eq in spec.equalities:
                if eq.type == mujoco.mjtEq.mjEQ_JOINT and (
                    eq.name1.startswith(f"knee_angle_{side}_translation")
                    or eq.name1.startswith(f"knee_angle_{side}_beta_translation")
                ):
                    eq.data[:5] *= sf
                    jnt = spec.joint(eq.name1)
                    jnt.range[:] = [float(jnt.range[0]) * sf, float(jnt.range[1]) * sf]
        _scale_body_isotropic(f"tibia_{side}", st, (f"{side}_tibia", f"{side}_fibula"))
        if sfoot != 1.0:
            _scale_body_isotropic(f"talus_{side}", sfoot, (f"{side}_talus",))
            _scale_body_isotropic(f"calcn_{side}", sfoot, (f"{side}_foot",))
            _scale_body_isotropic(f"toes_{side}", sfoot, (f"{side}_bofoot",))

    # Scale body masses uniformly to target subject mass (including geom-density bodies), and scale inertias as m * L^2.
    total_mass = float(orig_model.body_mass.sum())
    m_ratio = float(scale.mass_kg) / total_mass if scale.mass_kg > 0 and total_mass > 0 else 1.0
    for body in _walk(spec.worldbody):
        if body.name == "world":
            continue
        ls = seg_scales.get(body.name, 1.0)
        if body.mass > 0:
            body.mass *= m_ratio
            body.inertia *= m_ratio * (ls * ls)
        elif m_ratio != 1.0:
            for geom in body.geoms:
                if geom.mass > 0:
                    geom.mass *= m_ratio
                else:
                    geom.density *= m_ratio

    scaled_model = spec.compile()
    ten_scaled_0 = _neutral_tendon_lengths(scaled_model)
    # OpenSim ScaleTool + Handsfield (2014) / Rajagopal (2016) muscle-volume PCSA scaling:
    # Each MTU scales l_opt and l_t_slack by its neutral-standing length ratio alpha = L_MT_scaled(0) / L_MT_orig(0).
    # Muscle volume V_i scales with body mass (m / RAJAGOPAL_REF_MASS_KG), so F_max_i = sigma * V_i / l_opt_i scales
    # by (m / m_ref) / alpha (preserving bilateral lower-limb muscle mass = 20.35% BW and scale-invariant l_m_norm).
    m_ref_ratio = float(scale.mass_kg) / RAJAGOPAL_REF_MASS_KG if scale.mass_kg > 0 else 1.0
    for act in spec.actuators:
        t_id = orig_model.tendon(act.target.split("/")[-1]).id
        ratio = float(ten_scaled_0[t_id] / max(ten_orig_0[t_id], 1e-6))
        lr = np.asarray(act.lengthrange, dtype=np.float64)
        act.lengthrange = (ten_scaled_0[t_id] + ratio * (lr - ten_orig_0[t_id])).tolist()
        f_scale = m_ref_ratio / max(ratio, 1e-4)
        if abs(f_scale - 1.0) > 1e-6:
            if act.gainprm[2] > 0:
                act.gainprm[2] *= f_scale
            if act.biasprm[2] > 0:
                act.biasprm[2] *= f_scale


def get_spec(
    self_collisions: bool = False,
    lock_hands: bool = False,
    locomotion: bool = False,
    digital_shoes: bool = False,
    subject_scale: SubjectScale | str | Path | dict | None = None,
    passive_mtp: bool = False,
    prune_headless: bool = False,
) -> mujoco.MjSpec:
    if locomotion and lock_hands:
        raise ValueError("The locomotion model already has fixed hands")
    if digital_shoes and not locomotion:
        raise ValueError("Digital Shoe contact requires the locomotion model")
    if passive_mtp and not digital_shoes:
        raise ValueError("Passive MTP requires the Digital Shoe locomotion model")
    xml = (
        require_mshuman700_xml(MSHUMAN700_ROOT / "MS-Human-700-Locomotion.xml")
        if locomotion
        else require_mshuman700_xml()
    )
    spec = mujoco.MjSpec.from_file(str(xml))
    _strip_scene(spec)
    pelvis = spec.body(ROOT_BODY)
    for joint in list(pelvis.joints):
        assert joint.name in PELVIS_JOINTS, joint.name
        spec.delete(joint)
    pelvis.add_freejoint(name=FREE_JOINT)
    if not self_collisions:
        # robot geoms keep contype=1 (they hit the ground plane) but get conaffinity=0 (never each other)
        for body in _walk(pelvis):
            for geom in body.geoms:
                if geom.contype or geom.conaffinity:
                    geom.contype, geom.conaffinity = 1, 0
    if lock_hands:
        _lock_hands(spec)
    _prune_unused_sites(spec)
    mtp_rad = np.deg2rad(MTP_AXIS_OBLIQUITY_DEG)
    s_mtp, c_mtp = float(np.sin(mtp_rad)), float(np.cos(mtp_rad))
    for side, sign in (("r", 1.0), ("l", -1.0)):
        spec.joint(f"mtp_angle_{side}").axis[:] = [sign * s_mtp, 0.0, -c_mtp]
    if digital_shoes:
        if passive_mtp:
            # Freeze the toe flexor/extensor tendon attachments in their
            # neutral heel-relative positions. Keep their ankle moment arms.
            neutral_model = spec.compile()
            neutral = mujoco.MjData(neutral_model)
            mujoco.mj_kinematics(neutral_model, neutral)
        for side in ("r", "l"):
            joint = spec.joint(f"mtp_angle_{side}")
            if not passive_mtp:
                spec.delete(joint)
            else:
                joint.stiffness[0] = 30.0
                joint.damping[0] = 0.5
                # ShoeContact splits passive MTP elasticity into human stiffness about 0 deg plus
                # per-shoe bending stiffness about toe_rest_deg; keep the base model neutral with a
                # 5 deg droop limit to prevent swing-phase toe stubs.
                joint.springref = 0.0
                joint.range[:] = [float(np.deg2rad(-55.0)), float(np.deg2rad(5.0))]
                # Smooth limit stop over ~10 substeps to prevent bounce when exploration hits the extension bound.
                joint.solref_limit[0] = 0.005
                heel = spec.body(f"calcn_{side}")
                heel_id = neutral_model.body(heel.name).id
                basis = neutral.xmat[heel_id].reshape(3, 3)
                for site in list(spec.body(f"toes_{side}").sites):
                    if not site.name.startswith(("edl_", "ehl_", "fdl_", "fhl_")):
                        continue
                    site_id = neutral_model.site(site.name).id
                    pos = basis.T @ (neutral.site_xpos[site_id] - neutral.xpos[heel_id])
                    quat = np.empty(4)
                    mujoco.mju_mat2Quat(quat, (basis.T @ neutral.site_xmat[site_id].reshape(3, 3)).ravel())
                    attrs = dict(name=site.name, pos=pos, quat=quat, type=site.type, size=site.size.copy(),
                                 rgba=site.rgba.copy(), group=site.group)
                    spec.delete(site)
                    heel.add_site(**attrs)
            for name in ("calcn", "toes"):
                for geom in spec.body(f"{name}_{side}").geoms:
                    geom.contype, geom.conaffinity = 0, 0
        _apply_physiological_locomotion_physics(spec)
    resolved_scale = resolve_subject_scale(subject_scale)
    if resolved_scale is not None:
        if not locomotion:
            raise ValueError("Subject anthropometric scaling requires the locomotion model")
        _apply_subject_scale(spec, resolved_scale)
    if prune_headless:
        if not locomotion:
            raise ValueError("Headless body/geom pruning requires the locomotion model")
        _prune_headless_locomotion(spec)
    return spec


def _lock_hands(spec: mujoco.MjSpec) -> None:
    """Delete every joint in the WRIST_ROOT_BODIES subtrees (welding the hands to the forearms at q = 0,
    the neutral wrist, which satisfies the wrist couplers), the couplers on those joints, and every muscle
    whose tendon crosses no other joint. Muscles crossing the wrist *and* the elbow or the radioulnar
    joint stay. Order: actuators before their tendons, couplers before their joints."""
    m = compiled_model()
    info = ModelInfo(m)
    locked = set(_subtree_joints(m, WRIST_ROOT_BODIES))
    spans = muscle_spans(m, info)
    doomed = {a for a, s in spans.items() if s and s <= locked}
    doomed_tendons = {t for a, t in zip(info.muscle_names, info.muscle_tendon_names, strict=True) if a in doomed}
    kept_sites = set().union(*(_tendon_sites(m, t) for t in range(m.ntendon) if m.tendon(t).name not in doomed_tendons))
    doomed_sites = set().union(*(_tendon_sites(m, m.tendon(t).id) for t in doomed_tendons)) - kept_sites
    for actuator in list(spec.actuators):
        if actuator.name in doomed:
            spec.delete(actuator)
    for tendon in list(spec.tendons):
        if tendon.name in doomed_tendons:
            spec.delete(tendon)
    for site in list(spec.sites):
        if site.name in doomed_sites:
            spec.delete(site)
    for equality in list(spec.equalities):
        if equality.name1 in locked or equality.name2 in locked:
            spec.delete(equality)
    for joint in list(spec.joints):
        if joint.name in locked:
            spec.delete(joint)


def _subtree_joints(m: mujoco.MjModel, roots) -> list[str]:
    root_ids = {m.body(r).id for r in roots}
    out = []
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        while b != 0 and b not in root_ids:
            b = int(m.body_parentid[b])
        if b in root_ids:
            out.append(m.joint(j).name)
    return out


def _prune_headless_locomotion(spec: mujoco.MjSpec) -> None:
    """Merge welded zero-DoF bodies into their nearest moving ancestor and strip visual-only geoms.

    Preserves exact composite mass, COM, inertia tensor, tendon sites/wrap geoms, and colliding geoms
    while collapsing MS-Human-700-Locomotion from 81 bodies / 348 geoms / depth 31 to 14 bodies / 46 geoms / depth 6.
    """
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    # Keep all geoms used for collision, tendon wrapping, sensors, or equalities.
    kept_geoms: set[int] = {
        g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]
    }
    for k in range(m.nwrap):
        if m.wrap_type[k] in (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER):
            kept_geoms.add(int(m.wrap_objid[k]))
    for i in range(m.nsensor):
        if m.sensor_objtype[i] == mujoco.mjtObj.mjOBJ_GEOM and m.sensor_objid[i] >= 0:
            kept_geoms.add(int(m.sensor_objid[i]))
        if m.sensor_reftype[i] == mujoco.mjtObj.mjOBJ_GEOM and m.sensor_refid[i] >= 0:
            kept_geoms.add(int(m.sensor_refid[i]))

    # Keep world, every body with a joint, and the foot/leg bodies referenced by sensors/commands.
    jnt_bodies = {int(m.jnt_bodyid[j]) for j in range(m.njnt)}
    always_keep_names = {
        "world", "pelvis",
        "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r", "patella_r",
        "femur_l", "tibia_l", "talus_l", "calcn_l", "toes_l", "patella_l",
    }
    kept_bodies: set[int] = {0} | jnt_bodies
    for b in range(1, m.nbody):
        if m.body(b).name in always_keep_names:
            kept_bodies.add(b)
    # Any ancestor of a kept body must also be kept so the kinematic tree stays connected.
    for b in list(kept_bodies):
        p = int(m.body_parentid[b])
        while p not in kept_bodies:
            kept_bodies.add(p)
            p = int(m.body_parentid[p])

    # Map every welded body to its nearest kept ancestor.
    merged_into: dict[int, list[int]] = {b: [] for b in kept_bodies if b != 0}
    welded_to_target: dict[int, int] = {}
    for b in range(1, m.nbody):
        if b in kept_bodies:
            continue
        anc = int(m.body_parentid[b])
        while anc not in kept_bodies:
            anc = int(m.body_parentid[anc])
        if anc == 0:
            continue
        welded_to_target[b] = anc
        merged_into[anc].append(b)

    # Snapshot exact compiled mass/COM/inertia of every kept body (+ welded descendants) BEFORE deleting geoms.
    eye = np.eye(3, dtype=np.float64)
    new_inertias: dict[int, tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
    for anc, desc in merged_into.items():
        group = [anc] + desc
        m_tot = sum(float(m.body_mass[b]) for b in group)
        R_anc = d.xmat[anc].reshape(3, 3)
        p_anc = d.xpos[anc]
        if m_tot <= 0.0:
            continue
        p_c = sum(float(m.body_mass[b]) * d.xipos[b] for b in group) / m_tot
        I_w = np.zeros((3, 3), dtype=np.float64)
        for b in group:
            mb = float(m.body_mass[b])
            if mb <= 0.0:
                continue
            Rb = d.ximat[b].reshape(3, 3)
            Ib_w = Rb @ np.diag(m.body_inertia[b]) @ Rb.T
            dp = d.xipos[b] - p_c
            I_w += Ib_w + mb * (float(dp @ dp) * eye - np.outer(dp, dp))
        ipos_local = R_anc.T @ (p_c - p_anc)
        I_local = R_anc.T @ I_w @ R_anc
        I_local = 0.5 * (I_local + I_local.T)
        eigvals, eigvecs = np.linalg.eigh(I_local)
        if np.linalg.det(eigvecs) < 0.0:
            eigvecs[:, 2] *= -1.0
        iquat_local = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(iquat_local, eigvecs.ravel())
        new_inertias[anc] = (m_tot, ipos_local, np.maximum(eigvals, 1e-9), iquat_local)

    kept_geom_names = {m.geom(g).name for g in kept_geoms} | {
        "calcn_skin_1_r", "calcn_skin_1_l", "toes_skin_2_r", "toes_skin_2_l",
    }
    # Move kept sites & geoms off welded bodies onto their target ancestor BEFORE deleting the welded bodies,
    # so MjSpec never sees a tendon/actuator referencing a site or wrap geom on a deleted body.
    for b, anc in welded_to_target.items():
        anc_body = spec.body(m.body(anc).name)
        R_anc = d.xmat[anc].reshape(3, 3)
        p_anc = d.xpos[anc]
        sbody = spec.body(m.body(b).name)
        for site in list(sbody.sites):
            sid = m.site(site.name).id
            pos_l = R_anc.T @ (d.site_xpos[sid] - p_anc)
            quat_l = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat_l, (R_anc.T @ d.site_xmat[sid].reshape(3, 3)).ravel())
            attrs = dict(
                name=site.name, pos=pos_l, quat=quat_l, type=site.type,
                size=site.size.copy(), rgba=site.rgba.copy(), group=site.group,
            )
            spec.delete(site)
            anc_body.add_site(**attrs)
        for geom in list(sbody.geoms):
            if geom.name not in kept_geom_names:
                spec.delete(geom)
                continue
            gid = m.geom(geom.name).id
            pos_l = R_anc.T @ (d.geom_xpos[gid] - p_anc)
            quat_l = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat_l, (R_anc.T @ d.geom_xmat[gid].reshape(3, 3)).ravel())
            attrs = dict(
                name=geom.name, type=geom.type, pos=pos_l, quat=quat_l,
                size=geom.size.copy(), contype=geom.contype, conaffinity=geom.conaffinity,
                condim=geom.condim, friction=geom.friction.copy(),
                solref=geom.solref.copy(), solimp=geom.solimp.copy(),
                margin=geom.margin, gap=geom.gap, group=geom.group, rgba=geom.rgba.copy(),
            )
            if geom.meshname:
                attrs["meshname"] = geom.meshname
            spec.delete(geom)
            anc_body.add_geom(**attrs)

    # Delete visual-only geoms on kept bodies, and set explicit compiled/composite inertia on all kept bodies.
    for anc, (m_tot, ipos_l, inertia_l, iquat_l) in new_inertias.items():
        sbody = spec.body(m.body(anc).name)
        sbody.explicitinertial = True
        sbody.mass = m_tot
        sbody.ipos[:] = ipos_l
        sbody.inertia[:] = inertia_l
        sbody.iquat[:] = iquat_l
        for geom in list(sbody.geoms):
            if geom.name not in kept_geom_names:
                spec.delete(geom)

    # Delete now-empty welded subtrees (root-most welded bodies first).
    welded_roots = [b for b in welded_to_target if int(m.body_parentid[b]) in kept_bodies]
    for b in welded_roots:
        spec.delete(spec.body(m.body(b).name))

    # Strip now-unreferenced meshes so model compilation and memory stay lean.
    used_meshes = {g.meshname for body in _walk(spec.worldbody) for g in body.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used_meshes:
            spec.delete(mesh)


def _prune_unused_sites(spec: mujoco.MjSpec) -> None:
    """Delete sites not referenced by any tendon, sensor, or site actuator (e.g. 2,486 dead upper-body sites in Locomotion)."""
    m = spec.compile()
    kept = set().union(*(_tendon_sites(m, t) for t in range(m.ntendon))) if m.ntendon else set()
    for i in range(m.nsensor):
        if m.sensor_objtype[i] == mujoco.mjtObj.mjOBJ_SITE and m.sensor_objid[i] >= 0:
            kept.add(m.site(int(m.sensor_objid[i])).name)
        if m.sensor_reftype[i] == mujoco.mjtObj.mjOBJ_SITE and m.sensor_refid[i] >= 0:
            kept.add(m.site(int(m.sensor_refid[i])).name)
    for act in spec.actuators:
        if act.trntype == mujoco.mjtTrn.mjTRN_SITE and act.target:
            kept.add(act.target)
    for site in list(spec.sites):
        if site.name not in kept:
            spec.delete(site)


def _tendon_sites(m: mujoco.MjModel, t: int) -> set[str]:
    """Names of the sites a tendon's path uses: via points and wrap side sites."""
    out = set()
    for k in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
        if m.wrap_type[k] == mujoco.mjtWrap.mjWRAP_SITE:
            out.add(m.site(int(m.wrap_objid[k])).name)
        elif m.wrap_type[k] in (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER) and m.wrap_prm[k] >= 0:
            out.add(m.site(int(m.wrap_prm[k])).name)
    return out


def muscle_spans(m: mujoco.MjModel, info: ModelInfo) -> dict[str, set[str]]:
    """Independent joints each muscle acts on: the joints its tendon path crosses (path points and wrap
    surfaces on both sides of the joint), a coupled joint counting as the independent joint driving it.
    Exact and threshold-free (tests check it against finite-difference moment arms)."""
    def ancestors(b):
        out = {b}
        while b != 0:
            b = int(m.body_parentid[b])
            out.add(b)
        return out

    anc = [ancestors(b) for b in range(m.nbody)]
    spans = {}
    for a in range(m.nu):
        t = m.actuator_trnid[a, 0]
        bodies = set()
        for k in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
            if m.wrap_type[k] == mujoco.mjtWrap.mjWRAP_SITE:
                bodies.add(int(m.site_bodyid[m.wrap_objid[k]]))
            elif m.wrap_type[k] in (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER):
                bodies.add(int(m.geom_bodyid[m.wrap_objid[k]]))
        s = set()
        for j in info.joint_ids:
            inside = sum(int(m.jnt_bodyid[j]) in anc[b] for b in bodies)
            if 0 < inside < len(bodies):
                s.add(m.joint(info.coupled[j][0] if j in info.coupled else j).name)
        spans[m.actuator(a).name] = s
    return spans


def get_mshuman700_cfg(
    self_collisions: bool = False,
    lock_hands: bool = False,
    locomotion: bool = False,
    digital_shoes: bool = False,
    subject_scale: SubjectScale | str | Path | dict | None = None,
    passive_mtp: bool = False,
    prune_headless: bool = False,
) -> EntityCfg:
    """Free-floating MS-Human-700. A muscle's ``ctrl`` is its excitation in [0, 1], written as the
    effort target of the muscle's tendon (see the task's muscle excitation action).

    Args:
      self_collisions: keep robot-robot contacts (off by default, as in SuperMimic).
      lock_hands: delete the hand + wrist DoF and the muscles acting only on them (see ``_lock_hands``).
      locomotion: use the upstream legs model with a rigid upper body.
    """
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=INIT_POS, rot=INIT_ROT, joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
        spec_fn=functools.partial(
            get_spec,
            self_collisions=self_collisions,
            lock_hands=lock_hands,
            locomotion=locomotion,
            digital_shoes=digital_shoes,
            subject_scale=subject_scale,
            passive_mtp=passive_mtp,
            prune_headless=prune_headless,
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=MUSCLE_TENDON_EXPR, transmission_type=TransmissionType.TENDON, command_field="effort"),
            ),
            soft_joint_pos_limit_factor=1.0,
        ),
    )


@functools.lru_cache(maxsize=8)
def _compiled_model_cached(
    lock_hands: bool,
    locomotion: bool,
    digital_shoes: bool,
    subject_scale: SubjectScale | None,
) -> mujoco.MjModel:
    return get_spec(
        lock_hands=lock_hands,
        locomotion=locomotion,
        digital_shoes=digital_shoes,
        subject_scale=subject_scale,
    ).compile()


def compiled_model(
    lock_hands: bool = False,
    locomotion: bool = False,
    digital_shoes: bool = False,
    subject_scale: SubjectScale | str | Path | dict | None = None,
) -> mujoco.MjModel:
    """The entity compiled on its own (no scene, no name prefix) for CPU-side kinematics and parameters."""
    return _compiled_model_cached(lock_hands, locomotion, digital_shoes, resolve_subject_scale(subject_scale))

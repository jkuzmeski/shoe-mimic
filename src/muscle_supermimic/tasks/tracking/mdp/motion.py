"""Reference motion library: clips resampled to the control rate, with FK of the tracked bodies.

Port of supermimic_vibed's ``MotionLib`` (github.com/zita-ch/supermimic_vibed, MIT). A clip is one
``.npz`` in one of these formats:

* **canonical** -- ``fps``, ``root_pos`` (T,3), ``root_quat`` (T,4, wxyz, canonical root frame: x
  forward, y left, z up), ``joint_pos`` (T,J) and ``joint_names`` (J,); without names the 37 columns
  are taken in MS-Human-700's full model order. Joints the model lacks (e.g. locked wrists) are dropped;
* **MuscleMimic trajectory** -- ``qpos`` (T,nq) in the layout given by ``joint_names`` (+ ``jnt_type``),
  the root free joint first, and ``frequency``, as MuscleMimic's retargeted MyoFullBody caches
  (``MyoFullBody/gmr/KIT/<subject>/<clip>.npz``).

Coupled joints in a clip are ignored (they follow from the independent ones). A directory is searched
recursively, and a ``.txt`` file lists clips (see :func:`motion_files`); clips are named by their path
relative to the directory they share.

Force-supervised training also reads ``grf_z_n`` and ``grf_z_valid``, both (T, 2) in right, left order.
These are measured vertical loads in newtons and a boolean mask of the measured samples.
"""

from __future__ import annotations

import glob
import os

import mujoco
import numpy as np
import torch

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.utils.rotations import mat_to_quat, quat_slerp, quat_to_mat, so3_log

from .kinematics import SkeletonKinematics

QPOS_WIDTH = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4,
              int(mujoco.mjtJoint.mjJNT_SLIDE): 1, int(mujoco.mjtJoint.mjJNT_HINGE): 1}  # fmt: skip


def _compat_path(p: str) -> str:
    if os.name != "nt" and len(p) >= 3 and p[1] == ":" and p[2] in ("\\", "/"):
        return "/mnt/" + p[0].lower() + "/" + p[3:].replace("\\", "/")
    return p


def motion_files(path: str) -> list[str]:
    """The clip itself, every ``.npz`` under the directory (sorted), or the clips a ``.txt`` list names, one
    path per line relative to the list's directory (``#`` starts a comment)."""
    path = _compat_path(path)
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "**", "*.npz"), recursive=True))
    if not path.endswith(".txt"):
        return [path]
    with open(path) as f:
        lines = [_compat_path(line.split("#", 1)[0].strip()) for line in f]
    base_dir = os.path.dirname(path)
    files = [line if os.path.isabs(line) else os.path.join(base_dir, line) for line in lines if line]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise FileNotFoundError(f"{path}: {len(missing)} of {len(files)} listed clips missing, e.g. {missing[:3]}")
    return files


def _reference_joint_pos(q, columns, info, passive_joints):
    missing = [name for name in info.indep_names if name not in columns and name not in passive_joints]
    assert not missing, f"no data for joints {missing}"
    if all(name in columns for name in info.indep_names):
        return q[:, [columns[name] for name in info.indep_names]]
    out = np.empty((len(q), len(info.indep_names)), dtype=q.dtype)
    for i, (name, joint) in enumerate(zip(info.indep_names, info.indep_ids, strict=True)):
        out[:, i] = q[:, columns[name]] if name in columns else info.m.qpos0[info.m.jnt_qposadr[joint]]
    return out


def load_clip(path: str, info: ModelInfo, R_off: np.ndarray, passive_joints=()) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """-> (fps, root_pos (T,3), root_quat (T,4) canonical wxyz, joint_pos (T,J) in ``info.indep_names`` order)."""
    data = np.load(path, allow_pickle=False)
    if "qpos" in data.files:
        return (float(data["frequency"]),) + trajectory_to_canonical(data, info, R_off, passive_joints)
    q = np.asarray(data["joint_pos"], dtype=np.float64)
    if "joint_names" in data.files:
        names = [str(n) for n in data["joint_names"]]
    else:
        names = ModelInfo(mshuman700.compiled_model()).indep_names
    assert q.shape[1] == len(names), f"{path}: joint_pos has {q.shape[1]} columns for {len(names)} joint names"
    q = _reference_joint_pos(q, {n: i for i, n in enumerate(names)}, info, passive_joints)
    return float(data["fps"]), np.asarray(data["root_pos"], np.float64), np.asarray(data["root_quat"], np.float64), q


def trajectory_to_canonical(data, info: ModelInfo, R_off: np.ndarray, passive_joints=()):
    """MuscleMimic trajectory (root free joint + named joints in ``qpos``) -> canonical root pose + independent
    joint angles. The trajectory's free joint must be the model's root."""
    names = [str(n) for n in data["joint_names"]]
    free, hinge = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
    types = data["jnt_type"] if "jnt_type" in data.files else [free] + [hinge] * (len(names) - 1)
    adr = np.cumsum([0] + [QPOS_WIDTH[int(t)] for t in types])
    qpos = np.asarray(data["qpos"], np.float64)
    assert qpos.shape[1] == adr[-1], f"qpos has {qpos.shape[1]} columns, the joints need {adr[-1]}"
    assert names[0] == info.root_joint_name and int(types[0]) == free, (
        f"the first joint must be the root free joint {info.root_joint_name!r}, got {names[0]!r}"
    )
    assert "split_points" not in data.files or len(data["split_points"]) == 2, "several trajectories in one file"
    R = quat_to_mat(torch.from_numpy(qpos[:, 3:7])) @ torch.from_numpy(R_off)
    q = _reference_joint_pos(qpos, dict(zip(names, adr[:-1], strict=True)), info, passive_joints)
    return qpos[:, :3].copy(), mat_to_quat(R).numpy(), q


def load_force_targets(
    files: list[str], control_dt: float, device: str, *, require_xy: bool = False,
    expected_frames: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Load and resample per-foot vertical (and optionally horizontal) GRF targets to the control clock."""
    forces, forces_xy, masks = [], [], []
    for idx, f in enumerate(files):
        with np.load(f, allow_pickle=False) as data:
            if not {"grf_z_n", "grf_z_valid"} <= set(data.files):
                raise ValueError(f"{f}: force supervision needs grf_z_n and grf_z_valid")
            fps = float(data["fps"] if "fps" in data.files else data["frequency"])
            load = np.asarray(data["grf_z_n"], dtype=np.float32)
            valid = data["grf_z_valid"]
            load_xyz = None
            if require_xy:
                if "grf_xyz_n" not in data.files:
                    raise ValueError(f"{f}: 3D force supervision needs grf_xyz_n")
                load_xyz = np.asarray(data["grf_xyz_n"], dtype=np.float32)
        T_src = expected_frames[idx] if expected_frames is not None else load.shape[0]
        if load.shape != (T_src, 2) or valid.shape != load.shape or valid.dtype != np.bool_:
            raise ValueError(f"{f}: expected (frames, 2) forces and boolean validity in right, left order")
        if not np.isfinite(load[valid]).all() or np.any(load[valid] < 0):
            raise ValueError(f"{f}: valid vertical forces must be finite and nonnegative")
        if require_xy:
            if load_xyz.shape != (T_src, 2, 3):
                raise ValueError(f"{f}: expected (frames, 2, 3) 3D forces in right, left order")
            if not np.isfinite(load_xyz[valid]).all():
                raise ValueError(f"{f}: valid 3D forces must be finite")
        n = int(np.floor(((T_src - 1) / fps) / control_dt + 1e-6)) + 1
        clock = torch.arange(n, dtype=torch.float64) * (control_dt * fps)
        i = clock.floor().long().clamp(max=T_src - 2)
        alpha = (clock - i).clamp(0, 1).float().unsqueeze(-1)
        load_t = torch.from_numpy(np.where(valid, load, 0.0))
        valid_t = torch.from_numpy(valid)
        mask = (valid_t[i] | (alpha == 1)) & (valid_t[i + 1] | (alpha == 0))
        if not mask.any():
            raise ValueError(f"{f}: no valid vertical forces at the training control rate")
        forces.append(torch.lerp(load_t[i], load_t[i + 1], alpha))
        if require_xy:
            load_xy = torch.from_numpy(np.where(valid[..., None], load_xyz[..., :2], np.float32(0.0))).float()
            forces_xy.append(torch.lerp(load_xy[i], load_xy[i + 1], alpha.unsqueeze(-1)))
        masks.append(mask)
    return torch.cat(forces).to(device), torch.cat(masks).to(device), (torch.cat(forces_xy).to(device) if require_xy else None)


class MotionLib:
    def __init__(self, files: list[str], kin: SkeletonKinematics, control_dt: float, device: str, bin_frames: int = 50,
                 *, force_targets: bool = False, force_xy_targets: bool = False, passive_joints=()):
        assert files, "no motion clips"
        self.device, self.dt, self.bin_frames = device, control_dt, bin_frames
        self.files = [os.path.abspath(f) for f in files]
        info, R_off = kin.info, kin.R_off.double().cpu().numpy()
        base = os.path.commonpath([os.path.dirname(f) for f in self.files])
        self.names = [os.path.splitext(os.path.relpath(f, base))[0] for f in self.files]
        ps, qs, js, lens, src_frames = [], [], [], [], []
        for f in files:
            fps, p, quat, j = load_clip(f, info, R_off, passive_joints)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            # resample to the control rate
            T_src = p.shape[0]
            dur = (T_src - 1) / fps
            n = int(np.floor(dur / control_dt + 1e-6)) + 1
            t = torch.arange(n, dtype=torch.float32) * control_dt * fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
            src_frames.append(T_src)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.tensor([0] + lens[:-1], dtype=torch.long), 0).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, control_dt)
            qd = _gradient(j, control_dt)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * control_dt)
            w[0] = so3_log(R[1] @ R[0].T) / control_dt
            w[-1] = so3_log(R[-1] @ R[-2].T) / control_dt
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        if force_targets or force_xy_targets:
            self.grf_z_n, self.grf_z_valid, self.grf_xy_n = load_force_targets(
                files, control_dt, device, require_xy=force_xy_targets, expected_frames=src_frames,
            )
            self.grf_z_flight = _flight_mask_from_valid(self.grf_z_valid, self.clip_start, self.clip_len, control_dt)
        else:
            self.grf_z_n = self.grf_xy_n = self.grf_z_valid = self.grf_z_flight = None
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        travel_xy = self.root_p[self.clip_end, :2] - self.root_p[self.clip_start, :2]
        self.clip_velocity_xy = travel_xy / ((self.clip_len - 1).clamp_min(1)[:, None] * control_dt)
        self.q, self.qd = cat(jq), cat(jqd)
        self.root_quat = mat_to_quat(self.root_R)
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        if self.grf_z_flight is not None:
            tracked_names = [kin.body_names[i] for i in kin.tracked_idx]
            if "calcn_r" in tracked_names and "calcn_l" in tracked_names:
                kin_flight = _kinematic_flight_mask(
                    self.body_p,
                    self.body_R,
                    (tracked_names.index("calcn_r"), tracked_names.index("calcn_l")),
                    self.clip_start,
                    self.clip_len,
                    control_dt,
                )
                self.grf_z_flight = (self.grf_z_flight | kin_flight) & (~self.grf_z_valid)
        # 1 s bins for return-based reset sampling
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            for b in range(int(np.ceil(lens[c] / bin_frames))):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * bin_frames)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        bin_clip_end = self.clip_end[self.bin_clip]
        # A terminal-only bin resets one frame earlier so the episode can take a step.
        self.bin_reset_start = torch.minimum(self.bin_start, bin_clip_end - 1)
        self.bin_reset_end = torch.minimum(self.bin_start + bin_frames, bin_clip_end)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            s = bin_start[b]
            e = min(s + bin_frames, int(self.clip_end[bin_clip[b]]) + 1)
            self.frame_bin[s:e] = b

    @staticmethod
    def from_path(path: str, kin: SkeletonKinematics, control_dt: float, device: str, bin_frames: int = 50,
                  *, force_targets: bool = False, force_xy_targets: bool = False, passive_joints=()) -> MotionLib:
        return MotionLib(motion_files(path), kin, control_dt, device, bin_frames, force_targets=force_targets,
                         force_xy_targets=force_xy_targets, passive_joints=passive_joints)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def _flight_mask_from_valid(
    valid: torch.Tensor, clip_start: torch.Tensor, clip_len: torch.Tensor, dt: float,
    *, max_gap_s: float = 0.75, edge_swing_s: float = 0.28, boundary_clear_s: float = 0.32,
    boundary_margin_s: float = 0.04,
) -> torch.Tensor:
    """Boolean per-foot mask of confirmed swing/flight frames (``~valid``) between or flanking valid stances.

    Each stance-adjacent edge is eroded by ``boundary_margin_s`` so ±10–20 ms heel-strike/toe-off timing
    jitter is not over-penalized while mid-swing scuffs remain penalized.
    """
    v_np = valid.detach().cpu().numpy()
    flight = np.zeros_like(v_np, dtype=bool)
    max_gap = round(max_gap_s / dt)
    edge_n = round(edge_swing_s / dt)
    clear_n = round(boundary_clear_s / dt)
    margin = max(0, round(boundary_margin_s / dt))
    for cs, cl in zip(clip_start.tolist(), clip_len.tolist(), strict=True):
        for side in (0, 1):
            vc = v_np[cs : cs + cl, side]
            edges = np.diff(np.r_[False, vc, False].astype(np.int8))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1) - 1
            if not len(starts):
                continue
            a0 = int(starts[0])
            s0 = 0 if a0 < clear_n else max(0, a0 - edge_n)
            e0 = max(s0, a0 - margin)
            flight[cs + s0 : cs + e0, side] = True
            for b_prev, a_next in zip(ends[:-1], starts[1:]):
                if (a_next - b_prev - 1) <= max_gap:
                    s_mid = int(b_prev) + 1 + margin
                    e_mid = int(a_next) - margin
                    if s_mid < e_mid:
                        flight[cs + s_mid : cs + e_mid, side] = True
            b_last = int(ends[-1])
            s_end = b_last + 1 + margin
            e_end = min(cl, b_last + 1 + edge_n)
            if s_end < e_end:
                flight[cs + s_end : cs + e_end, side] = True
    return torch.from_numpy(flight).to(valid.device)


def _kinematic_flight_mask(
    body_p: torch.Tensor,
    body_R: torch.Tensor,
    foot_indices: tuple[int, int],
    clip_start: torch.Tensor,
    clip_len: torch.Tensor,
    dt: float,
    *,
    forefoot_x_m: float = 0.18,
    clearance_m: float = 0.045,
    boundary_margin_s: float = 0.04,
) -> torch.Tensor:
    """Confirmed swing mask from reference foot height ``min(heel_z, forefoot_z)`` above stance floor.

    Covers feet that step off the instrumented treadmill force plate (so ``grf_z_valid`` is sparse/empty)
    without false positives during heel-strike or push-off.
    """
    p_np = body_p.detach().cpu().numpy()
    R_np = body_R.detach().cpu().numpy()
    mins = []
    for idx in foot_indices:
        hz = p_np[:, idx, 2]
        fz = hz + forefoot_x_m * R_np[:, idx, 2, 0]
        mins.append(np.minimum(hz, fz))
    mz = np.stack(mins, axis=-1)
    flight = np.zeros(mz.shape, dtype=bool)
    margin = max(0, round(boundary_margin_s / dt))
    for cs, cl in zip(clip_start.tolist(), clip_len.tolist(), strict=True):
        seg = mz[cs : cs + cl]
        z0 = np.percentile(seg, 10, axis=0)
        raw = (seg - z0) > clearance_m
        for side in (0, 1):
            m_c = raw[:, side]
            if not m_c.any():
                continue
            if margin > 0:
                e_c = m_c.copy()
                for k in range(1, margin + 1):
                    if k < cl:
                        e_c[:-k] &= m_c[k:]
                        e_c[k:] &= m_c[:-k]
                e_c[:margin] = False
                e_c[max(0, cl - margin) :] = False
                flight[cs : cs + cl, side] = e_c
            else:
                flight[cs : cs + cl, side] = m_c
    return torch.from_numpy(flight).to(body_p.device)


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g

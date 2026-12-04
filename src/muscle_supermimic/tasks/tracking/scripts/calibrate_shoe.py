"""Calibrate per-foot Digital Shoe mounts and contact mechanics against 3D GRF, and remove stance foot slip."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation, Slerp

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.assets.robots.mshuman700 import resolve_subject_scale
from muscle_supermimic.tasks.tracking.mdp.motion import motion_files
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import load_foot_shoe, mount_rotation, mounted_anchors


def zero_slip_reference(
    motion: dict[str, np.ndarray],
    shoes: dict[str, object],
    mounts: dict[str, tuple[tuple[float, float, float], float]],
    *,
    contact_band_m: float = 0.0,
    model: mujoco.MjModel | None = None,
    use_force_stance: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Shift pelvis XY smoothly so planted shoe sole anchors remain stationary on ground during stance.

    Args:
        motion: Canonical clip mapping with ``fps``, ``root_pos``, ``root_quat``, ``joint_pos``, ``joint_names``.
        shoes: Loaded ``{"r": shoe_r, "l": shoe_l}`` artifacts.
        mounts: Per-side ``{"r": (offset_xyz_m, pitch_deg), "l": ...}`` mounts on ``calcn_{r,l}``.
        contact_band_m: Height threshold [m] below which sole anchors count as in contact with ``z=0``.
    """
    if model is None:
        model = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(model)
    mj = mujoco.MjData(model)
    fps = float(motion["fps"])
    names = [str(n) for n in motion["joint_names"]]
    j = np.asarray(motion["joint_pos"], dtype=np.float64)[:, [names.index(n) for n in info.indep_names]]
    root_pos = np.asarray(motion["root_pos"], dtype=np.float64)
    root_rot = Rotation.from_quat(np.asarray(motion["root_quat"], dtype=np.float64), scalar_first=True).as_matrix()
    qroot = Rotation.from_matrix(root_rot @ root_offset(model).T).as_quat(scalar_first=True)
    qpos = np.column_stack((root_pos, qroot, info.full_joint_pos(j)[0]))

    n_frames = len(qpos)
    feet = [model.body(f"calcn_{s}").id for s in ("r", "l")]
    anchors = [mounted_anchors(shoes[s], s, *mounts[s], model=model) for s in ("r", "l")]
    foot_pos = np.empty((n_frames, 2, 3), dtype=np.float64)
    foot_rot = np.empty((n_frames, 2, 3, 3), dtype=np.float64)
    for i, q in enumerate(qpos):
        mj.qpos[:] = q
        mujoco.mj_kinematics(model, mj)
        foot_pos[i] = mj.xpos[feet]
        foot_rot[i] = mj.xmat[feet].reshape(2, 3, 3)

    valid_mask = np.asarray(motion["grf_z_valid"], dtype=bool) if "grf_z_valid" in motion else None
    stance_labels = valid_mask if use_force_stance else None
    v_corr = np.zeros((n_frames, 2), dtype=np.float64)
    in_stance = np.zeros(n_frames, dtype=bool)
    before_vel = {}

    def _weighted_slip(si: int, f_pos_side: np.ndarray):
        pts = np.einsum("nj,tij->tni", anchors[si], foot_rot[:, si]) + f_pos_side[:, None, :]
        vel_xy = np.gradient(pts[:, :, :2], 1.0 / fps, axis=0)
        pen = np.maximum(0.0, contact_band_m - pts[:, :, 2]) ** 1.5
        wsum = pen.sum(axis=1, keepdims=True)
        # Near-ground fallback avoids zero weight on initial touchdown frames where 0 < min_z <= contact_band_m.
        soft = np.exp(-np.maximum(0.0, pts[:, :, 2] - pts[:, :, 2].min(axis=1, keepdims=True)) / 0.003)
        soft_w = np.where(wsum > 1e-12, pen, soft)
        v_slip = (soft_w[:, :, None] * vel_xy).sum(axis=1) / np.maximum(soft_w.sum(axis=1, keepdims=True), 1e-12)
        contact = pts[:, :, 2].min(axis=1) <= contact_band_m
        if stance_labels is not None:
            contact = contact | stance_labels[:, si]
        return v_slip, contact

    contact_masks = []
    v_slips = []
    min_stance_frames = min(n_frames, max(3, int(round(0.035 * fps))))  # real stance lasts ~200 ms; short grazes are swing blips
    max_gap_frames = max(2, int(round(0.020 * fps)))
    for si, s in enumerate(("r", "l")):
        v_slip, raw_contact = _weighted_slip(si, foot_pos[:, si])
        v_slips.append(v_slip)
        stance_like = raw_contact & (np.linalg.norm(v_slip, axis=-1) <= 2.2)
        if stance_labels is not None:
            stance_like = stance_like | stance_labels[:, si]
        # Keep only sustained stance runs (>= 35 ms) so brief swing-toe grazes are ignored cleanly.
        idx_c = np.flatnonzero(stance_like)
        filtered = np.zeros(n_frames, dtype=bool)
        if len(idx_c):
            for run in np.split(idx_c, np.flatnonzero(np.diff(idx_c) > max_gap_frames) + 1):
                if len(run) >= min_stance_frames or (stance_labels is not None and stance_labels[run, si].any()):
                    filtered[run] = True
        contact_masks.append(filtered)
        eval_mask = valid_mask[:, si] if valid_mask is not None and valid_mask[:, si].any() else filtered
        before_vel[s] = np.sqrt(np.mean(v_slip[eval_mask] ** 2, axis=0)).tolist() if eval_mask.any() else [0.0, 0.0]

    for f in range(n_frames):
        r_on, l_on = bool(contact_masks[0][f]), bool(contact_masks[1][f])
        if stance_labels is not None and (stance_labels[f, 0] ^ stance_labels[f, 1]):
            si_active = 0 if stance_labels[f, 0] else 1
            v_corr[f] = -v_slips[si_active][f]
            in_stance[f] = True
        elif r_on and l_on:
            v_corr[f] = -0.5 * (v_slips[0][f] + v_slips[1][f])
            in_stance[f] = True
        elif r_on or l_on:
            si_active = 0 if r_on else 1
            v_corr[f] = -v_slips[si_active][f]
            in_stance[f] = True

    # Softly cap extreme single-frame edge slip corrections (e.g. noisy force-plate boundary frames).
    v_norm = np.linalg.norm(v_corr, axis=-1, keepdims=True)
    v_corr = np.where(v_norm > 2.2, v_corr * (2.2 / np.maximum(v_norm, 1e-12)), v_corr)

    st_idx = np.flatnonzero(in_stance)
    delta_p = np.zeros((n_frames, 2), dtype=np.float64)
    if len(st_idx):
        segs = np.split(st_idx, np.flatnonzero(np.diff(st_idx) > max_gap_frames) + 1)
        taper_base = max(1, int(round(0.010 * fps)))
        for seg in segs:
            a, b = int(seg[0]), int(seg[-1])
            vc = v_corr[a : b + 1].copy()
            taper = min(taper_base, (b - a + 1) // 4)
            if taper > 0:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper, dtype=np.float64) / taper))
                if a > 0:
                    vc[:taper] *= ramp[:, None]
                if b < n_frames - 1:
                    vc[-taper:] *= ramp[::-1, None]
            seg_shift = np.zeros_like(vc)
            seg_shift[1:] = np.cumsum(0.5 * (vc[:-1] + vc[1:]), axis=0) / fps
            seg_shift -= seg_shift.mean(axis=0, keepdims=True)
            delta_p[a : b + 1] = seg_shift
        for idx_s in range(len(segs) - 1):
            b, na = int(segs[idx_s][-1]), int(segs[idx_s + 1][0])
            if na > b + 1:
                t_bridge = np.linspace(0.0, 1.0, na - b + 1)[:, None]
                alpha = t_bridge * t_bridge * (3.0 - 2.0 * t_bridge)
                delta_p[b : na + 1] = (1.0 - alpha) * delta_p[b] + alpha * delta_p[na]
        delta_p[: segs[0][0]] = delta_p[segs[0][0]]
        delta_p[segs[-1][-1] :] = delta_p[segs[-1][-1]]

    updated = {k: np.array(v, copy=True) for k, v in motion.items()}
    updated["root_pos"] = root_pos.copy()
    updated["root_pos"][:, :2] += delta_p

    after_vel = {}
    for si, s in enumerate(("r", "l")):
        fp_new = foot_pos[:, si].copy()
        fp_new[:, :2] += delta_p
        v_slip_after, contact = _weighted_slip(si, fp_new)
        eval_mask = valid_mask[:, si] if valid_mask is not None and valid_mask[:, si].any() else contact
        after_vel[s] = np.sqrt(np.mean(v_slip_after[eval_mask] ** 2, axis=0)).tolist() if eval_mask.any() else [0.0, 0.0]

    report = {
        "before_stance_slip_rms_mps": before_vel,
        "after_stance_slip_rms_mps": after_vel,
        "max_root_shift_xy_mm": (np.max(np.abs(delta_p), axis=0) * 1000.0).tolist(),
        "rms_root_shift_xy_mm": (np.sqrt(np.mean(delta_p**2, axis=0)) * 1000.0).tolist(),
    }
    return updated, report


def _clip_kinematics(model: mujoco.MjModel, info: ModelInfo, clip: dict[str, np.ndarray], dt: float) -> dict:
    fps = float(clip["fps"])
    xyz = np.asarray(clip["root_pos"], dtype=np.float64)
    t = np.arange(len(xyz), dtype=np.float64) / fps
    clock = np.arange(round(t[-1] / dt) + 1) * dt
    clock[-1] = t[-1]
    interp = lambda v: np.stack([np.interp(clock, t, col) for col in v.T], -1)
    hips = Slerp(t, Rotation.from_quat(np.asarray(clip["root_quat"], dtype=np.float64), scalar_first=True))(clock).as_matrix()
    qroot = Rotation.from_matrix(hips @ root_offset(model).T).as_quat(scalar_first=True)
    names = [str(n) for n in clip["joint_names"]]
    j = np.asarray(clip["joint_pos"], dtype=np.float64)[:, [names.index(n) for n in info.indep_names]]
    qpos = np.column_stack((interp(xyz), qroot, info.full_joint_pos(interp(j))[0]))

    mj = mujoco.MjData(model)
    feet = [model.body(f"calcn_{s}").id for s in ("r", "l")]
    tali = [model.body(f"talus_{s}").id for s in ("r", "l")]
    poses = np.empty((len(qpos), 2, 7), np.float32)
    com = np.empty((len(qpos), 2, 3), np.float64)
    talus_pos = np.empty((len(qpos), 2, 3), np.float64)
    for i, q in enumerate(qpos):
        mj.qpos[:] = q
        mujoco.mj_kinematics(model, mj)
        poses[i, :, :3] = mj.xpos[feet]
        poses[i, :, 3:] = mj.xquat[feet][:, [1, 2, 3, 0]]
        com[i] = mj.xipos[feet]
        talus_pos[i] = mj.xpos[tali]
    a = Rotation.from_quat(poses[2:, :, 3:].reshape(-1, 4))
    b = Rotation.from_quat(poses[:-2, :, 3:].reshape(-1, 4))
    omega = np.pad((a * b.inv()).as_rotvec().reshape(-1, 2, 3) / (2 * dt), ((1, 1), (0, 0), (0, 0)), mode="edge")
    vel = np.concatenate((np.gradient(com, dt, axis=0), omega), -1).astype(np.float32)
    return {
        "clip": clip,
        "poses": poses,
        "talus_pos": talus_pos,
        "vel": vel,
        "feet": feet,
        "stride": round((1.0 / fps) / dt),
    }


def _extract_stances(kin: dict, side_idx: int) -> list[tuple[np.ndarray, int, int]]:
    valid = np.asarray(kin["clip"]["grf_z_valid"][:, side_idx], dtype=bool)
    idx = np.flatnonzero(valid)
    if not len(idx):
        return []
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
    stride = kin["stride"]
    return [(sp, max(0, (int(sp[0]) - 5) * stride), min(len(kin["poses"]), (int(sp[-1]) + 2) * stride + 1)) for sp in splits]


def evaluate_mount_candidates(
    model: mujoco.MjModel,
    shoe,
    side: str,
    kins: list[dict],
    candidates: list[tuple[float, ...]],
    *,
    bf: float,
    nd: float,
    mu: float,
    dt: float = 0.0005,
    device: str = "cuda:0",
    chunk_size: int = 128,
    moment_lever_m: float = 0.40,
    report_substep_peak: bool = False,
    return_force_trace: bool = False,
) -> list[dict]:
    """Evaluate ``(dx, dy, dz, pitch[, roll, yaw])`` mounts in batched ColumnBed runs."""
    from digital_shoe.column_bed import TOP_BONDED, TOP_FREE, ColumnBed
    from digital_shoe.runtime import FoundationConfig

    si = 0 if side == "r" else 1
    mj0 = mujoco.MjData(model)
    mujoco.mj_kinematics(model, mj0)
    r0 = mj0.xmat[model.body(f"calcn_{side}").id].reshape(3, 3).copy()
    com0 = model.body_ipos[model.body(f"calcn_{side}").id].copy()
    g = shoe.column_bed
    connection = np.where(g.top_bonded, TOP_BONDED, TOP_FREE)
    base_anchors = mounted_anchors(shoe, side, (0.0, 0.0, 0.0), model=model)
    has_3d = all("grf_xyz_n" in k["clip"] for k in kins)
    has_cop = all("cop_xy_m" in k["clip"] and "cop_valid" in k["clip"] for k in kins)
    has_ank_mom = all("ankle_moment_nm" in k["clip"] and "moment_valid" in k["clip"] for k in kins)

    # Flatten all stances across provided clips.
    all_segs = []
    for ki, kin in enumerate(kins):
        for sp, a_i, b_i in _extract_stances(kin, si):
            all_segs.append((ki, sp, a_i, b_i))
    S = len(all_segs)
    if S == 0:
        raise ValueError(f"No valid stances found for side {side!r}")
    T = max(b_i - a_i for _, _, a_i, b_i in all_segs)

    targets = np.concatenate([
        kins[ki]["clip"]["grf_xyz_n"][sp, si] if has_3d else kins[ki]["clip"]["grf_z_n"][sp, si, None]
        for ki, sp, _, _ in all_segs
    ], axis=0)
    if has_cop:
        cop_ref = np.concatenate([kins[ki]["clip"]["cop_xy_m"][sp, si] for ki, sp, _, _ in all_segs], axis=0)
        cop_mask = np.concatenate([kins[ki]["clip"]["cop_valid"][sp, si].astype(bool) for ki, sp, _, _ in all_segs], axis=0)
        z_calcn_ref = np.concatenate(
            [kins[ki]["poses"][sp * kins[ki]["stride"], si, 2] for ki, sp, _, _ in all_segs], axis=0
        )
        f_ref_3 = targets if has_3d else np.column_stack((np.zeros((len(targets), 2)), targets[:, 0]))
        tau_ref_xy = np.column_stack((
            cop_ref[:, 1] * f_ref_3[:, 2] + z_calcn_ref * f_ref_3[:, 1],
            -cop_ref[:, 0] * f_ref_3[:, 2] - z_calcn_ref * f_ref_3[:, 0],
        ))
    if has_ank_mom:
        ank_mom_ref = np.concatenate([kins[ki]["clip"]["ankle_moment_nm"][sp, si] for ki, sp, _, _ in all_segs], axis=0)
        ank_mom_mask = np.concatenate([kins[ki]["clip"]["moment_valid"][sp, si].astype(bool) for ki, sp, _, _ in all_segs], axis=0)
        r_calcn_talus = np.concatenate(
            [
                kins[ki]["poses"][sp * kins[ki]["stride"], si, :3]
                - kins[ki]["talus_pos"][sp * kins[ki]["stride"], si]
                for ki, sp, _, _ in all_segs
            ],
            axis=0,
        )

    out_metrics = []
    for start_c in range(0, len(candidates), chunk_size):
        chunk = candidates[start_c : start_c + chunk_size]
        C = len(chunk)
        N = S * C
        poses_b = np.zeros((T, S, C, 7), np.float32)
        vel_b = np.zeros((T, S, C, 6), np.float32)
        com_b = np.zeros((S, C, 3), np.float32)

        for ci, (dx, dy, dz, *angles) in enumerate(chunk):
            R_loc = r0.T @ mount_rotation(*angles) @ r0
            t_loc = np.array([dx, dy, dz]) @ r0
            com_b[:, ci] = (R_loc.T @ (com0 - t_loc)).astype(np.float32)
            for bi, (ki, _, a_i, b_i) in enumerate(all_segs):
                L = b_i - a_i
                p_raw = kins[ki]["poses"][a_i:b_i, si, :3]
                q_raw = Rotation.from_quat(kins[ki]["poses"][a_i:b_i, si, 3:]).as_matrix()
                poses_b[:L, bi, ci, :3] = p_raw + np.einsum("tij,j->ti", q_raw, t_loc)
                poses_b[:L, bi, ci, 3:] = Rotation.from_matrix(q_raw @ R_loc).as_quat()
                poses_b[L:, bi, ci] = poses_b[L - 1, bi, ci]
                vel_b[:L, bi, ci] = kins[ki]["vel"][a_i:b_i, si]

        bed = ColumnBed(
            base_anchors,
            g.rest_length_m,
            g.area_m2,
            g.neighbors,
            g.spacing_m,
            connection,
            shoe.material,
            FoundationConfig(
                ground_height_m=0.0,
                mu=mu,
                normal_damping=nd,
                bristle_shear_fraction=bf,
                bristle_damping_time_s=4 * dt,
            ),
            np.arange(N, dtype=np.int32),
            wp.array(com_b.reshape(N, 3), dtype=wp.vec3, device=device),
            device=device,
        )
        bed.set_timesteps(dt)
        st = SimpleNamespace(
            body_q=wp.zeros(N, dtype=wp.transform, device=device),
            body_qd=wp.zeros(N, dtype=wp.spatial_vector, device=device),
            body_f=wp.zeros(N, dtype=wp.spatial_vector, device=device),
        )
        bq, bqd, bfo = wp.to_torch(st.body_q), wp.to_torch(st.body_qd), wp.to_torch(st.body_f)
        pq = torch.as_tensor(poses_b.reshape(T, N, 7), device=device)
        pv = torch.as_tensor(vel_b.reshape(T, N, 6), device=device)
        out_w = torch.empty((T, N, 6), dtype=bfo.dtype, device=device)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            for k in range(T):
                bq.copy_(pq[k])
                bqd.copy_(pv[k])
                bed.apply(st)
                out_w[k].copy_(bfo)
        out_w = out_w.view(T, S, C, 6).cpu().numpy()

        if has_cop or has_ank_mom:
            r_calcn_com = np.concatenate(
                [
                    np.einsum(
                        "nij,j->ni",
                        Rotation.from_quat(kins[ki]["poses"][sp * kins[ki]["stride"], si, 3:]).as_matrix(),
                        com0,
                    )
                    for ki, sp, _, _ in all_segs
                ],
                axis=0,
            )

        for ci in range(C):
            wrench = np.concatenate(
                [out_w[sp * kins[ki]["stride"] - a_i, bi, ci] for bi, (ki, sp, a_i, _) in enumerate(all_segs)], axis=0
            )
            pred = wrench[:, :3]
            val = pred if has_3d else pred[:, 2:3]
            err = val - targets
            rmse = np.sqrt(np.mean(err**2, axis=0))
            fz_rmse = float(rmse[2] if has_3d else rmse[0])
            force_rms = float(np.sqrt(np.mean(err**2)))
            extra = {}
            if report_substep_peak:
                peaks = []
                positive_excess = 0.
                for bi, (ki, sp, start, _) in enumerate(all_segs):
                    kin = kins[ki]
                    stride = kin["stride"]
                    lo, hi = sp[0] * stride - start, sp[-1] * stride - start + 1
                    vertical = out_w[lo:hi, bi, ci, 2]
                    idx = int(np.argmax(vertical))
                    target = kin["clip"]["grf_z_n"][:, si]
                    frames = (np.arange(lo, hi) + start) / stride
                    measured = np.interp(frames, np.arange(len(target)), target)
                    positive_excess = max(positive_excess, float(np.max(vertical - measured)))
                    peaks.append({"sim_fz_n": float(vertical[idx]),
                                  "measured_fz_n": float(measured[idx]),
                                  "frame": float(frames[idx]), "clip_index": ki})
                extra["substep_peak"] = max(peaks, key=lambda peak: peak["sim_fz_n"])
                extra["substep_max_positive_excess_n"] = positive_excess
            if return_force_trace:
                extra["force_trace"] = [
                    {"clip_index": ki, "frames": sp.tolist(),
                     "force_xyz_n": out_w[sp * kins[ki]["stride"] - start, bi, ci, :3].tolist()}
                    for bi, (ki, sp, start, _) in enumerate(all_segs)
                ]
            tau_terms = []
            if has_cop and cop_mask.any():
                # Shift ColumnBed's body_f torque from foot COM back to anatomical calcn origin.
                tau_calcn = wrench[:, 3:6] + np.cross(r_calcn_com, pred)
                tau_err = tau_calcn[cop_mask, :2] - tau_ref_xy[cop_mask]
                mom_rmse = np.sqrt(np.mean(tau_err**2, axis=0))
                tau_terms.append(float(np.mean((tau_err / moment_lever_m) ** 2)))
                loaded = cop_mask & (pred[:, 2] > 100.0)
                if loaded.any():
                    zc = z_calcn_ref[loaded]
                    cop_sim_x = -(tau_calcn[loaded, 1] + zc * pred[loaded, 0]) / pred[loaded, 2]
                    cop_sim_y = (tau_calcn[loaded, 0] - zc * pred[loaded, 1]) / pred[loaded, 2]
                    cop_err = np.column_stack((cop_sim_x, cop_sim_y)) - cop_ref[loaded]
                    extra["cop_rmse_mm"] = (np.sqrt(np.mean(cop_err**2, axis=0)) * 1000.0).tolist()
                extra["moment_xy_rmse_nm"] = mom_rmse.tolist()
            if has_ank_mom and ank_mom_mask.any():
                # Compare external shoe moment about talus/ankle directly against Visual3D inverse-dynamics ankle moment.
                tau_ankle = wrench[:, 3:6] + np.cross(r_calcn_talus + r_calcn_com, pred)
                ank_err = tau_ankle[ank_mom_mask, :2] - ank_mom_ref[ank_mom_mask, :2]
                tau_terms.append(float(np.mean((ank_err / moment_lever_m) ** 2)))
                extra["v3d_ankle_moment_xy_rmse_nm"] = np.sqrt(np.mean(ank_err**2, axis=0)).tolist()
            peak_excess = max(0.0, float(extra.get("substep_max_positive_excess_n", 0.0)) - 150.0)
            mount_score = float(np.sqrt(force_rms**2 + (float(np.mean(tau_terms)) if tau_terms else 0.0) + peak_excess**2))
            out_metrics.append({
                "mount": chunk[ci],
                "score": float(np.sqrt(np.mean(err**2))),
                "mount_score_n": mount_score,
                "fz_rmse_n": fz_rmse,
                "rmse_n": rmse.tolist(),
                "mean_err_n": np.mean(err, axis=0).tolist(),
                "sim_fz_mean_n": float(pred[:, 2].mean()),
                "ref_fz_mean_n": float((targets[:, 2] if has_3d else targets[:, 0]).mean()),
                "sim_fz_max_n": float(pred[:, 2].max()),
                "ref_fz_max_n": float((targets[:, 2] if has_3d else targets[:, 0]).max()),
                **extra,
            })
    return out_metrics


def _fit_side_mount(model, shoe, side, kins, init, *, bf, nd, mu, dt, device, wide=False):
    dx0, dy0, dz0, p0 = init
    if wide:
        # Step dz every 2 mm across [-12, 0] mm so stiff vertical contact (~100 N/mm) does not skip between coarse points.
        coarse = list(itertools.product(
            (-0.016, -0.010, -0.006, -0.002, 0.002),
            (dy0,),
            (-0.012, -0.010, -0.008, -0.006, -0.004, -0.002, 0.0, 0.004, 0.008),
            (-7.0, -5.0, -3.0, -1.0, 2.0),
        ))
        dy_fine = np.round(np.clip(dy0 + np.array([-0.008, -0.004, 0.0, 0.004, 0.008]), -0.012, 0.012), 5)
    else:
        coarse = list(itertools.product(
            np.round(dx0 + np.array([-0.003, 0.0, 0.003]), 5),
            np.round(np.clip(dy0 + np.array([-0.003, 0.0, 0.003]), -0.012, 0.012), 5),
            np.round(dz0 + np.array([-0.002, -0.001, 0.0, 0.001, 0.002]), 5),
            np.round(p0 + np.array([-1.5, 0.0, 1.5]), 3),
        ))
        dy_fine = None
    best = min(
        evaluate_mount_candidates(model, shoe, side, kins, coarse, bf=bf, nd=nd, mu=mu, dt=dt, device=device,
                                  report_substep_peak=True),
        key=lambda r: r["mount_score_n"],
    )
    dx1, dy1, dz1, p1 = best["mount"]
    fine = list(itertools.product(
        np.round(dx1 + np.array([-0.002, 0.0, 0.002]), 5),
        dy_fine if dy_fine is not None else np.round(np.clip(dy1 + np.array([-0.002, 0.0, 0.002]), -0.012, 0.012), 5),
        np.round(dz1 + np.array([-0.001, 0.0, 0.001]), 5),
        np.round(p1 + np.array([-1.0, 0.0, 1.0]), 3),
    ))
    return min(
        evaluate_mount_candidates(model, shoe, side, kins, fine, bf=bf, nd=nd, mu=mu, dt=dt, device=device,
                                  report_substep_peak=True),
        key=lambda r: r["mount_score_n"],
    )


def _score_pair(model, shoes, kins, mounts, *, bf, nd, mu, dt, device):
    res = {
        s: evaluate_mount_candidates(model, shoes[s], s, kins, [mounts[s]], bf=bf, nd=nd, mu=mu, dt=dt, device=device,
                                     report_substep_peak=True)[0]
        for s in ("r", "l")
    }
    return float(np.sqrt(0.5 * (res["r"]["mount_score_n"] ** 2 + res["l"]["mount_score_n"] ** 2))), res


def align_clip_height(
    motion: dict[str, np.ndarray],
    shoes: dict[str, object],
    mounts: dict[str, tuple[tuple[float, float, float], float]],
    *,
    bf: float = 0.15,
    nd: float = 0.0,
    mu: float = 0.8,
    dt: float = 0.0005,
    device: str = "cuda:0",
    model: mujoco.MjModel | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Fit a single uniform vertical offset ``dz`` to ``root_pos[:, 2]`` when force data is available.

    Between separate human-subject motion-capture recordings, static marker height datums
    often drift by ~3-5 mm; fitting one clip-wide scalar height offset reconciles total
    vertical load without altering per-foot shoe geometry.
    """
    if "grf_z_valid" not in motion or not np.asarray(motion["grf_z_valid"], dtype=bool).any():
        return {k: np.array(v, copy=True) for k, v in motion.items()}, 0.0
    if model is None:
        model = mshuman700.compiled_model(locomotion=True, digital_shoes=True)
    info = ModelInfo(model)
    kin = [_clip_kinematics(model, info, motion, dt)]
    dz_grid = np.round(np.linspace(-0.010, 0.012, 23), 5)  # 1 mm resolution across [-10, +12] mm
    scores = np.zeros(len(dz_grid), dtype=np.float64)
    for si, s in enumerate(("r", "l")):
        if not np.asarray(motion["grf_z_valid"][:, si], dtype=bool).any():
            continue
        dx, dy, dz, pitch = (*mounts[s][0], mounts[s][1])
        cands = [(dx, dy, dz + float(d_z), pitch) for d_z in dz_grid]
        res = evaluate_mount_candidates(model, shoes[s], s, kin, cands, bf=bf, nd=nd, mu=mu, dt=dt, device=device)
        scores += np.array([r["fz_rmse_n"] ** 2 for r in res])
    best_dz = float(dz_grid[int(np.argmin(scores))])
    updated = {k: np.array(v, copy=True) for k, v in motion.items()}
    updated["root_pos"] = np.asarray(motion["root_pos"], dtype=np.float64).copy()
    updated["root_pos"][:, 2] += best_dz
    return updated, best_dz


def _save_zero_slip_tree(
    source_paths: list[Path], out_dir: Path, shoes: dict[str, object], mounts: dict, model: mujoco.MjModel,
    *, list_out: Path | None = None, common_root: Path | None = None,
    align_height_params: dict | None = None,
    use_force_stance: bool = True,
) -> list[dict]:
    import os

    if common_root is not None:
        base = common_root.resolve()
    elif len(source_paths) == 1:
        base = source_paths[0].resolve().parent
    else:
        base = Path(os.path.commonpath([str(p.resolve().parent) for p in source_paths]))
    reports, rel_list = [], []
    for src in source_paths:
        rel = src.resolve().relative_to(base)
        with np.load(src, allow_pickle=False) as archive:
            clip = {k: archive[k] for k in archive.files}
        dz_clip = 0.0
        if align_height_params is not None:
            clip, dz_clip = align_clip_height(clip, shoes, mounts, model=model, **align_height_params)
        fixed, slip_rep = zero_slip_reference(clip, shoes, mounts, model=model, use_force_stance=use_force_stance)
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **fixed)
        reports.append({"clip": str(rel), "height_offset_m": dz_clip, **slip_rep})
        rel_list.append(str(rel).replace("\\", "/"))
    if list_out is not None:
        list_out.parent.mkdir(parents=True, exist_ok=True)
        list_out.write_text("\n".join(rel_list) + "\n", encoding="utf-8")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-clip", type=Path, nargs="+", required=True,
                        help="Force-supervised training clip(s) or .txt list")
    parser.add_argument("--eval-clip", type=Path, help="Optional held-out force-supervised clip (.npz)")
    parser.add_argument("--right-shoe", type=Path, required=True)
    parser.add_argument("--left-shoe", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--init-offset-m", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--init-pitch-deg", type=float, default=0.0)
    parser.add_argument("--dt", type=float, default=0.0005)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-bristle-shear-fraction", type=float, default=0.15,
                        help="Lower bound on bristle_shear_fraction so the sole retains ground grip without sliding")
    parser.add_argument("--write-zero-slip", type=Path, nargs="+", help="Training clips or .txt list to zero-slip align")
    parser.add_argument("--write-zero-slip-extra", type=Path, nargs="+",
                        help="Additional held-out/eval clips to zero-slip align (excluded from --zero-slip-list-out)")
    parser.add_argument("--zero-slip-out-dir", type=Path, help="Directory to save zero-slip calibrated clips")
    parser.add_argument("--zero-slip-list-out", type=Path, help="Optional .txt train list output path")
    parser.add_argument("--common-root", type=Path, help="Common parent used for relative paths when exporting clips")
    parser.add_argument("--subject-scale", help="Optional SubjectScale JSON path or inline JSON")
    args = parser.parse_args()

    scale = resolve_subject_scale(args.subject_scale)
    model = mshuman700.compiled_model(locomotion=True, digital_shoes=True, subject_scale=scale)
    info = ModelInfo(model)
    shoes = {"r": load_foot_shoe(args.right_shoe, "r"), "l": load_foot_shoe(args.left_shoe, "l")}
    fit_paths = [Path(p) for item in args.fit_clip for p in motion_files(str(item))]
    fit_raws = []
    for path in fit_paths:
        with np.load(path, allow_pickle=False) as f:
            fit_raws.append({k: f[k] for k in f.files})
    eval_raw = None
    if args.eval_clip is not None:
        with np.load(args.eval_clip, allow_pickle=False) as f:
            eval_raw = {k: f[k] for k in f.files}

    init_cand = (*args.init_offset_m, args.init_pitch_deg)
    fit_kin_raw = [_clip_kinematics(model, info, fit_raw, args.dt) for fit_raw in fit_raws]
    _, base_fit = _score_pair(model, shoes, fit_kin_raw, {"r": init_cand, "l": init_cand}, bf=1.0, nd=0.0, mu=0.8, dt=args.dt, device=args.device)
    base_eval = None
    if eval_raw is not None:
        eval_kin_raw = [_clip_kinematics(model, info, eval_raw, args.dt)]
        _, base_eval = _score_pair(model, shoes, eval_kin_raw, {"r": init_cand, "l": init_cand}, bf=1.0, nd=0.0, mu=0.8, dt=args.dt, device=args.device)

    # Pass 1: wide global search per foot with moderate bristle softness so slip bias does not skew height/pitch/moment.
    mounts_p1 = {
        s: _fit_side_mount(model, shoes[s], s, fit_kin_raw, init_cand, bf=0.15, nd=0.0, mu=0.8, dt=args.dt, device=args.device, wide=True)["mount"]
        for s in ("r", "l")
    }
    mounts_dict = {s: (mounts_p1[s][:3], mounts_p1[s][3]) for s in ("r", "l")}

    # Pass 2: remove treadmill stance foot slip from reference motion.
    fit_kin_zs = [_clip_kinematics(model, info, zero_slip_reference(raw, shoes, mounts_dict, model=model)[0], args.dt) for raw in fit_raws]

    # Pass 3: fit shared (bristle_shear_fraction, normal_damping, mu) and polish per-side mounts on zero-slip data.
    # Require non-zero normal_damping only when it improves fit RMSE meaningfully (> 5 N), avoiding brittle impact spikes on unseen trials.
    bf_candidates = tuple(v for v in (0.15, 0.2, 0.3, 0.5, 0.8) if v >= args.min_bristle_shear_fraction - 1e-9)
    if not bf_candidates:
        bf_candidates = (args.min_bristle_shear_fraction,)
    best_phys = (1e9, None)
    for bf in bf_candidates:
        for nd in (0.0, 0.25, 0.5):
            for mu in (0.8, 1.0):
                sc, _ = _score_pair(model, shoes, fit_kin_zs, mounts_p1, bf=bf, nd=nd, mu=mu, dt=args.dt, device=args.device)
                eff = sc + (5.0 if nd > 0.0 else 0.0)
                if eff < best_phys[0]:
                    best_phys = (eff, (bf, nd, mu))
    bf_opt, nd_opt, mu_opt = best_phys[1]
    mounts_opt = {
        s: _fit_side_mount(model, shoes[s], s, fit_kin_zs, mounts_p1[s], bf=bf_opt, nd=nd_opt, mu=mu_opt, dt=args.dt, device=args.device)["mount"]
        for s in ("r", "l")
    }
    mounts_opt_dict = {s: (mounts_opt[s][:3], mounts_opt[s][3]) for s in ("r", "l")}
    fit_zss = [zero_slip_reference(raw, shoes, mounts_opt_dict, model=model) for raw in fit_raws]
    fit_slips = [rep for _, rep in fit_zss]
    fit_kin_zs = [_clip_kinematics(model, info, fixed, args.dt) for fixed, _ in fit_zss]
    _, cal_fit = _score_pair(model, shoes, fit_kin_zs, mounts_opt, bf=bf_opt, nd=nd_opt, mu=mu_opt, dt=args.dt, device=args.device)

    cal_eval = None
    eval_slip = None
    if eval_raw is not None:
        eval_zs, eval_slip = zero_slip_reference(eval_raw, shoes, mounts_opt_dict, model=model, use_force_stance=False)
        eval_kin_zs = [_clip_kinematics(model, info, eval_zs, args.dt)]
        _, cal_eval = _score_pair(model, shoes, eval_kin_zs, mounts_opt, bf=bf_opt, nd=nd_opt, mu=mu_opt, dt=args.dt, device=args.device)

    export_reports = None
    if args.zero_slip_out_dir is not None:
        height_cfg = dict(bf=bf_opt, nd=nd_opt, mu=mu_opt, dt=args.dt, device=args.device)
        train_inputs = [Path(p) for item in args.write_zero_slip for p in motion_files(str(item))] if args.write_zero_slip else fit_paths
        export_reports = _save_zero_slip_tree(
            train_inputs, args.zero_slip_out_dir, shoes, mounts_opt_dict, model,
            list_out=args.zero_slip_list_out, common_root=args.common_root, align_height_params=height_cfg,
        )
        extra_inputs = []
        if args.write_zero_slip_extra:
            for item in args.write_zero_slip_extra:
                extra_inputs.extend(Path(p) for p in motion_files(str(item)))
        elif args.eval_clip is not None and not args.write_zero_slip:
            extra_inputs.append(args.eval_clip)
        if extra_inputs:
            export_reports.extend(_save_zero_slip_tree(
                extra_inputs, args.zero_slip_out_dir, shoes, mounts_opt_dict, model,
                common_root=args.common_root, use_force_stance=False,
            ))

    summary = {
        "subject_scale": scale.to_dict() if scale is not None else None,
        "fit_clip": str(fit_paths[0].resolve()) if len(fit_paths) == 1 else [str(p.resolve()) for p in fit_paths],
        "held_out_clip": str(args.eval_clip.resolve()) if args.eval_clip is not None else None,
        "shoe_mount": {
            "right_artifact": str(args.right_shoe.resolve()),
            "left_artifact": str(args.left_shoe.resolve()),
            "right_offset_m": list(mounts_opt["r"][:3]),
            "left_offset_m": list(mounts_opt["l"][:3]),
            "right_pitch_deg": float(mounts_opt["r"][3]),
            "left_pitch_deg": float(mounts_opt["l"][3]),
            "friction": float(mu_opt),
            "normal_damping": float(nd_opt),
            "bristle_shear_fraction": float(bf_opt),
            "bristle_damping_time_s": float(4 * args.dt),
        },
        "eval_height_offset_m": 0.0,
        "baseline": {"fit": base_fit, "held_out": base_eval},
        "calibrated": {"fit": cal_fit, "held_out": cal_eval},
        "stance_slip": {"fit": fit_slips[0] if len(fit_slips) == 1 else fit_slips, "held_out": eval_slip},
        "exported_clips": export_reports,
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

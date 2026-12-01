"""Offline audit of Digital Shoe column deformation, policy usage vs kinematic replay, and micro-sampled prior accuracy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from muscle_supermimic.rl.supermimic.networks import _ogden_term
from muscle_supermimic.tasks.tracking.mdp.motion import motion_files
from muscle_supermimic.tasks.tracking.scripts.evaluate import build
from muscle_supermimic.utils.rotations import mat_to_quat, mm3, mv3, quat_to_mat, so3_exp, so3_log, yaw_mat


class _SubstepHook:
    """Capture per-substep Digital Shoe ColumnBed deformation and reaction arrays during rollouts."""

    def __init__(self, shoe_contact, decimation: int):
        from digital_shoe.column_bed import TOP_BONDED

        self.sc = shoe_contact
        self.decimation = decimation
        self._orig_apply = shoe_contact.apply
        self.foot_info = []
        for i, (_, bed, _, _) in enumerate(shoe_contact.feet):
            bonded = torch.as_tensor(np.asarray(bed.connection) == TOP_BONDED, device=shoe_contact.touch.device)
            fore = shoe_contact._fore_mask[i].squeeze(-1) > 0.5
            rest = torch.as_tensor(np.array(bed.rest_len, dtype=np.float32, copy=True), device=shoe_contact.touch.device)
            area = torch.as_tensor(np.array(np.broadcast_to(np.asarray(bed.area, np.float32), (bed.column_count,)), copy=True), device=rest.device)
            p0 = bed.bed.params.numpy()[0]
            s_floor = float(p0["stretch_floor"])
            anc_local = np.asarray(bed.anchor_local, dtype=np.float32)
            anc_b = anc_local[bonded.cpu().numpy()]
            x_split = float(0.5 * (anc_b[:, 0].min() + anc_b[:, 0].max()))
            self.foot_info.append({
                "bed": bed,
                "bonded": bonded,
                "bonded_heel": bonded & ~fore,
                "bonded_fore": bonded & fore,
                "rest": rest,
                "area": area,
                "anc_zx": anc_b[:, [2, 0]],  # (width z, length x) in calcn frame
                "x_split": x_split,
                "bonded_area": float(area[bonded].sum().item()),
                "s_floor": s_floor,
                "max_strain_thr": (1.0 - s_floor) - 1e-3,
            })
        self.reset_step()

    def reset_step(self) -> None:
        n = self.sc.nworld
        dev = self.sc.touch.device
        self._n_sub = 0
        self._peak_fz = torch.zeros((n, 2), device=dev)
        self._sub_area_frac = torch.zeros((n, 2), device=dev)
        self._sub_strain_mean = torch.zeros((n, 2), device=dev)
        self._sub_strain_p95 = torch.zeros((n, 2), device=dev)
        self._sub_strain_max = torch.zeros((n, 2), device=dev)
        self._sub_comp_mm_max = torch.zeros((n, 2), device=dev)
        self._sub_bottom_frac = torch.zeros((n, 2), device=dev)
        self._sub_stuck_frac = torch.zeros((n, 2), device=dev)
        self._sub_shear_ratio = torch.zeros((n, 2), device=dev)
        self._sub_cop = torch.zeros((n, 2, 2), device=dev)
        self._sub_fz = torch.zeros((n, 2), device=dev)
        self._sub_heel = torch.zeros((n, 2), device=dev)
        self._sub_fore = torch.zeros((n, 2), device=dev)
        self._sub_unbonded_fz = torch.zeros((n, 2), device=dev)
        self._sub_col_strain = [torch.zeros((n, int(info["bonded"].sum().item())), device=dev) for info in self.foot_info]
        self._sub_col_press = [torch.zeros((n, int(info["bonded"].sum().item())), device=dev) for info in self.foot_info]

    def _wrapped_apply(self, *args, **kwargs) -> None:
        self._orig_apply(*args, **kwargs)
        self._record_substep()

    def _record_substep(self) -> None:
        import warp as wp

        self._n_sub += 1
        for fi, info in enumerate(self.foot_info):
            bed = info["bed"]
            b = info["bonded"]
            comp = wp.to_torch(bed.bed.compression).view(self.sc.nworld, -1)[:, b]
            react = wp.to_torch(bed.bed.reaction).view(self.sc.nworld, -1)
            r_b = react[:, b]
            r_unb = react[:, ~b] if (~b).any() else react[:, :0]
            tang = wp.to_torch(bed.bed.tangential_load).view(self.sc.nworld, -1, 2)[:, b]
            stuck = wp.to_torch(bed.bed.stuck).view(self.sc.nworld, -1)[:, b] > 0
            cop = wp.to_torch(bed.bed.pressure_center).view(self.sc.nworld, -1)
            rest_b = info["rest"][b][None, :]
            area_b = info["area"][b][None, :]

            strain = comp / rest_b
            active = r_b > 1e-3
            n_act = active.sum(-1).clamp(min=1)

            fz = r_b.sum(-1)
            self._peak_fz[:, fi] = torch.maximum(self._peak_fz[:, fi], fz)
            self._sub_fz[:, fi] += fz
            self._sub_unbonded_fz[:, fi] += r_unb.sum(-1) if r_unb.shape[-1] else 0.0
            fore_m = info["bonded_fore"][b][None, :]
            f_fore = (r_b * fore_m).sum(-1)
            self._sub_fore[:, fi] += f_fore
            self._sub_heel[:, fi] += fz - f_fore

            self._sub_area_frac[:, fi] += (area_b * active).sum(-1) / max(info["bonded_area"], 1e-8)
            s_act = torch.where(active, strain, 0.0)
            self._sub_strain_mean[:, fi] += s_act.sum(-1) / n_act
            self._sub_strain_max[:, fi] += s_act.amax(-1)
            self._sub_comp_mm_max[:, fi] += torch.where(active, comp * 1000.0, 0.0).amax(-1)
            self._sub_bottom_frac[:, fi] += ((strain >= info["max_strain_thr"]) & active).sum(-1).float() / n_act
            self._sub_stuck_frac[:, fi] += (stuck & active).sum(-1).float() / n_act

            t_mag = torch.linalg.vector_norm(tang, dim=-1)
            t_sum = torch.where(active, t_mag, 0.0).sum(-1)
            self._sub_shear_ratio[:, fi] += torch.where(fz > 1e-3, t_sum / fz.clamp(min=1e-3), 0.0)
            self._sub_cop[:, fi] += cop
            self._sub_col_strain[fi] += s_act
            self._sub_col_press[fi] += torch.where(active, (r_b / area_b.clamp(min=1e-9)) * 1e-3, 0.0)  # kPa

    def _end_step_strain_p95(self) -> torch.Tensor:
        import warp as wp

        p95 = torch.zeros((self.sc.nworld, 2), device=self.sc.touch.device)
        for fi, info in enumerate(self.foot_info):
            bed, b = info["bed"], info["bonded"]
            comp = wp.to_torch(bed.bed.compression).view(self.sc.nworld, -1)[:, b]
            r_b = wp.to_torch(bed.bed.reaction).view(self.sc.nworld, -1)[:, b]
            strain = comp / info["rest"][b][None, :]
            active = r_b > 1e-3
            n_act = active.sum(-1)
            sorted_s, _ = torch.sort(torch.where(active, strain, -1.0), dim=-1)
            k_off = torch.round(0.05 * (n_act - 1).clamp(min=0).float()).long()
            idx = (strain.shape[-1] - 1 - k_off).clamp(min=0).unsqueeze(-1)
            val = sorted_s.gather(-1, idx).squeeze(-1)
            p95[:, fi] = torch.where(n_act > 0, val, 0.0)
        return p95

    def step_summary(self) -> dict[str, torch.Tensor]:
        d = max(1, self._n_sub)
        out = {
            "peak_fz": self._peak_fz.clone(),
            "area_frac": self._sub_area_frac / d,
            "strain_mean": self._sub_strain_mean / d,
            "strain_p95": self._end_step_strain_p95(),
            "strain_max": self._sub_strain_max / d,
            "comp_mm_max": self._sub_comp_mm_max / d,
            "bottom_frac": self._sub_bottom_frac / d,
            "stuck_frac": self._sub_stuck_frac / d,
            "shear_ratio": self._sub_shear_ratio / d,
            "cop_world_xy": self._sub_cop / d,
            "sub_fz": self._sub_fz / d,
            "sub_heel": self._sub_heel / d,
            "sub_fore": self._sub_fore / d,
            "unbonded_fz": self._sub_unbonded_fz / d,
            "col_strain": [t / d for t in self._sub_col_strain],
            "col_press": [t / d for t in self._sub_col_press],
        }
        self.reset_step()
        return out

    def column_frame(self, world: int, origin: torch.Tensor) -> list[np.ndarray]:
        """World-space endpoints and compression at the last physics substep."""
        import warp as wp

        frames = []
        for (_, bed, carrier, _), info in zip(self.sc.feet, self.foot_info, strict=True):
            pose = wp.to_torch(carrier.body_q)[world]
            rotation = quat_to_mat(pose[[6, 3, 4, 5]])
            local = wp.to_torch(bed.bed.anchor_local)
            anchor = local @ rotation.T + pose[:3] - origin
            top = anchor.clone()
            bottom = anchor.clone()
            top[:, 2] += info["rest"] - wp.to_torch(bed.bed.top).view(self.sc.nworld, -1)[world]
            bottom[:, 2] -= wp.to_torch(bed.bed.bottom).view(self.sc.nworld, -1)[world]
            compression = wp.to_torch(bed.bed.compression).view(self.sc.nworld, -1)[world]
            frames.append(torch.cat((bottom, top, compression[:, None]), dim=1).cpu().numpy())
        return frames

    def __enter__(self):
        self.sc.apply = self._wrapped_apply
        return self

    def __exit__(self, *args):
        self.sc.apply = self._orig_apply


def _micro_prior_16(
    cmd,
    S_t: tuple[torch.Tensor, ...],
    shoe_data: tuple[torch.Tensor, ...],
    dt: float,
    fracs: tuple[float, ...],
    weights: tuple[float, ...],
    solid_pa: float,
    *,
    add_shear: bool = False,
    mu: float = 0.8,
    bf: float = 0.15,
    bristle_time_s: float = 0.002,
    end_for_hf: bool = False,
) -> torch.Tensor:
    """Evaluate generalized K-microsample Hyperfoam prior (16D heading-frame impulse/load targets)."""
    anchors, rest, area, fore, com, ground_h, params = shoe_data
    kin = cmd.kin
    tracked = [kin.body_names[i] for i in kin.tracked_idx]
    all_b = not all(n in tracked for n in ("calcn_r", "calcn_l"))
    names = kin.body_names if all_b else tracked
    r_idx, l_idx = names.index("calcn_r"), names.index("calcn_l")

    P_b, R_b, V_b, W_b = kin.forward(*S_t[:6], all_bodies=all_b)
    Pf = torch.stack((P_b[:, r_idx], P_b[:, l_idx]), 1)
    Rf = torch.stack((R_b[:, r_idx], R_b[:, l_idx]), 1)
    Vf = torch.stack((V_b[:, r_idx], V_b[:, l_idx]), 1)
    Wf = torch.stack((W_b[:, r_idx], W_b[:, l_idx]), 1)
    H_t = yaw_mat(S_t[1]).transpose(-1, -2)

    off_w = torch.einsum("bfik,fck->bfci", Rf, anchors)  # (B, 2, C, 3)
    com_w = mv3(Rf, com[None])
    rel_w = off_w - com_w[:, :, None]
    arm_h = mv3(H_t[:, None, None], rel_w)

    g_eq, alpha, g_eq2, alpha2, beta, om2nu, s_floor, onset_s, onset_p = (
        x[None, :, None] for x in params.unbind(-1)
    )
    floor_cap = (onset_s > 0.0) & (onset_s < s_floor)

    v_col_w = Vf[:, :, None, :] + torch.cross(Wf[:, :, None, :], off_w, dim=-1)
    vz = v_col_w[..., 2]
    v_h = mv3(H_t[:, None, None], v_col_w) if add_shear else None

    w_acc = Pf.new_zeros((Pf.shape[0], 2, 6))
    hf_end = Pf.new_zeros((Pf.shape[0], 2, 2))

    for k, (fr, wt) in enumerate(zip(fracs, weights, strict=True)):
        t_off = fr * dt
        z_c = Pf[..., 2:3] + off_w[..., 2] + t_off * vz
        pen = (ground_h[None, :, None] - z_c).clamp(min=0.0)
        strain = pen / rest[None]
        stretch = (1.0 - strain).clamp(min=s_floor)
        J = stretch**om2nu
        p = _ogden_term(stretch, J, g_eq, alpha, beta) + _ogden_term(stretch, J, g_eq2, alpha2, beta)
        p = torch.where(
            floor_cap,
            p + solid_pa * (strain - (1.0 - s_floor)).clamp(min=0.0),
            torch.where((1.0 - strain) < onset_s, onset_p + solid_pa * (strain - (1.0 - onset_s)), p),
        )
        fn = torch.where(pen > 0.0, p * area[None], 0.0)
        fz = fn.sum(-1)
        f_fore = (fn * fore[None]).sum(-1)
        f_heel = fz - f_fore
        mx_h = (fn * arm_h[..., 1]).sum(-1)
        my_h = (-fn * arm_h[..., 0]).sum(-1)

        if add_shear and v_h is not None:
            kb = bf * g_eq * area[None] / rest[None].clamp(min=1e-4)
            f_lin_x = -kb * bristle_time_s * v_h[..., 0]
            f_lin_y = -kb * bristle_time_s * v_h[..., 1]
            f_lin_mag = torch.hypot(f_lin_x, f_lin_y).clamp(min=1e-8)
            cap = mu * fn
            scale = torch.where(f_lin_mag > cap, cap / f_lin_mag, 1.0)
            fx_c = f_lin_x * scale
            fy_c = f_lin_y * scale
            fx = fx_c.sum(-1)
            fy = fy_c.sum(-1)
            # Torque around foot COM in heading frame: r_h x (fx, fy, fn) + z-shift.
            mz_h = (arm_h[..., 0] * fy_c - arm_h[..., 1] * fx_c).sum(-1)
            # Couple vertical lever (arm_h[..., 2]) to horizontal shear moments.
            mx_h = mx_h - (arm_h[..., 2] * fy_c).sum(-1)
            my_h = my_h + (arm_h[..., 2] * fx_c).sum(-1)
        else:
            fx = fy = mz_h = torch.zeros_like(fz)

        w_acc = w_acc + wt * torch.stack((fx, fy, fz, mx_h, my_h, mz_h), dim=-1)
        if not end_for_hf:
            hf_end = hf_end + wt * torch.stack((f_heel, f_fore), dim=-1)
        elif k == len(fracs) - 1:
            hf_end = torch.stack((f_heel, f_fore), dim=-1)

    r_imp = w_acc[:, 0] * dt
    l_imp = w_acc[:, 1] * dt
    return torch.cat((r_imp, l_imp, hf_end[:, 0], hf_end[:, 1]), dim=-1)


def _load_moment_refs(motion_file: str, m, control_dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load and resample Visual3D ankle/knee moments from clip .npz files onto MotionLib's frame table."""
    files = motion_files(motion_file)
    if len(files) != len(m.clip_len):
        return None
    ank_all, knee_all, mask_all = [], [], []
    has_any = False
    for ci, fpath in enumerate(files):
        n = int(m.clip_len[ci].item())
        with np.load(fpath, allow_pickle=False) as d:
            if not {"ankle_moment_nm", "knee_moment_nm", "moment_valid"} <= set(d.files):
                ank_all.append(np.full((n, 2, 3), np.nan, np.float32))
                knee_all.append(np.full((n, 2, 3), np.nan, np.float32))
                mask_all.append(np.zeros((n, 2), dtype=bool))
                continue
            has_any = True
            fps = float(d["fps"] if "fps" in d.files else d["frequency"])
            am = np.asarray(d["ankle_moment_nm"], dtype=np.float32)
            km = np.asarray(d["knee_moment_nm"], dtype=np.float32)
            mv = np.asarray(d["moment_valid"], dtype=bool)
        T_src = am.shape[0]
        clock = np.arange(n, dtype=np.float64) * (control_dt * fps)
        idx0 = np.clip(np.floor(clock).astype(np.int64), 0, max(T_src - 2, 0))
        alpha = np.clip(clock - idx0, 0.0, 1.0).astype(np.float32)
        idx1 = np.minimum(idx0 + 1, T_src - 1)
        m_valid = (mv[idx0] | (alpha[:, None] == 1.0)) & (mv[idx1] | (alpha[:, None] == 0.0))
        a_res = (1.0 - alpha[:, None, None]) * am[idx0] + alpha[:, None, None] * am[idx1]
        k_res = (1.0 - alpha[:, None, None]) * km[idx0] + alpha[:, None, None] * km[idx1]
        ank_all.append(np.where(m_valid[:, :, None], a_res, np.nan))
        knee_all.append(np.where(m_valid[:, :, None], k_res, np.nan))
        mask_all.append(m_valid)
    if not has_any:
        return None
    return np.concatenate(ank_all, 0), np.concatenate(knee_all, 0), np.concatenate(mask_all, 0)


@torch.no_grad()
def _run_kinematic_replay(
    env, runner, hook: _SubstepHook, clip_idx: int = 0, moment_refs=None
) -> dict:
    """Replay the reference clips at physics_dt (0.5 ms) through the exact live ShoeContact ColumnBed."""
    u, cmd = env.unwrapped, runner.cmd
    m = cmd.motion
    C = len(m.names)
    dec = u.cfg.decimation
    dt = u.step_dt
    ids = torch.arange(C, device=u.device)

    u.reset(env_ids=ids)
    cmd.shoe_contact.reset(ids)
    hook.reset_step()

    records = _init_records(with_wm=False, with_kin=True)
    max_steps = int(m.clip_len.max().item()) - 1
    alive_ever = torch.ones(C, dtype=torch.bool, device=u.device)

    for step_idx in range(max_steps):
        f0 = m.clip_start + step_idx
        alive = (step_idx < (m.clip_len - 1)) & alive_ever
        if not bool(alive.any()):
            break
        f0c = torch.minimum(f0, m.clip_end)
        f1c = torch.minimum(f0 + 1, m.clip_end)

        p0, R0, v0, w0, q0, qd0 = m.ref_state(f0c)
        p1, R1, v1, w1, q1, qd1 = m.ref_state(f1c)
        dR = so3_log(mm3(R0.transpose(-1, -2), R1))

        # Capture start-of-step state S_t cleanly before stepping substeps.
        _write_sim_state(u, cmd, p0, R0, v0, w0, q0, qd0)
        S_t = cmd.read_state()
        cmd.shoe_contact.begin_step()

        with hook:
            for sub in range(dec):
                alpha = (sub + 1) / dec
                ps = p0 + alpha * (p1 - p0)
                Rs = mm3(R0, so3_exp(alpha * dR))
                vs = v0 + alpha * (v1 - v0)
                ws = w0 + alpha * (w1 - w0)
                qs = q0 + alpha * (q1 - q0)
                qds = qd0 + alpha * (qd1 - qd0)
                _write_sim_state(u, cmd, ps, Rs, vs, ws, qs, qds)
                cmd.shoe_contact.apply()

        _append_step(records, cmd, hook.step_summary(), S_t, f0c, alive, S1=cmd.read_state(), moment_refs=moment_refs)

    return _finalize_records(records, runner, m.names, clip_idx=clip_idx)


def _write_sim_state(u, cmd, p, R, v, w, q, qd) -> None:
    import warp as wp

    q = torch.clamp(q, cmd.kin.q_lo, cmd.kin.q_hi)
    q_full, qd_full = cmd.kin.full_joint_state(q, qd)
    R_body = R @ cmd.kin.R_off.T
    quat = mat_to_quat(R_body)
    w_body = mv3(R_body.transpose(-1, -2), w)
    idx = cmd.robot.indexing
    wp_d = u.sim.wp_data
    qp = wp.to_torch(wp_d.qpos)
    qv = wp.to_torch(wp_d.qvel)
    qp[:, idx.free_joint_q_adr] = torch.cat((p + u.scene.env_origins, quat), -1)
    qv[:, idx.free_joint_v_adr] = torch.cat((v, w_body), -1)
    qp[:, idx.joint_q_adr] = q_full
    qv[:, idx.joint_v_adr] = qd_full


@torch.no_grad()
def _run_policy_rollout(
    env, runner, hook: _SubstepHook, ckpt_path: str,
    clip_idx: int = 0, moment_refs=None, capture_gif: bool = False,
    *, capture_columns: bool = False, keep_metric_samples: bool = False,
) -> tuple[dict, str]:
    """Run deterministic policy rollout on the exact same clips and capture ShoeContact column deformation."""
    u, cmd = env.unwrapped, runner.cmd
    m = cmd.motion
    C = len(m.names)
    ci = min(clip_idx, C - 1)
    q_adr = torch.cat((cmd._free_q, cmd.robot.indexing.joint_q_adr.long()))

    ck = runner.load(ckpt_path, load_cfg={"actor": True})
    wm_sd = ck.get("wm")
    has_wm = False
    if wm_sd is not None:
        if "inc_norm.mean" not in wm_sd and "out_norm.mean" in wm_sd:
            wm_sd = {**wm_sd, **{f"inc_norm.{k}": wm_sd[f"out_norm.{k}"] for k in ("mean", "var", "count")}}
        runner.wm.load_state_dict(wm_sd, strict=False)
        runner.wm.eval()
        has_wm = True

    obs = env.reset()[0]
    from tensordict import TensorDict

    obs = TensorDict(obs, batch_size=[C])
    policy = runner.get_inference_policy()
    done_eval = torch.zeros(C, dtype=torch.bool, device=u.device)
    failed = torch.zeros_like(done_eval)
    records = _init_records(with_wm=has_wm, with_kin=True, with_moments=True)
    gif_qpos, gif_act, gif_f, columns = [], [], [], []
    hook.reset_step()

    while not bool(done_eval.all()):
        alive = ~done_eval
        S_t = cmd.read_state()
        f_t = cmd.f.clone()
        a = policy(obs)
        act_t = S_t[6]
        with hook:
            obs, _, dones, _ = env.step(a)
        S1 = cmd.read_state(fresh_touch=True)
        _, _, J_L = cmd.geo.length_moment_arms(S1[4], S1[5])
        F_m = u.sim.data.actuator_force[:, cmd.robot.indexing.ctrl_ids]
        tau_musc = (J_L * F_m.unsqueeze(-1)).sum(-2)
        if capture_gif and bool(alive[ci].item()):
            origin = u.scene.env_origins[ci]
            qp = u.sim.data.qpos[ci, q_adr].clone()
            qp[:3] -= origin
            gif_qpos.append(qp.cpu().numpy())
            gif_act.append(S1[6][ci].cpu().numpy())
            gif_f.append(int(torch.minimum(f_t[ci] + 1, m.clip_end[m.clip_id[f_t[ci]]]).item()))
            if capture_columns:
                columns.append(hook.column_frame(ci, origin))
        wm_c = None
        if has_wm and runner.wm.contact_head:
            _, _, c_out = runner.wm.step(S_t, act_t, S1[6], return_contact=True)
            wm_c = runner.wm.contact(c_out)
            if runner.wm.contact_dim == 10:
                # Pad 10D [R3, L3, HF4] -> 16D [R6, L6, HF4] with NaN moments for uniform logging.
                nan3 = wm_c.new_full((wm_c.shape[0], 3), float("nan"))
                wm_c = torch.cat((wm_c[:, :3], nan3, wm_c[:, 3:6], nan3, wm_c[:, 6:]), dim=-1)
        _append_step(
            records, cmd, hook.step_summary(), S_t, f_t, alive,
            wm_contact_16=wm_c, S1=S1, tau_musc=tau_musc, moment_refs=moment_refs,
        )
        failed |= u.reset_terminated & alive
        done_eval |= dones.bool()
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            obs = TensorDict(u.reset(env_ids=reset_ids)[0], batch_size=[C])

    out = _finalize_records(records, runner, m.names, clip_idx=ci)
    if keep_metric_samples:
        keys = ("alive", "q_sim", "q_ref", "grf_xyz", "ref_fz", "ref_xy", "ref_valid",
                "tau_musc", "ref_ank_mom", "ref_knee_mom", "ref_mom_valid")
        out["_metric_samples"] = {
            key: torch.stack(records[key]).numpy() for key in keys if records.get(key)
        }
    out["n_failed"] = int(failed.sum().item())
    out["failed"] = [m.names[i] for i in failed.nonzero().flatten().tolist()]
    if capture_gif and gif_qpos:
        ref_q, _ = cmd.kin.full_joint_state(m.q, m.qd)
        ref_quat = mat_to_quat(m.root_R @ cmd.kin.R_off.T)
        ref_qpos = torch.cat((m.root_p, ref_quat, ref_q), -1).cpu().numpy()
        out["_gif"] = {
            "qpos": np.asarray(gif_qpos, dtype=np.float64),
            "act": np.asarray(gif_act, dtype=np.float32),
            "ref_qpos": ref_qpos[np.asarray(gif_f, dtype=np.int64)],
            "clip_name": m.names[ci],
            "fps": 1.0 / float(u.step_dt),
        }
        if columns:
            out["_gif"]["columns"] = [np.stack(foot) for foot in zip(*columns, strict=True)]
    return out, f"it={ck.get('iteration', '?')}"


def _init_records(with_wm: bool = False, with_kin: bool = False, with_moments: bool = False) -> dict[str, list]:
    d = {
        "alive": [], "f": [], "S": [], "contact_16": [], "grf_xyz": [],
        "ref_fz": [], "ref_xy": [], "ref_valid": [],
        "peak_fz": [], "area_frac": [], "strain_mean": [], "strain_p95": [], "strain_max": [],
        "comp_mm_max": [], "bottom_frac": [], "stuck_frac": [], "shear_ratio": [],
        "sub_fz": [], "sub_heel": [], "sub_fore": [], "unbonded_fz": [],
        "col_strain_sum": [None, None], "col_press_sum": [None, None], "col_n": [0, 0],
    }
    if with_wm:
        d["wm_contact_16"] = []
    if with_kin:
        d["q_sim"] = []
        d["q_ref"] = []
    if with_moments:
        d["tau_musc"] = []
        d["ref_ank_mom"] = []
        d["ref_knee_mom"] = []
        d["ref_mom_valid"] = []
    return d


def _append_step(
    rec, cmd, summ, S_t, f_t, alive,
    wm_contact_16=None, S1=None, tau_musc=None, moment_refs=None,
) -> None:
    m = cmd.motion
    rec["alive"].append(alive.cpu())
    rec["f"].append(f_t.cpu())
    rec["S"].append(tuple(x.detach().clone() for x in S_t[:6]))
    rec["contact_16"].append(cmd.shoe_contact.heading_contact_targets(S_t[1], include_moments=True).detach().cpu())
    rec["grf_xyz"].append(cmd.shoe_contact.step_force_xyz().detach().cpu())
    fc = torch.minimum(f_t + 1, m.clip_end[m.clip_id[f_t]])
    if m.grf_z_n is not None:
        rec["ref_fz"].append(m.grf_z_n[fc].cpu())
        rec["ref_valid"].append(m.grf_z_valid[fc].cpu())
        rec["ref_xy"].append(m.grf_xy_n[fc].cpu() if m.grf_xy_n is not None else torch.zeros((len(fc), 2, 2)))
    if "q_sim" in rec:
        S_q = S1 if S1 is not None else S_t
        rec["q_sim"].append(S_q[4].detach().cpu())
        rec["q_ref"].append(m.q[fc].detach().cpu())
    if "tau_musc" in rec and tau_musc is not None:
        # Project world Visual3D moments onto the subject's heading-left (+Y_heading) sagittal axis.
        fc_np = fc.detach().cpu().numpy()
        hy = yaw_mat((S1 if S1 is not None else S_t)[1])[:, :2, 1].detach().cpu().numpy()  # (C, 2)
        rec["tau_musc"].append(tau_musc.detach().cpu())
        if moment_refs is not None:
            am, km, mv = moment_refs
            am_y = np.sum(am[fc_np] * hy[:, None, :][:, :, :], axis=-1) if False else (am[fc_np, :, 0] * hy[:, None, 0] + am[fc_np, :, 1] * hy[:, None, 1])
            km_y = km[fc_np, :, 0] * hy[:, None, 0] + km[fc_np, :, 1] * hy[:, None, 1]
            rec["ref_ank_mom"].append(torch.from_numpy(am_y.astype(np.float32)))
            rec["ref_knee_mom"].append(torch.from_numpy(km_y.astype(np.float32)))
            rec["ref_mom_valid"].append(torch.from_numpy(mv[fc_np]))
    for k in ("peak_fz", "area_frac", "strain_mean", "strain_p95", "strain_max", "comp_mm_max",
              "bottom_frac", "stuck_frac", "shear_ratio", "sub_fz", "sub_heel", "sub_fore", "unbonded_fz"):
        rec[k].append(summ[k].cpu())
    for fi in range(2):
        st_f = alive & (summ["sub_fz"][:, fi] > 20.0)
        if st_f.any():
            cs = summ["col_strain"][fi][st_f].sum(0).cpu()
            cp = summ["col_press"][fi][st_f].sum(0).cpu()
            rec["col_strain_sum"][fi] = cs if rec["col_strain_sum"][fi] is None else rec["col_strain_sum"][fi] + cs
            rec["col_press_sum"][fi] = cp if rec["col_press_sum"][fi] is None else rec["col_press_sum"][fi] + cp
            rec["col_n"][fi] += int(st_f.sum().item())
    if wm_contact_16 is not None and "wm_contact_16" in rec:
        rec["wm_contact_16"].append(wm_contact_16.detach().cpu())


@torch.no_grad()
def _finalize_records(rec: dict[str, list], runner, clip_names: list[str], clip_idx: int = 0) -> dict:
    cmd = runner.cmd
    dt = runner.uenv.step_dt
    alive = torch.stack(rec["alive"])  # (T, C)
    T, C = alive.shape
    mask = alive  # (T, C)
    mask_2 = mask.unsqueeze(-1).expand(T, C, 2)

    contact_16 = torch.stack(rec["contact_16"])  # (T, C, 16)
    grf_xyz = torch.stack(rec["grf_xyz"])        # (T, C, 2, 3)

    # Active stance feet (> 20 N mean vertical force)
    fz_foot = torch.stack(rec["sub_fz"])         # (T, C, 2)
    stance = mask_2 & (fz_foot > 20.0)
    impact_peak = torch.stack(rec["peak_fz"])[mask_2].max().item() if mask.any() else 0.0

    # Aggregate column deformation stats on stance foot-steps
    def _stance_mean(key: str) -> float:
        t = torch.stack(rec[key])
        return float(t[stance].mean().item()) if stance.any() else 0.0

    def _stance_pct(key: str, q: float) -> float:
        t = torch.stack(rec[key])
        return float(torch.quantile(t[stance], q).item()) if stance.any() else 0.0

    def _stance_max(key: str) -> float:
        t = torch.stack(rec[key])
        return float(t[stance].max().item()) if stance.any() else 0.0

    sub_heel = torch.stack(rec["sub_heel"])
    sub_fore = torch.stack(rec["sub_fore"])
    tot_h = float(sub_heel[stance].sum().item())
    tot_f = float(sub_fore[stance].sum().item())

    stats = {
        "n_steps": int(mask.sum().item()),
        "stance_foot_frac": float(stance.float().sum().item() / max(int(mask_2.sum().item()), 1)),
        "peak_fz_n": impact_peak,
        "fz_mean_stance_n": float(fz_foot[stance].mean().item()) if stance.any() else 0.0,
        "active_area_frac_mean": _stance_mean("area_frac"),
        "active_area_frac_p95": _stance_pct("area_frac", 0.95),
        "strain_mean_stance": _stance_mean("strain_mean"),
        "strain_p95_mean": _stance_mean("strain_p95"),
        "strain_max_p95": _stance_pct("strain_max", 0.95),
        "strain_max_abs": _stance_max("strain_max"),
        "comp_mm_max_p95": _stance_pct("comp_mm_max", 0.95),
        "comp_mm_max_abs": _stance_max("comp_mm_max"),
        "bottom_out_col_frac": _stance_mean("bottom_frac"),
        "bottom_out_any_step_frac": float((torch.stack(rec["bottom_frac"])[stance] > 0).float().mean().item()) if stance.any() else 0.0,
        "bristle_stuck_frac": _stance_mean("stuck_frac"),
        "shear_to_normal_ratio": _stance_mean("shear_ratio"),
        "heel_load_share": tot_h / max(tot_h + tot_f, 1e-6),
        "unbonded_fz_max_n": float(torch.stack(rec["unbonded_fz"])[mask_2].max().item()) if mask.any() else 0.0,
    }

    if rec["ref_valid"]:
        rv = torch.stack(rec["ref_valid"]) & mask_2
        if rv.any():
            rfz = torch.stack(rec["ref_fz"])[rv]
            rxy = torch.stack(rec["ref_xy"])[rv]
            pfz = grf_xyz[..., 2][rv]
            pxy = grf_xyz[..., :2][rv]
            stats["ref_fz_rmse_n"] = float(torch.sqrt(((pfz - rfz) ** 2).mean()).item())
            stats["ref_fz_bias_n"] = float((pfz - rfz).mean().item())
            stats["ref_fx_rmse_n"] = float(torch.sqrt(((pxy[:, 0] - rxy[:, 0]) ** 2).mean()).item())
            stats["ref_fy_rmse_n"] = float(torch.sqrt(((pxy[:, 1] - rxy[:, 1]) ** 2).mean()).item())

    # Evaluate K-microsample prior variants on the exact S_t sequence of this rollout
    shoe_data = cmd.shoe_contact.shoe_prior_data()
    # Read ShoeContact material friction/bristle config from bed0
    bed0 = cmd.shoe_contact.feet[0][1]
    mu = float(bed0.config.mu)
    bf = float(bed0.config.bristle_shear_fraction)
    bt = float(bed0.config.bristle_damping_time_s)

    variants = {
        "k2_mid_2mpa": ((0.0, 0.5), (0.0, 1.0), 2.0e6, False, False),
        "k4_mid_2mpa": ((0.125, 0.375, 0.625, 0.875), (0.25, 0.25, 0.25, 0.25), 2.0e6, False, False),
        "k5_trap_2mpa": ((0.0, 0.25, 0.5, 0.75, 1.0), (0.125, 0.25, 0.25, 0.25, 0.125), 2.0e6, False, False),
        "k5_trap_5mpa": ((0.0, 0.25, 0.5, 0.75, 1.0), (0.125, 0.25, 0.25, 0.25, 0.125), 5.0e6, False, False),
        "k5_trap_10mpa": ((0.0, 0.25, 0.5, 0.75, 1.0), (0.125, 0.25, 0.25, 0.25, 0.125), 10.0e6, False, False),
        "k5_shear_2mpa": ((0.0, 0.25, 0.5, 0.75, 1.0), (0.125, 0.25, 0.25, 0.25, 0.125), 2.0e6, True, False),
    }

    S_flat = tuple(torch.cat([step_S[i] for step_S in rec["S"]], dim=0) for i in range(6))
    c_true_f = contact_16.reshape(T * C, 16).to(S_flat[0].device)
    st_f = stance.reshape(T * C, 2).to(S_flat[0].device)
    m_f = mask.reshape(T * C).to(S_flat[0].device)

    prior_eval = {}
    for vname, (fr, wt, spa, sh, ehf) in variants.items():
        preds = []
        for s in range(0, T * C, 1024):
            e = min(s + 1024, T * C)
            Ss = tuple(x[s:e] for x in S_flat)
            preds.append(_micro_prior_16(cmd, Ss, shoe_data, dt, fr, wt, spa, add_shear=sh, mu=mu, bf=bf, bristle_time_s=bt, end_for_hf=ehf))
        p16 = torch.cat(preds, dim=0)
        prior_eval[vname] = _compare_16d(p16, c_true_f, st_f, m_f, dt)

    if "wm_contact_16" in rec:
        wm16 = torch.stack(rec["wm_contact_16"]).reshape(T * C, 16).to(S_flat[0].device)
        prior_eval["trained_wm_head"] = _compare_16d(wm16, c_true_f, st_f, m_f, dt)

    stats["prior_comparison"] = prior_eval

    # Store selected-clip time traces (masked to valid alive steps) & per-column stance averages
    ci = min(clip_idx, C - 1)
    al_ci = alive[:, ci].numpy()
    T_ci = int(al_ci.sum()) if al_ci.any() else T

    ref_fz_c = np.full((T_ci, 2), np.nan, dtype=np.float32)
    ref_xy_c = np.full((T_ci, 2, 2), np.nan, dtype=np.float32)
    if rec["ref_valid"]:
        rv_c = torch.stack(rec["ref_valid"])[:T_ci, ci].numpy()
        rfz_c = torch.stack(rec["ref_fz"])[:T_ci, ci].numpy()
        rxy_c = torch.stack(rec["ref_xy"])[:T_ci, ci].numpy()
        ref_fz_c[rv_c] = rfz_c[rv_c]
        ref_xy_c[np.broadcast_to(rv_c[:, :, None], rxy_c.shape)] = rxy_c[np.broadcast_to(rv_c[:, :, None], rxy_c.shape)]

    col_strain_mean = [
        (rec["col_strain_sum"][fi] / max(rec["col_n"][fi], 1)).numpy().tolist() if rec["col_strain_sum"][fi] is not None else []
        for fi in range(2)
    ]
    col_press_mean = [
        (rec["col_press_sum"][fi] / max(rec["col_n"][fi], 1)).numpy().tolist() if rec["col_press_sum"][fi] is not None else []
        for fi in range(2)
    ]
    trace = {
        "clip_names": clip_names,
        "clip_idx": ci,
        "clip_name": clip_names[ci],
        "joint_names": list(cmd.info.indep_names),
        "fz_sim_mean_by_step": (fz_foot * mask_2).sum((1, 2)).div(mask_2.sum((1, 2)).clamp(min=1)).numpy().tolist(),
        "strain_max_clip0": torch.stack(rec["strain_max"])[:T_ci, ci].numpy().tolist(),
        "strain_mean_clip0": torch.stack(rec["strain_mean"])[:T_ci, ci].numpy().tolist(),
        "fz_clip0": fz_foot[:T_ci, ci].numpy().tolist(),
        "grf_xyz_clip0": grf_xyz[:T_ci, ci].numpy().tolist(),
        "ref_fz_clip0": ref_fz_c.tolist(),
        "ref_xy_clip0": ref_xy_c.tolist(),
        "area_clip0": torch.stack(rec["area_frac"])[:T_ci, ci].numpy().tolist(),
        "heel_clip0": sub_heel[:T_ci, ci].numpy().tolist(),
        "fore_clip0": sub_fore[:T_ci, ci].numpy().tolist(),
        "col_strain_mean": col_strain_mean,
        "col_press_mean_kpa": col_press_mean,
    }
    if "q_sim" in rec and rec["q_sim"]:
        qs = torch.stack(rec["q_sim"])
        qr = torch.stack(rec["q_ref"])
        err_deg = torch.rad2deg(qs - qr)[mask]
        stats["joint_rmse_deg"] = float(torch.sqrt((err_deg**2).mean()).item()) if mask.any() else float("nan")
        trace["q_sim_clip"] = qs[:T_ci, ci].numpy().tolist()
        trace["q_ref_clip"] = qr[:T_ci, ci].numpy().tolist()
    if "tau_musc" in rec and rec["tau_musc"]:
        tm = torch.stack(rec["tau_musc"])
        trace["tau_musc_clip"] = tm[:T_ci, ci].numpy().tolist()
        if rec.get("ref_mom_valid"):
            mv_all = torch.stack(rec["ref_mom_valid"]) & mask_2
            am_all = torch.stack(rec["ref_ank_mom"])
            km_all = torch.stack(rec["ref_knee_mom"])
            mv_c = mv_all[:T_ci, ci].numpy()
            am_c = np.where(mv_c, -am_all[:T_ci, ci].numpy(), np.nan)  # internal plantarflexion (+)
            km_c = np.where(mv_c, km_all[:T_ci, ci].numpy(), np.nan)   # resists external flexion (+ knee ext)
            trace["ref_ank_mom_clip"] = am_c.tolist()
            trace["ref_knee_mom_clip"] = km_c.tolist()
    stats["_trace"] = trace
    return stats


def _compare_16d(pred: torch.Tensor, true: torch.Tensor, stance: torch.Tensor, mask: torch.Tensor, dt: float) -> dict[str, float]:
    """Compare predicted 16D heading-frame impulse/load vector against live ColumnBed target in N and N*m."""
    p_w = pred[:, :12].view(-1, 2, 6) / dt  # back to N and N*m
    t_w = true[:, :12].view(-1, 2, 6) / dt
    p_hf = pred[:, 12:].view(-1, 2, 2)
    t_hf = true[:, 12:].view(-1, 2, 2)

    all_m = mask.unsqueeze(-1).expand_as(stance)

    def _rmse(a, b, m):
        d = (a - b)[m]
        d = d[torch.isfinite(d)]
        return float(torch.sqrt((d**2).mean()).item()) if len(d) else float("nan")

    def _mae(a, b, m):
        d = (a - b)[m]
        d = d[torch.isfinite(d)]
        return float(d.abs().mean().item()) if len(d) else float("nan")

    return {
        "fz_rmse_all_n": _rmse(p_w[..., 2], t_w[..., 2], all_m),
        "fz_rmse_stance_n": _rmse(p_w[..., 2], t_w[..., 2], stance),
        "fz_mae_stance_n": _mae(p_w[..., 2], t_w[..., 2], stance),
        "fz_bias_stance_n": float((p_w[..., 2] - t_w[..., 2])[stance].mean().item()) if stance.any() else 0.0,
        "fx_rmse_stance_n": _rmse(p_w[..., 0], t_w[..., 0], stance),
        "fy_rmse_stance_n": _rmse(p_w[..., 1], t_w[..., 1], stance),
        "mx_rmse_stance_nm": _rmse(p_w[..., 3], t_w[..., 3], stance),
        "my_rmse_stance_nm": _rmse(p_w[..., 4], t_w[..., 4], stance),
        "mz_rmse_stance_nm": _rmse(p_w[..., 5], t_w[..., 5], stance),
        "heel_rmse_stance_n": _rmse(p_hf[..., 0], t_hf[..., 0], stance),
        "fore_rmse_stance_n": _rmse(p_hf[..., 1], t_hf[..., 1], stance),
    }


def _make_plot(results: dict[str, dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = list(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)

    # Panel 1: Shoe deformation & usage comparison across Replay vs Policies
    ax = axes[0, 0]
    metrics = [
        ("active_area_frac_mean", "Area frac"),
        ("strain_mean_stance", "Mean strain"),
        ("strain_p95_mean", "p95 strain"),
        ("bottom_out_any_step_frac", "Bottom-out steps"),
        ("heel_load_share", "Heel share"),
        ("bristle_stuck_frac", "Stuck frac"),
    ]
    x = np.arange(len(metrics))
    w = 0.8 / max(len(labels), 1)
    for i, lab in enumerate(labels):
        vals = [results[lab][k] for k, _ in metrics]
        ax.bar(x + (i - (len(labels) - 1) / 2) * w, vals, width=w, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in metrics], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Fraction / Dimensionless")
    ax.set_title("ColumnBed Shoe Usage: Replay vs Policies")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Clip-0 Right/Left Max Strain trajectory (first 250 steps)
    ax = axes[0, 1]
    for lab in labels:
        smax = np.asarray(results[lab]["_trace"]["strain_max_clip0"])[:250, 0]
        ax.plot(np.arange(len(smax)) * 0.01, smax, lw=1.4, label=f"{lab} (R)")
    ax.set_xlabel("Time [s] (clip 0)")
    ax.set_ylabel("Max Bonded Column Strain")
    ax.set_title("Peak Column Strain Time Series (Right Foot, Clip 0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Microsample & Modulus Prior Ablation (Kinematic Replay vs v2 rollout)
    ax = axes[1, 0]
    p_keys = ["k2_mid_2mpa", "k4_mid_2mpa", "k5_trap_2mpa", "k5_trap_5mpa", "k5_trap_10mpa", "k5_shear_2mpa"]
    p_names = ["k2 2MPa", "k4 2MPa", "k5 2MPa", "k5 5MPa", "k5 10MPa", "k5+shear"]
    xp = np.arange(len(p_keys))
    wp_b = 0.8 / max(len(labels), 1)
    for i, lab in enumerate(labels):
        pc = results[lab]["prior_comparison"]
        vals = [pc[k]["fz_rmse_stance_n"] for k in p_keys]
        ax.bar(xp + (i - (len(labels) - 1) / 2) * wp_b, vals, width=wp_b, label=lab)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Stance Fz RMSE vs ColumnBed [N]")
    ax.set_title("Analytical Prior Microsample & Modulus Audit")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Moments & Shear RMSE on Replay vs v2
    ax = axes[1, 1]
    sub_keys = [("k2_mid_2mpa", "k2 2MPa"), ("k5_trap_2mpa", "k5 2MPa"), ("k5_shear_2mpa", "k5+shear")]
    if "trained_wm_head" in results[labels[-1]]["prior_comparison"]:
        sub_keys.append(("trained_wm_head", f"{labels[-1]} WM"))
    target_lab = labels[-1]
    pc = results[target_lab]["prior_comparison"]
    xm = np.arange(len(sub_keys))
    bw = 0.25
    ax.bar(xm - bw, [pc[k]["fx_rmse_stance_n"] for k, _ in sub_keys], width=bw, label="Fx [N]")
    ax.bar(xm, [pc[k]["fy_rmse_stance_n"] for k, _ in sub_keys], width=bw, label="Fy [N]")
    ax.bar(xm + bw, [pc[k]["mx_rmse_stance_nm"] * 10.0 for k, _ in sub_keys], width=bw, label="Mx*10 [0.1 Nm]")
    ax.set_xticks(xm)
    ax.set_xticklabels([n for _, n in sub_keys], fontsize=8)
    ax.set_ylabel("Error")
    ax.set_title(f"Shear & Moment Errors on {target_lab}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _make_heatmap_grf_plot(results: dict[str, dict], hook: _SubstepHook, out_path: Path) -> None:
    """Plot spatial sole pressure/strain heatmaps (kin_replay vs policy) and 3D GRF waveforms."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    labels = list(results.keys())
    ref_lab = labels[0]
    pol_lab = labels[-1]
    fig = plt.figure(figsize=(15, 11.5), dpi=150)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.15, 1.05, 0.95], hspace=0.35, wspace=0.28)

    # Row 1: Stance-mean plantar pressure [kPa] for Left & Right shoes (kin_replay vs policy)
    press_all = []
    for lab in (ref_lab, pol_lab):
        for fi in (0, 1):
            p = np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi], dtype=np.float32)
            if len(p):
                press_all.append(p)
    vmax_p = float(max(np.percentile(np.concatenate(press_all), 99.5), 1.0)) if press_all else 200.0

    # Anatomical left-to-right display: Left foot (fi=1) on left, Right foot (fi=0) on right
    row1_specs = [
        (0, ref_lab, 1, f"{ref_lab} — Left"),
        (1, ref_lab, 0, f"{ref_lab} — Right"),
        (2, pol_lab, 1, f"{pol_lab} — Left"),
        (3, pol_lab, 0, f"{pol_lab} — Right"),
    ]
    sc_ref = None
    for col_i, lab, fi, title in row1_specs:
        ax = fig.add_subplot(gs[0, col_i])
        zx = hook.foot_info[fi]["anc_zx"]
        val = np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi], dtype=np.float32)
        sc = ax.scatter(zx[:, 0] * 100.0, zx[:, 1] * 100.0, c=val, cmap="inferno", vmin=0.0, vmax=vmax_p, s=16, edgecolors="none")
        sc_ref = sc
        ax.axhline(hook.foot_info[fi]["x_split"] * 100.0, color="cyan", ls="--", lw=0.9, alpha=0.8)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Med/Lat z [cm]", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Heel -> Toe x [cm]", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_facecolor("#15151a")
    if sc_ref is not None:
        cax = fig.add_axes([0.92, 0.67, 0.012, 0.21])
        fig.colorbar(sc_ref, cax=cax, label="Mean Stance Pressure [kPa]")

    # Row 2: Difference Heatmaps (policy - kin_replay) in Pressure [kPa] + A/P Load Profile
    diff_vals = [
        np.asarray(results[pol_lab]["_trace"]["col_press_mean_kpa"][fi]) - np.asarray(results[ref_lab]["_trace"]["col_press_mean_kpa"][fi])
        for fi in (0, 1)
    ]
    vlim_d = float(max(np.max(np.abs(np.concatenate(diff_vals))), 10.0)) if all(len(d) for d in diff_vals) else 50.0
    gs_row2 = gs[1, :].subgridspec(1, 3, width_ratios=[1.0, 1.0, 2.2], wspace=0.40)
    sc_diff = None
    diff_axes = []
    for col_i, fi, side_name in ((0, 1, "Left"), (1, 0, "Right")):
        ax = fig.add_subplot(gs_row2[0, col_i])
        diff_axes.append(ax)
        zx = hook.foot_info[fi]["anc_zx"]
        sc_diff = ax.scatter(zx[:, 0] * 100.0, zx[:, 1] * 100.0, c=diff_vals[fi], cmap="RdBu_r", vmin=-vlim_d, vmax=vlim_d, s=16, edgecolors="none")
        ax.axhline(hook.foot_info[fi]["x_split"] * 100.0, color="k", ls="--", lw=0.9, alpha=0.7)
        ax.set_aspect("equal")
        ax.set_title(f"{pol_lab} - {ref_lab}\n({side_name}, kPa)", fontsize=9)
        ax.set_xlabel("Med/Lat z [cm]", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Heel -> Toe x [cm]", fontsize=8)
        ax.tick_params(labelsize=7.5)
    if sc_diff is not None:
        fig.colorbar(sc_diff, ax=diff_axes, fraction=0.032, pad=0.04, label="Delta Pressure [kPa]")

    # Row 2 right side: Anterior-Posterior (Heel -> Toe) binned pressure profile
    ax_ap = fig.add_subplot(gs_row2[0, 2])
    edges = np.linspace(0.0, 23.5, 18)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    for lab, col in ((ref_lab, "#1f77b4"), (pol_lab, "#2ca02c")):
        x_all = np.concatenate([hook.foot_info[fi]["anc_zx"][:, 1] * 100.0 for fi in (0, 1)])
        p_all = np.concatenate([np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi]) for fi in (0, 1)])
        prof = [float(p_all[(x_all >= lo) & (x_all < hi)].mean()) if ((x_all >= lo) & (x_all < hi)).any() else 0.0 for lo, hi in zip(edges[:-1], edges[1:])]
        ax_ap.plot(ctrs, prof, "-o", lw=1.8, ms=4, color=col, label=f"{lab} (kPa)")
    ax_ap.axvline(hook.foot_info[0]["x_split"] * 100.0, color="gray", ls="--", lw=1.0, label="Heel / Forefoot split")
    ax_ap.set_xlabel("Sole Position x: Heel (0) -> Toe (23 cm)", fontsize=8.5)
    ax_ap.set_ylabel("Mean Column Pressure [kPa]", fontsize=8.5)
    ax_ap.set_title("Heel-to-Toe Pressure Distribution (Stance Average)", fontsize=9.5)
    ax_ap.grid(alpha=0.3)
    ax_ap.legend(fontsize=8)

    # Row 3: 3D GRF Time Series on Clip 0 (Right Foot, first 2.5 s)
    grf_ref_z = np.asarray(results[ref_lab]["_trace"]["ref_fz_clip0"], dtype=np.float32)
    grf_ref_xy = np.asarray(results[ref_lab]["_trace"]["ref_xy_clip0"], dtype=np.float32)
    tmax = min(250, len(grf_ref_z))
    t_s = np.arange(tmax) * 0.01
    comp_specs = [
        (0, "Fz (Vertical GRF) [N]", lambda g: g[:tmax, 0, 2], grf_ref_z[:tmax, 0]),
        (1, "Fx (Fore-Aft GRF) [N]", lambda g: g[:tmax, 0, 0], grf_ref_xy[:tmax, 0, 0]),
        (2, "Fy (Mediolateral GRF) [N]", lambda g: g[:tmax, 0, 1], grf_ref_xy[:tmax, 0, 1]),
    ]
    gs_grf = gs[2, :].subgridspec(1, 3, wspace=0.22)
    for ci, title, fn, ref_curve in comp_specs:
        ax = fig.add_subplot(gs_grf[0, ci])
        ax.plot(t_s, ref_curve, "k--", lw=1.5, label="Ref (.npz)")
        for lab, col in ((ref_lab, "#1f77b4"), (pol_lab, "#2ca02c")):
            g = np.asarray(results[lab]["_trace"]["grf_xyz_clip0"], dtype=np.float32)
            ax.plot(t_s, fn(g), lw=1.35, color=col, alpha=0.9, label=lab)
        ax.set_title(f"Clip 0 Right Foot — {title}", fontsize=9)
        ax.set_xlabel("Time [s]", fontsize=8)
        if ci == 0:
            ax.set_ylabel("Force [N]", fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


_PALETTE = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]


def _series_rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else float("nan")


def _plot_grf(results: dict[str, dict], out_path: Path, dt: float = 0.01) -> None:
    """Plot 3D Ground Reaction Forces (Fz, Fx, Fy) for Right & Left feet on the selected clip."""
    import matplotlib.pyplot as plt

    labels = list(results.keys())
    tr0 = results[labels[0]]["_trace"]
    ref_fz = np.asarray(tr0["ref_fz_clip0"], dtype=np.float32)
    ref_xy = np.asarray(tr0["ref_xy_clip0"], dtype=np.float32)
    tmax = len(ref_fz)
    t_s = np.arange(tmax) * dt

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 9.5), dpi=150, sharex=True)
    comp_specs = [
        (0, "Fz (Vertical GRF) [N]", lambda g, s: g[:tmax, s, 2], lambda s: ref_fz[:tmax, s]),
        (1, "Fx (Fore-Aft AP GRF) [N]", lambda g, s: g[:tmax, s, 0], lambda s: ref_xy[:tmax, s, 0]),
        (2, "Fy (Mediolateral GRF) [N]", lambda g, s: g[:tmax, s, 1], lambda s: ref_xy[:tmax, s, 1]),
    ]
    for ri, title, fn, ref_fn in comp_specs:
        for si, side in ((0, "Right Foot"), (1, "Left Foot")):
            ax = axes[ri, si]
            ref_c = ref_fn(si)
            ax.plot(t_s, ref_c, "k--", lw=1.4, label="Ref (.npz)")
            for i, lab in enumerate(labels):
                g = np.asarray(results[lab]["_trace"]["grf_xyz_clip0"], dtype=np.float32)
                n_pts = min(tmax, len(g))
                y = fn(g[:n_pts], si)
                rmse = _series_rmse(y, ref_c[:n_pts])
                ax.plot(t_s[:n_pts], y, lw=1.2, color=_PALETTE[i % len(_PALETTE)], alpha=0.9,
                        label=f"{lab} (RMSE {rmse:.0f} N)")
            if si == 0:
                ax.set_ylabel(title, fontsize=9.5)
            if ri == 0:
                ax.set_title(side, fontsize=11, fontweight="bold")
            if ri == 2:
                ax.set_xlabel("Time [s]", fontsize=9.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper right")

    clip_name = tr0.get("clip_name", "clip")
    fig.suptitle(f"3D Ground Reaction Forces — {clip_name} (Ref vs Replay vs Policy)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_joint_kinematics(results: dict[str, dict], out_path: Path, dt: float = 0.01) -> None:
    """Plot lower-limb joint angles (deg) — Policy vs Reference kinematics."""
    import matplotlib.pyplot as plt

    labels = [k for k in results if k != "kin_replay" and "q_sim_clip" in results[k]["_trace"]]
    if not labels:
        labels = [k for k in results if "q_sim_clip" in results[k]["_trace"]]
    tr0 = results[labels[0]]["_trace"]
    names = tr0["joint_names"]
    q_ref = np.degrees(np.asarray(tr0["q_ref_clip"], dtype=np.float32))
    tmax = len(q_ref)
    t_s = np.arange(tmax) * dt

    joints = [
        ("hip_flexion", "Hip Flexion (+) [deg]"),
        ("hip_adduction", "Hip Adduction (+) [deg]"),
        ("knee_angle", "Knee Flexion (+) [deg]"),
        ("ankle_angle", "Ankle Dorsiflexion (+) [deg]"),
        ("subtalar_angle", "Subtalar Angle (+) [deg]"),
    ]
    fig, axes = plt.subplots(len(joints), 2, figsize=(15.5, 13.0), dpi=150, sharex=True)
    for ri, (base, ylabel) in enumerate(joints):
        for si, (sfx, side_name) in enumerate((("r", "Right Limb"), ("l", "Left Limb"))):
            ax = axes[ri, si]
            jidx = names.index(f"{base}_{sfx}")
            ref_deg = q_ref[:tmax, jidx]
            ax.plot(t_s, ref_deg, "k--", lw=1.4, label="Ref (.npz)")
            for i, lab in enumerate(labels):
                q_sim = np.degrees(np.asarray(results[lab]["_trace"]["q_sim_clip"], dtype=np.float32))
                n_pts = min(tmax, len(q_sim))
                y = q_sim[:n_pts, jidx]
                rmse = _series_rmse(y, ref_deg[:n_pts])
                ax.plot(t_s[:n_pts], y, lw=1.25, color=_PALETTE[(i + 1) % len(_PALETTE)], alpha=0.9,
                        label=f"{lab} ({rmse:.1f} deg)")
            if si == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if ri == 0:
                ax.set_title(side_name, fontsize=11, fontweight="bold")
            if ri == len(joints) - 1:
                ax.set_xlabel("Time [s]", fontsize=9.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper right")

    clip_name = tr0.get("clip_name", "clip")
    fig.suptitle(f"Lower-Limb Joint Kinematics — {clip_name}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_joint_moments(results: dict[str, dict], out_path: Path, dt: float = 0.01) -> None:
    """Plot net internal muscle joint moments (N*m) alongside Visual3D stance reference."""
    import matplotlib.pyplot as plt

    labels = [k for k in results if "tau_musc_clip" in results[k]["_trace"]]
    if not labels:
        return
    tr0 = results[labels[0]]["_trace"]
    names = tr0["joint_names"]
    has_ank = "ref_ank_mom_clip" in tr0
    has_knee = "ref_knee_mom_clip" in tr0
    ref_ank = np.asarray(tr0["ref_ank_mom_clip"], dtype=np.float32) if has_ank else None
    ref_knee = np.asarray(tr0["ref_knee_mom_clip"], dtype=np.float32) if has_knee else None

    rows = [
        ("hip_flexion", "Hip Internal Extension (+)\n[N·m]", None),
        ("knee_angle", "Knee Internal Extension (+)\n[N·m]", ref_knee),
        ("ankle_angle", "Ankle Internal Plantarflexion (+)\n[N·m]", ref_ank),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 9.8), dpi=150, sharex=True)
    for ri, (base, ylabel, ref_arr) in enumerate(rows):
        for si, (sfx, side_name) in enumerate((("r", "Right Limb"), ("l", "Left Limb"))):
            ax = axes[ri, si]
            jidx = names.index(f"{base}_{sfx}")
            ref_c = ref_arr[:, si] if ref_arr is not None else None
            if ref_c is not None and np.isfinite(ref_c).any():
                ax.plot(np.arange(len(ref_c)) * dt, ref_c, "k--", lw=1.5, label="V3D Stance Ref (.npz)")
            for i, lab in enumerate(labels):
                tau = -np.asarray(results[lab]["_trace"]["tau_musc_clip"], dtype=np.float32)[:, jidx]
                t_s = np.arange(len(tau)) * dt
                tag = lab
                if ref_c is not None:
                    n_pts = min(len(tau), len(ref_c))
                    m = np.isfinite(ref_c[:n_pts]) & np.isfinite(tau[:n_pts])
                    if m.sum() > 2:
                        r = float(np.corrcoef(tau[:n_pts][m], ref_c[:n_pts][m])[0, 1])
                        rmse = float(np.sqrt(np.mean((tau[:n_pts][m] - ref_c[:n_pts][m]) ** 2)))
                        tag = f"{lab} (r={r:.2f}, RMSE {rmse:.0f} N·m)"
                ax.plot(t_s, tau, lw=1.25, color=_PALETTE[(i + 1) % len(_PALETTE)], alpha=0.9, label=tag)
            ax.axhline(0.0, color="gray", lw=0.6, alpha=0.5)
            if si == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if ri == 0:
                ax.set_title(side_name, fontsize=11, fontweight="bold")
            if ri == 2:
                ax.set_xlabel("Time [s]", fontsize=9.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper right")

    clip_name = tr0.get("clip_name", "clip")
    fig.suptitle(f"Muscle-Generated Joint Moments (J_L^T F_m vs V3D Stance Reference) — {clip_name}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_shoe_deformation(results: dict[str, dict], hook: _SubstepHook, out_path: Path, dt: float = 0.01) -> None:
    """Dedicated shoe deformation figure: sole pressure, delta pressure, A/P profile, strain traces, usage metrics."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    labels = list(results.keys())
    ref_lab, pol_lab = labels[0], labels[-1]
    tr_ref, tr_pol = results[ref_lab]["_trace"], results[pol_lab]["_trace"]

    fig = plt.figure(figsize=(15.5, 12.0), dpi=150)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.15, 1.05, 1.0], hspace=0.36, wspace=0.30)

    press_all = [
        np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi], dtype=np.float32)
        for lab in (ref_lab, pol_lab) for fi in (0, 1)
        if len(results[lab]["_trace"]["col_press_mean_kpa"][fi])
    ]
    vmax_p = float(max(np.percentile(np.concatenate(press_all), 99.5), 1.0)) if press_all else 200.0
    sc_ref = None
    for col_i, lab, fi, title in (
        (0, ref_lab, 1, f"{ref_lab} — Left"),
        (1, ref_lab, 0, f"{ref_lab} — Right"),
        (2, pol_lab, 1, f"{pol_lab} — Left"),
        (3, pol_lab, 0, f"{pol_lab} — Right"),
    ):
        ax = fig.add_subplot(gs[0, col_i])
        zx = hook.foot_info[fi]["anc_zx"]
        val = np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi], dtype=np.float32)
        sc_ref = ax.scatter(zx[:, 0] * 100.0, zx[:, 1] * 100.0, c=val, cmap="inferno", vmin=0.0, vmax=vmax_p, s=16, edgecolors="none")
        ax.axhline(hook.foot_info[fi]["x_split"] * 100.0, color="cyan", ls="--", lw=0.9, alpha=0.8)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Med/Lat z [cm]", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Heel -> Toe x [cm]", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_facecolor("#15151a")
    if sc_ref is not None:
        cax = fig.add_axes([0.92, 0.67, 0.012, 0.21])
        fig.colorbar(sc_ref, cax=cax, label="Mean Stance Pressure [kPa]")

    diff_vals = [
        np.asarray(tr_pol["col_press_mean_kpa"][fi]) - np.asarray(tr_ref["col_press_mean_kpa"][fi])
        for fi in (0, 1)
    ]
    vlim_d = float(max(np.max(np.abs(np.concatenate(diff_vals))), 10.0)) if all(len(d) for d in diff_vals) else 50.0
    gs_row2 = gs[1, :].subgridspec(1, 3, width_ratios=[1.0, 1.0, 2.2], wspace=0.40)
    sc_diff, diff_axes = None, []
    for col_i, fi, side_name in ((0, 1, "Left"), (1, 0, "Right")):
        ax = fig.add_subplot(gs_row2[0, col_i])
        diff_axes.append(ax)
        zx = hook.foot_info[fi]["anc_zx"]
        sc_diff = ax.scatter(zx[:, 0] * 100.0, zx[:, 1] * 100.0, c=diff_vals[fi], cmap="RdBu_r", vmin=-vlim_d, vmax=vlim_d, s=16, edgecolors="none")
        ax.axhline(hook.foot_info[fi]["x_split"] * 100.0, color="k", ls="--", lw=0.9, alpha=0.7)
        ax.set_aspect("equal")
        ax.set_title(f"{pol_lab} - {ref_lab}\n({side_name}, kPa)", fontsize=9)
        ax.set_xlabel("Med/Lat z [cm]", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Heel -> Toe x [cm]", fontsize=8)
        ax.tick_params(labelsize=7.5)
    if sc_diff is not None:
        fig.colorbar(sc_diff, ax=diff_axes, fraction=0.032, pad=0.04, label="Delta Pressure [kPa]")

    ax_ap = fig.add_subplot(gs_row2[0, 2])
    edges = np.linspace(0.0, 23.5, 18)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    for i, lab in enumerate(labels):
        x_all = np.concatenate([hook.foot_info[fi]["anc_zx"][:, 1] * 100.0 for fi in (0, 1)])
        p_all = np.concatenate([np.asarray(results[lab]["_trace"]["col_press_mean_kpa"][fi]) for fi in (0, 1)])
        prof = [float(p_all[(x_all >= lo) & (x_all < hi)].mean()) if ((x_all >= lo) & (x_all < hi)).any() else 0.0 for lo, hi in zip(edges[:-1], edges[1:])]
        ax_ap.plot(ctrs, prof, "-o", lw=1.7, ms=3.5, color=_PALETTE[i % len(_PALETTE)], label=f"{lab}")
    ax_ap.axvline(hook.foot_info[0]["x_split"] * 100.0, color="gray", ls="--", lw=1.0, label="Heel / Forefoot split")
    ax_ap.set_xlabel("Sole Position x: Heel (0) -> Toe (23 cm)", fontsize=8.5)
    ax_ap.set_ylabel("Mean Pressure [kPa]", fontsize=8.5)
    ax_ap.set_title("Heel-to-Toe Pressure Profile (Stance Average)", fontsize=9.5)
    ax_ap.grid(alpha=0.3)
    ax_ap.legend(fontsize=7.5)

    # Row 3: Peak strain trace | Heel vs Forefoot force | ColumnBed Usage bars
    gs_row3 = gs[2, :].subgridspec(1, 3, wspace=0.28)
    ax_str = fig.add_subplot(gs_row3[0, 0])
    for i, lab in enumerate(labels):
        smax = np.asarray(results[lab]["_trace"]["strain_max_clip0"])[:300, 0]
        ax_str.plot(np.arange(len(smax)) * dt, smax, lw=1.25, color=_PALETTE[i % len(_PALETTE)], label=f"{lab} (R)")
    ax_str.set_title("Peak Column Strain (Right Foot)", fontsize=9.5)
    ax_str.set_xlabel("Time [s]", fontsize=8)
    ax_str.set_ylabel("Max Bonded Strain", fontsize=8)
    ax_str.grid(alpha=0.3)
    ax_str.legend(fontsize=7.5)

    ax_hf = fig.add_subplot(gs_row3[0, 1])
    heel_p = np.asarray(tr_pol["heel_clip0"])[:300, 0]
    fore_p = np.asarray(tr_pol["fore_clip0"])[:300, 0]
    heel_r = np.asarray(tr_ref["heel_clip0"])[:300, 0]
    fore_r = np.asarray(tr_ref["fore_clip0"])[:300, 0]
    ax_hf.plot(np.arange(len(heel_r)) * dt, heel_r, "k:", lw=1.1, label=f"{ref_lab} Heel")
    ax_hf.plot(np.arange(len(fore_r)) * dt, fore_r, "k--", lw=1.1, label=f"{ref_lab} Fore")
    ax_hf.plot(np.arange(len(heel_p)) * dt, heel_p, color="#d62728", lw=1.2, label=f"{pol_lab} Heel")
    ax_hf.plot(np.arange(len(fore_p)) * dt, fore_p, color="#2ca02c", lw=1.2, label=f"{pol_lab} Fore")
    ax_hf.set_title("Heel vs Forefoot Fz (Right Foot)", fontsize=9.5)
    ax_hf.set_xlabel("Time [s]", fontsize=8)
    ax_hf.set_ylabel("Force [N]", fontsize=8)
    ax_hf.grid(alpha=0.3)
    ax_hf.legend(fontsize=7)

    ax_bar = fig.add_subplot(gs_row3[0, 2])
    metrics = [
        ("active_area_frac_mean", "Area"),
        ("strain_mean_stance", "MeanStr"),
        ("strain_p95_mean", "p95Str"),
        ("bottom_out_any_step_frac", "BotOut"),
        ("heel_load_share", "HeelSh"),
        ("bristle_stuck_frac", "Stuck"),
    ]
    x = np.arange(len(metrics))
    w = 0.8 / max(len(labels), 1)
    for i, lab in enumerate(labels):
        vals = [results[lab][k] for k, _ in metrics]
        ax_bar.bar(x + (i - (len(labels) - 1) / 2) * w, vals, width=w, color=_PALETTE[i % len(_PALETTE)], label=lab)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([n for _, n in metrics], rotation=20, ha="right", fontsize=8)
    ax_bar.set_ylabel("Fraction", fontsize=8)
    ax_bar.set_title("Overall ColumnBed Usage", fontsize=9.5)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(fontsize=7.5)

    clip_name = tr_pol.get("clip_name", "clip")
    fig.suptitle(f"Digital Shoe Contact Deformation — {clip_name}", fontsize=12.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_running_gif(
    gif_data: dict,
    subject_scale,
    out_path: Path,
    *,
    ghost: bool = True,
    max_seconds: float = 4.5,
    gif_fps: int = 25,
    width: int = 720,
    height: int = 480,
) -> None:
    """Render an animated GIF of the running skeleton using render.py's MuJoCo studio scene."""
    import mujoco
    from PIL import Image

    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec as mshuman700_spec
    from muscle_supermimic.tasks.tracking.scripts.render import build_scene, render as render_frames

    spec_fn = lambda: mshuman700_spec(locomotion=True, digital_shoes=True, subject_scale=subject_scale)
    entity = spec_fn().compile()
    m = build_scene(spec_fn, ghost=ghost)
    foot_bodies = {"robot/calcn_r", "robot/toes_r", "robot/calcn_l", "robot/toes_l"}
    feet = [
        g for g in range(m.ngeom)
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH and m.body(m.geom_bodyid[g]).name in foot_bodies
    ]

    src_fps = float(gif_data["fps"])
    every = max(1, round(src_fps / gif_fps))
    n_max = min(len(gif_data["qpos"]), int(max_seconds * src_fps))
    idx = slice(0, n_max, every)
    q = (
        np.concatenate((gif_data["qpos"][idx], gif_data["ref_qpos"][idx]), -1)
        if ghost
        else gif_data["qpos"][idx]
    )
    act = gif_data["act"][idx]
    frames, _ = render_frames(m, entity, q, width, height, feet, act)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).quantize(colors=128) for f in frames]
    duration_ms = max(20, round(1000.0 * every / src_fps))
    imgs[0].save(
        out_path, save_all=True, append_images=imgs[1:], duration=duration_ms, loop=0, optimize=False
    )
    print(f"Saved skeleton running GIF -> {out_path} ({len(imgs)} frames @ {src_fps / every:.1f} fps, {out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed")
    ap.add_argument("--motion-file", required=True)
    ap.add_argument("--shoe-calibration", type=Path, required=True)
    ap.add_argument("--checkpoints", nargs="*", default=[], help="Optional label=path entries to audit alongside kinematic replay")
    ap.add_argument("--decimation", type=int, default=20)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--clip-index", type=int, default=0, help="Clip index for per-clip waveform plots and GIF")
    ap.add_argument("--gif-seconds", type=float, default=4.5, help="Max duration [s] for the skeleton running GIF")
    ap.add_argument("--results-dir", type=Path, default=None, help="Directory to write all 4 figures, GIF, and JSON")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-plot", type=Path, default=None)
    ap.add_argument("--out-grf-heatmap", type=Path, default=None)
    ap.add_argument("--out-grf", type=Path, default=None)
    ap.add_argument("--out-kinematics", type=Path, default=None)
    ap.add_argument("--out-moments", type=Path, default=None)
    ap.add_argument("--out-shoe", type=Path, default=None)
    ap.add_argument("--out-gif", type=Path, default=None)
    args = ap.parse_args()

    if args.results_dir:
        d = args.results_dir
        args.out_grf = args.out_grf or (d / "grf.png")
        args.out_kinematics = args.out_kinematics or (d / "joint_kinematics.png")
        args.out_moments = args.out_moments or (d / "joint_moments.png")
        args.out_shoe = args.out_shoe or (d / "shoe_deformation.png")
        args.out_gif = args.out_gif or (d / "skeleton_running.gif")
        args.out_json = args.out_json or (d / "audit.json")

    cal = json.loads(args.shoe_calibration.read_text(encoding="utf-8"))
    subject_scale = cal.get("subject_scale")
    env, runner = build(
        args.task, args.motion_file, args.device, copies=1,
        decimation=args.decimation, stride=args.stride,
        shoe_mount=cal["shoe_mount"], subject_scale=subject_scale,
    )
    hook = _SubstepHook(runner.cmd.shoe_contact, args.decimation)
    moment_refs = _load_moment_refs(args.motion_file, runner.cmd.motion, float(runner.uenv.step_dt))

    results: dict[str, dict] = {}
    t0 = time.time()
    print("[audit] running kin_replay...", flush=True)
    results["kin_replay"] = _run_kinematic_replay(
        env, runner, hook, clip_idx=args.clip_index, moment_refs=moment_refs
    )
    print(f"[audit] kin_replay done in {time.time() - t0:.1f}s ({results['kin_replay']['n_steps']} steps)", flush=True)

    for ci, entry in enumerate(args.checkpoints):
        if "=" in entry:
            label, path = entry.split("=", 1)
        else:
            label, path = Path(entry).parent.name, entry
        t1 = time.time()
        print(f"[audit] running {label}...", flush=True)
        res, it_tag = _run_policy_rollout(
            env, runner, hook, path,
            clip_idx=args.clip_index, moment_refs=moment_refs,
            capture_gif=(args.out_gif is not None and ci == len(args.checkpoints) - 1),
        )
        res["checkpoint_tag"] = it_tag
        results[label] = res
        print(f"[audit] {label} ({it_tag}) done in {time.time() - t1:.1f}s (failed={res['n_failed']})", flush=True)

    print("\n=== SHOE CONTACT DEFORMATION AUDIT (ColumnBed) ===")
    cols = [
        ("stance_foot_frac", "stance"),
        ("active_area_frac_mean", "area"),
        ("strain_mean_stance", "str_mean"),
        ("strain_p95_mean", "str_p95"),
        ("strain_max_p95", "smax_p95"),
        ("strain_max_abs", "smax_abs"),
        ("comp_mm_max_abs", "cmax_mm"),
        ("bottom_out_any_step_frac", "bot_step"),
        ("heel_load_share", "heel"),
        ("bristle_stuck_frac", "stuck"),
        ("shear_to_normal_ratio", "|Ft|/Fn"),
        ("peak_fz_n", "peakFz"),
        ("ref_fz_rmse_n", "refFzRMSE"),
    ]
    hdr = f"{'Source':20s} " + " ".join(f"{name:>9s}" for _, name in cols)
    print(hdr)
    print("-" * len(hdr))
    for lab, r in results.items():
        row = f"{lab[:20]:20s} " + " ".join(f"{r.get(k, float('nan')):>9.3f}" for k, _ in cols)
        if "n_failed" in r:
            row += f"  fail={r['n_failed']}"
        print(row)

    print("\n=== ANALYTICAL PRIOR MICROSAMPLE & MODULUS AUDIT (vs live ColumnBed 16D) ===")
    for lab, r in results.items():
        print(f"\n[{lab}]")
        phdr = f"  {'Variant':18s} {'FzAll':>7s} {'FzStn':>7s} {'FzBias':>7s} {'FxStn':>7s} {'FyStn':>7s} {'MxStn':>7s} {'MyStn':>7s} {'MzStn':>7s} {'Heel':>7s} {'Fore':>7s}"
        print(phdr)
        for vname, m in r["prior_comparison"].items():
            print(
                f"  {vname:18s} {m['fz_rmse_all_n']:7.1f} {m['fz_rmse_stance_n']:7.1f} "
                f"{m['fz_bias_stance_n']:7.1f} {m['fx_rmse_stance_n']:7.1f} {m['fy_rmse_stance_n']:7.1f} "
                f"{m['mx_rmse_stance_nm']:7.2f} {m['my_rmse_stance_nm']:7.2f} {m['mz_rmse_stance_nm']:7.2f} "
                f"{m['heel_rmse_stance_n']:7.1f} {m['fore_rmse_stance_n']:7.1f}"
            )

    dt = float(runner.uenv.step_dt)
    if args.out_plot:
        _make_plot(results, args.out_plot)
        print(f"\nSaved plot -> {args.out_plot}")

    if args.out_grf_heatmap:
        _make_heatmap_grf_plot(results, hook, args.out_grf_heatmap)
        print(f"Saved GRF + heatmap plot -> {args.out_grf_heatmap}")

    if args.out_grf:
        _plot_grf(results, args.out_grf, dt=dt)
        print(f"Saved GRF figure -> {args.out_grf}")

    if args.out_kinematics:
        _plot_joint_kinematics(results, args.out_kinematics, dt=dt)
        print(f"Saved joint kinematics figure -> {args.out_kinematics}")

    if args.out_moments:
        _plot_joint_moments(results, args.out_moments, dt=dt)
        print(f"Saved joint moments figure -> {args.out_moments}")

    if args.out_shoe:
        _plot_shoe_deformation(results, hook, args.out_shoe, dt=dt)
        print(f"Saved shoe deformation figure -> {args.out_shoe}")

    if args.out_gif:
        gif_src = next((r["_gif"] for r in reversed(list(results.values())) if "_gif" in r), None)
        if gif_src is not None:
            _render_running_gif(gif_src, subject_scale, args.out_gif, max_seconds=args.gif_seconds)

    if args.out_json:
        clean = {k: {kk: vv for kk, vv in v.items() if kk not in ("_trace", "_gif")} for k, v in results.items()}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()

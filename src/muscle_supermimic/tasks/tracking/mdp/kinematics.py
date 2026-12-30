"""Differentiable forward kinematics of a musculoskeletal model in torch, built from the compiled MJCF.

Unlike the G1 (one hinge per link, at the link origin), the human skeletons have bodies with several
joints in sequence (MS-Human-700's knee carries 3 slides + 3 hinges), joints away from the body origin,
welded bodies (vertebrae, sternum) and joints that are polynomial functions of an independent joint
(``<equality>`` couplers, 42 in MS-Human-700). The FK here replicates ``mj_kinematics`` exactly for all
of that, takes only the independent coordinates, and propagates link-origin velocities alongside, so the
same function labels reference motions, simulator transitions and world-model predictions.

Only bodies on the path to a tracked body are evaluated; joint-less bodies on that path are folded
into their children's fixed offsets.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np
import torch
import warp as wp

wp.set_module_options({"fast_math": True})

from muscle_supermimic.assets.robots.model_info import ModelInfo, root_offset
from muscle_supermimic.utils.rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat, skew

_WP_KIN_READY = False


def _kin_warp_stream(dev, torch_dev):
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@wp.func
def _wp_kin_rodrigues(axis: wp.vec3, angle: float) -> wp.mat33:
    x = axis[0]
    y = axis[1]
    z = axis[2]
    c = wp.cos(angle)
    s = wp.sin(angle)
    C = 1.0 - c
    return wp.mat33(
        c + x * x * C, x * y * C - z * s, x * z * C + y * s,
        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
        z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    )


@wp.func
def _wp_kin_skew(v: wp.vec3) -> wp.mat33:
    return wp.mat33(
        0.0, -v[2], v[1],
        v[2], 0.0, -v[0],
        -v[1], v[0], 0.0,
    )


@wp.func
def _wp_kin_outer(a: wp.vec3, b: wp.vec3) -> wp.mat33:
    return wp.mat33(
        a[0] * b[0], a[0] * b[1], a[0] * b[2],
        a[1] * b[0], a[1] * b[1], a[1] * b[2],
        a[2] * b[0], a[2] * b[1], a[2] * b[2],
    )


@wp.func
def _wp_kin_eval_joint(
    q: wp.array2d[float],
    qd: wp.array2d[float],
    b: int,
    jt: int,
    j_is_coupled: wp.array[int],
    j_src_col: wp.array[int],
    j_q0: wp.array[float],
    c_src: wp.array[int],
    c_coef: wp.array2d[float],
    c_q0: wp.array[float],
    c_src_q0: wp.array[float],
) -> tuple[float, float, float, float, int]:
    if j_is_coupled[jt] == 0:
        src = j_src_col[jt]
        return q[b, src] - j_q0[jt], qd[b, src], 1.0, 0.0, src
    c_idx = j_src_col[jt]
    src = c_src[c_idx]
    d = q[b, src] - c_src_q0[c_idx]
    c0 = c_coef[c_idx, 0]
    c1 = c_coef[c_idx, 1]
    c2 = c_coef[c_idx, 2]
    c3 = c_coef[c_idx, 3]
    c4 = c_coef[c_idx, 4]
    qc = c_q0[c_idx] + c0 + d * (c1 + d * (c2 + d * (c3 + d * c4)))
    dqc = c1 + d * (2.0 * c2 + d * (3.0 * c3 + d * 4.0 * c4))
    ddqc = 2.0 * c2 + d * (6.0 * c3 + d * 12.0 * c4)
    return qc - j_q0[jt], dqc * qd[b, src], dqc, ddqc, src


@wp.kernel
def _kin_fk_fwd_kernel(
    p_in: wp.array[wp.vec3],
    R_in: wp.array[wp.mat33],
    v_in: wp.array[wp.vec3],
    w_in: wp.array[wp.vec3],
    q: wp.array2d[float],
    qd: wp.array2d[float],
    nb: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
    R_off_T: wp.array[wp.mat33],
    body_jnt_adr: wp.array[int],
    body_jnt_num: wp.array[int],
    j_slide: wp.array[int],
    j_axis: wp.array[wp.vec3],
    j_pos: wp.array[wp.vec3],
    j_has_pos: wp.array[int],
    j_q0: wp.array[float],
    j_is_coupled: wp.array[int],
    j_src_col: wp.array[int],
    c_src: wp.array[int],
    c_coef: wp.array2d[float],
    c_q0: wp.array[float],
    c_src_q0: wp.array[float],
    P_out: wp.array2d[wp.vec3],
    R_out: wp.array2d[wp.mat33],
    V_out: wp.array2d[wp.vec3],
    W_out: wp.array2d[wp.vec3],
):
    b = wp.tid()
    RoffT = R_off_T[0]
    for i in range(nb):
        par = parent[i]
        if par < 0:
            P_out[b, i] = p_in[b]
            R_out[b, i] = R_in[b] * RoffT
            V_out[b, i] = v_in[b]
            W_out[b, i] = w_in[b]
        else:
            pp = P_out[b, par]
            Rp = R_out[b, par]
            off_w = Rp * off_p[i]
            pi = pp + off_w
            Ri = Rp * off_R[i]
            vi = V_out[b, par] + wp.cross(W_out[b, par], off_w)
            wi = W_out[b, par]
            adr = body_jnt_adr[i]
            num = body_jnt_num[i]
            for k in range(num):
                jt = adr + k
                qj, qdj, _dqc, _ddqc, _src = _wp_kin_eval_joint(
                    q, qd, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                )
                axis_w = Ri * j_axis[jt]
                if j_slide[jt] != 0:
                    dp = axis_w * qj
                    pi = pi + dp
                    vi = vi + wp.cross(wi, dp) + axis_w * qdj
                elif j_has_pos[jt] == 0:
                    wi = wi + axis_w * qdj
                    Ri = Ri * _wp_kin_rodrigues(j_axis[jt], qj)
                else:
                    jp = j_pos[jt]
                    off0 = Ri * jp
                    anchor = pi + off0
                    va = vi + wp.cross(wi, off0)
                    wi = wi + axis_w * qdj
                    Ri = Ri * _wp_kin_rodrigues(j_axis[jt], qj)
                    off1 = Ri * jp
                    pi = anchor - off1
                    vi = va - wp.cross(wi, off1)
            P_out[b, i] = pi
            R_out[b, i] = Ri
            V_out[b, i] = vi
            W_out[b, i] = wi


@wp.kernel
def _kin_fk_bwd_kernel(
    q: wp.array2d[float],
    qd: wp.array2d[float],
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    V: wp.array2d[wp.vec3],
    W: wp.array2d[wp.vec3],
    gP: wp.array2d[wp.vec3],
    gR: wp.array2d[wp.mat33],
    gV: wp.array2d[wp.vec3],
    gW: wp.array2d[wp.vec3],
    nb: int,
    nq: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
    R_off: wp.array[wp.mat33],
    body_jnt_adr: wp.array[int],
    body_jnt_num: wp.array[int],
    j_slide: wp.array[int],
    j_axis: wp.array[wp.vec3],
    j_pos: wp.array[wp.vec3],
    j_has_pos: wp.array[int],
    j_q0: wp.array[float],
    j_is_coupled: wp.array[int],
    j_src_col: wp.array[int],
    c_src: wp.array[int],
    c_coef: wp.array2d[float],
    c_q0: wp.array[float],
    c_src_q0: wp.array[float],
    grad_p: wp.array[wp.vec3],
    grad_R: wp.array[wp.mat33],
    grad_v: wp.array[wp.vec3],
    grad_w: wp.array[wp.vec3],
    grad_q: wp.array2d[float],
    grad_qd: wp.array2d[float],
):
    b = wp.tid()
    for j in range(nq):
        grad_q[b, j] = 0.0
        grad_qd[b, j] = 0.0
    for rev in range(nb):
        i = nb - 1 - rev
        par = parent[i]
        gp_i = gP[b, i]
        gR_i = gR[b, i]
        gv_i = gV[b, i]
        gw_i = gW[b, i]
        if par < 0:
            grad_p[b] = gp_i
            grad_R[b] = gR_i * R_off[0]
            grad_v[b] = gv_i
            grad_w[b] = gw_i
        else:
            Rp = R[b, par]
            wp_v = W[b, par]
            R0 = Rp * off_R[i]
            adr = body_jnt_adr[i]
            num = body_jnt_num[i]
            for rev_k in range(num):
                k = num - 1 - rev_k
                # Recompute state (Rk, wk) entering joint k (num <= 6, pure registers).
                Rk = R0
                wk = wp_v
                for m in range(k):
                    jm = adr + m
                    qm, qdm, _dqm, _ddqm, _sm = _wp_kin_eval_joint(
                        q, qd, b, jm, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                    )
                    if j_slide[jm] == 0:
                        wk = wk + (Rk * j_axis[jm]) * qdm
                        Rk = Rk * _wp_kin_rodrigues(j_axis[jm], qm)
                jt = adr + k
                qj, qdj, dqc, ddqc, src = _wp_kin_eval_joint(
                    q, qd, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                )
                axis_l = j_axis[jt]
                axis_w = Rk * axis_l
                if j_slide[jt] != 0:
                    dp = axis_w * qj
                    g_dp = gp_i + wp.cross(gv_i, wk)
                    gw_i = gw_i + wp.cross(dp, gv_i)
                    g_qj = wp.dot(g_dp, axis_w)
                    g_qdj = wp.dot(gv_i, axis_w)
                    gR_i = gR_i + _wp_kin_outer(g_dp * qj + gv_i * qdj, axis_l)
                elif j_has_pos[jt] == 0:
                    Rh = _wp_kin_rodrigues(axis_l, qj)
                    g_qdj = wp.dot(gw_i, axis_w)
                    g_Rh = wp.transpose(Rk) * gR_i
                    g_qj = wp.ddot(g_Rh, _wp_kin_skew(axis_l) * Rh)
                    gR_i = gR_i * wp.transpose(Rh) + _wp_kin_outer(gw_i * qdj, axis_l)
                else:
                    jp = j_pos[jt]
                    off0 = Rk * jp
                    w1 = wk + axis_w * qdj
                    Rh = _wp_kin_rodrigues(axis_l, qj)
                    R1 = Rk * Rh
                    off1 = R1 * jp
                    g_w1 = gw_i - wp.cross(off1, gv_i)
                    g_off1 = -gp_i + wp.cross(w1, gv_i)
                    gR1 = gR_i + _wp_kin_outer(g_off1, jp)
                    g_Rh = wp.transpose(Rk) * gR1
                    g_qj = wp.ddot(g_Rh, _wp_kin_skew(axis_l) * Rh)
                    g_qdj = wp.dot(g_w1, axis_w)
                    g_off0 = gp_i + wp.cross(gv_i, wk)
                    gw_i = g_w1 + wp.cross(off0, gv_i)
                    gR_i = gR1 * wp.transpose(Rh) + _wp_kin_outer(g_w1 * qdj, axis_l) + _wp_kin_outer(g_off0, jp)
                grad_q[b, src] = grad_q[b, src] + g_qj * dqc + g_qdj * ddqc * qd[b, src]
                grad_qd[b, src] = grad_qd[b, src] + g_qdj * dqc
            off_w = Rp * off_p[i]
            g_off_w = gp_i + wp.cross(gv_i, wp_v)
            gP[b, par] = gP[b, par] + gp_i
            gV[b, par] = gV[b, par] + gv_i
            gW[b, par] = gW[b, par] + gw_i + wp.cross(off_w, gv_i)
            gR[b, par] = gR[b, par] + gR_i * wp.transpose(off_R[i]) + _wp_kin_outer(g_off_w, off_p[i])


@torch.library.custom_op("shoemimic::kin_fk_fwd", mutates_args=())
def _kin_fk_fwd_op(
    p: torch.Tensor, R: torch.Tensor, v: torch.Tensor, w: torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor, R_off_T: torch.Tensor, R_off: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p_c, R_c, v_c, w_c = p.float().contiguous(), R.float().contiguous(), v.float().contiguous(), w.float().contiguous()
    q_c, qd_c = q.float().contiguous(), qd.float().contiguous()
    B, nb = q_c.shape[0], parent.shape[0]
    P = q_c.new_empty((B, nb, 3))
    Rb = q_c.new_empty((B, nb, 3, 3))
    V = q_c.new_empty((B, nb, 3))
    W = q_c.new_empty((B, nb, 3))
    dev = wp.device_from_torch(q_c.device)
    st = _kin_warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _kin_fk_fwd_kernel, dim=B, block_dim=32,
        inputs=[
            wf(p_c, wp.vec3), wf(R_c, wp.mat33), wf(v_c, wp.vec3), wf(w_c, wp.vec3),
            wf(q_c, wp.float32), wf(qd_c, wp.float32), nb,
            wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33), wf(R_off_T, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(P, wp.vec3), wf(Rb, wp.mat33), wf(V, wp.vec3), wf(W, wp.vec3),
        ],
        stream=st, device=dev,
    )
    return P, Rb, V, W


@_kin_fk_fwd_op.register_fake
def _(p, R, v, w, q, qd, parent, off_p, off_R, R_off_T, R_off, body_jnt_adr, body_jnt_num,
      j_slide, j_axis, j_pos, j_has_pos, j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0):
    B, nb = q.shape[0], parent.shape[0]
    return (
        q.new_empty((B, nb, 3), dtype=torch.float32),
        q.new_empty((B, nb, 3, 3), dtype=torch.float32),
        q.new_empty((B, nb, 3), dtype=torch.float32),
        q.new_empty((B, nb, 3), dtype=torch.float32),
    )


@torch.library.custom_op("shoemimic::kin_fk_bwd", mutates_args=())
def _kin_fk_bwd_op(
    q: torch.Tensor, qd: torch.Tensor,
    P: torch.Tensor, Rb: torch.Tensor, V: torch.Tensor, W: torch.Tensor,
    gP: torch.Tensor, gR: torch.Tensor, gV: torch.Tensor, gW: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor, R_off: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c, qd_c = q.float().contiguous(), qd.float().contiguous()
    P_c, R_c, V_c, W_c = P.float().contiguous(), Rb.float().contiguous(), V.float().contiguous(), W.float().contiguous()
    gP_c, gR_c = gP.float().clone().contiguous(), gR.float().clone().contiguous()
    gV_c, gW_c = gV.float().clone().contiguous(), gW.float().clone().contiguous()
    B, nq = q_c.shape
    nb = parent.shape[0]
    grad_p = q_c.new_empty((B, 3))
    grad_R = q_c.new_empty((B, 3, 3))
    grad_v = q_c.new_empty((B, 3))
    grad_w = q_c.new_empty((B, 3))
    grad_q = q_c.new_empty((B, nq))
    grad_qd = q_c.new_empty((B, nq))
    dev = wp.device_from_torch(q_c.device)
    st = _kin_warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _kin_fk_bwd_kernel, dim=B, block_dim=32,
        inputs=[
            wf(q_c, wp.float32), wf(qd_c, wp.float32),
            wf(P_c, wp.vec3), wf(R_c, wp.mat33), wf(V_c, wp.vec3), wf(W_c, wp.vec3),
            wf(gP_c, wp.vec3), wf(gR_c, wp.mat33), wf(gV_c, wp.vec3), wf(gW_c, wp.vec3),
            nb, nq, wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33), wf(R_off, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(grad_p, wp.vec3), wf(grad_R, wp.mat33), wf(grad_v, wp.vec3), wf(grad_w, wp.vec3),
            wf(grad_q, wp.float32), wf(grad_qd, wp.float32),
        ],
        stream=st, device=dev,
    )
    return grad_p, grad_R, grad_v, grad_w, grad_q, grad_qd


@_kin_fk_bwd_op.register_fake
def _(q, qd, P, Rb, V, W, gP, gR, gV, gW, parent, off_p, off_R, R_off, body_jnt_adr, body_jnt_num,
      j_slide, j_axis, j_pos, j_has_pos, j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0):
    B = q.shape[0]
    return (
        q.new_empty((B, 3), dtype=torch.float32),
        q.new_empty((B, 3, 3), dtype=torch.float32),
        q.new_empty((B, 3), dtype=torch.float32),
        q.new_empty((B, 3), dtype=torch.float32),
        q.new_empty(q.shape, dtype=torch.float32),
        q.new_empty(qd.shape, dtype=torch.float32),
    )


def _kin_fk_setup_context(ctx, inputs, output):
    q, qd = inputs[4], inputs[5]
    P, Rb, V, W = output
    # Skip R_off_T (inputs[9]); save R_off (inputs[10]) and remaining static arrays.
    ctx.save_for_backward(q, qd, P, Rb, V, W, inputs[6], inputs[7], inputs[8], *inputs[10:])


def _kin_fk_autograd(ctx, gP, gR, gV, gW):
    s = ctx.saved_tensors
    q, qd, P, Rb, V, W = s[0], s[1], s[2], s[3], s[4], s[5]
    gp = gP if gP is not None else torch.zeros_like(P)
    gr = gR if gR is not None else torch.zeros_like(Rb)
    gv = gV if gV is not None else torch.zeros_like(V)
    gw = gW if gW is not None else torch.zeros_like(W)
    out = _kin_fk_bwd_op(q, qd, P, Rb, V, W, gp, gr, gv, gw, *s[6:])
    return out + (None,) * 18


_kin_fk_fwd_op.register_autograd(_kin_fk_autograd, setup_context=_kin_fk_setup_context)


class SkeletonKinematics:
    def __init__(self, tracked: list[str] | tuple[str, ...], device: str, m: mujoco.MjModel, dtype: torch.dtype = torch.float32):
        info = ModelInfo(m)
        self.info, self.device = info, device
        self.num_q = len(info.indep_ids)
        self.R_off = torch.tensor(root_offset(m), dtype=dtype, device=device)
        root = info.root_id
        tracked_ids = [m.body(n).id for n in tracked]
        # tracked bodies welded to the root (the root body itself, or a body without joints under it)
        self.tracked_on_root = [bool(m.body_weldid[b] == root) for b in tracked_ids]
        needed = set()
        for b in tracked_ids:
            while b != 0:
                needed.add(b)
                b = int(m.body_parentid[b])
        assert root in needed
        keep = {root} | set(tracked_ids) | {b for b in needed if m.body_jntnum[b] > 0}
        indep_col = {j: i for i, j in enumerate(info.indep_ids)}
        coupled_list = sorted(info.coupled)  # joint ids, evaluated once per forward
        coupled_col = {j: i for i, j in enumerate(coupled_list)}

        def body_offset(b):
            p, R = m.body_pos[b].copy(), np.zeros(9)
            mujoco.mju_quat2Mat(R, m.body_quat[b])
            return p, R.reshape(3, 3)

        # nodes in tree order (mujoco orders parents before children)
        self.body_names, self.parent, off_p, off_R, self.joints = [], [], [], [], []
        local = {}
        for b in range(1, m.nbody):
            if b not in keep:
                continue
            local[b] = len(self.body_names)
            self.body_names.append(m.body(b).name)
            if b == root:
                self.parent.append(-1)
                off_p.append(np.zeros(3)), off_R.append(np.eye(3))
                self.joints.append([])
                continue
            # fold the joint-less bodies between b and its nearest kept ancestor into b's offset
            chain, pb = [b], int(m.body_parentid[b])
            while pb not in local:
                assert m.body_jntnum[pb] == 0, f"{m.body(pb).name} has joints but was folded"
                chain.append(pb)
                pb = int(m.body_parentid[pb])
            p, R = np.zeros(3), np.eye(3)
            for c in reversed(chain):
                pc, Rc = body_offset(c)
                p, R = p + R @ pc, R @ Rc
            self.parent.append(local[pb])
            off_p.append(p), off_R.append(R)
            js = []
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                jt = m.jnt_type[j]
                assert jt in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE), (m.joint(j).name, jt)
                src = ("q", indep_col[j]) if j in indep_col else ("c", coupled_col[j])
                jpos = m.jnt_pos[j].copy()
                js.append(
                    dict(
                        slide=jt == mujoco.mjtJoint.mjJNT_SLIDE,
                        axis=torch.tensor(m.jnt_axis[j], dtype=dtype, device=device),
                        pos=None if np.allclose(jpos, 0) else torch.tensor(jpos, dtype=dtype, device=device),
                        src=src,
                        qpos0=float(m.qpos0[m.jnt_qposadr[j]]),
                    )
                )
            self.joints.append(js)
        self.off_p = torch.tensor(np.array(off_p), dtype=dtype, device=device)
        self.off_R = torch.tensor(np.array(off_R), dtype=dtype, device=device)
        self.num_bodies = len(self.body_names)
        self.tracked_idx = [self.body_names.index(n) for n in tracked]
        # coupled joints: q_c = qpos0_c + sum_k c_k (q_i - qpos0_i)^k
        # (a joint held at a constant reads column 0 with zero higher coefficients, so it stays at qpos0 + c_0)
        srcs = [info.coupled[j][0] for j in coupled_list]
        self.c_src = torch.tensor([0 if s is None else indep_col[s] for s in srcs], device=device)
        self.c_coef = torch.tensor(np.array([info.coupled[j][1] for j in coupled_list]), dtype=dtype, device=device)
        self.c_q0 = torch.tensor([m.qpos0[m.jnt_qposadr[j]] for j in coupled_list], dtype=dtype, device=device)
        self.c_src_q0 = torch.tensor([0.0 if s is None else m.qpos0[m.jnt_qposadr[s]] for s in srcs], dtype=dtype, device=device)
        # every non-root joint in model order, as a gather from cat(independent, coupled)
        self.full_index = torch.tensor(
            [indep_col[j] if j in indep_col else self.num_q + coupled_col[j] for j in info.joint_ids], device=device
        )
        self.q_lo = torch.tensor(info.q_lo, dtype=dtype, device=device)
        self.q_hi = torch.tensor(info.q_hi, dtype=dtype, device=device)
        q_eye = torch.eye(self.num_q, dtype=dtype, device=device)
        j_col, j_q0, h_j, h_axis = [], [], [], []
        for js in self.joints:
            for jt in js:
                kind, col = jt["src"]
                jt["j"] = len(j_col)
                j_col.append(col if kind == "q" else self.num_q + col)
                j_q0.append(jt["qpos0"])
                indep = col if kind == "q" else int(self.c_src[col].item())
                jt["coupled"] = None if kind == "q" else col
                jt["unit"] = q_eye[indep].view(self.num_q, 1)
                if not jt["slide"]:
                    jt["h"] = len(h_j)
                    h_j.append(jt["j"])
                    h_axis.append(jt["axis"])
        self.j_col = torch.tensor(j_col, dtype=torch.long, device=device)
        self.j_q0 = torch.tensor(j_q0, dtype=dtype, device=device)
        self.h_j = torch.tensor(h_j, dtype=torch.long, device=device)
        self.h_axis = torch.stack(h_axis) if h_axis else torch.zeros((0, 3), dtype=dtype, device=device)
        self.tracked_idx_t = torch.tensor(self.tracked_idx, dtype=torch.long, device=device)
        # Precompute sparse active-joint columns per body for zero-waste forward_jacobian.
        self._body_cols: list[list[int]] = []
        for i, js in enumerate(self.joints):
            par = self.parent[i]
            cols = [] if par < 0 else list(self._body_cols[par])
            for jt in js:
                kind, col = jt["src"]
                indep = col if kind == "q" else int(self.c_src[col].item())
                if indep not in cols:
                    jt["new_col"] = True
                    jt["local_col"] = len(cols)
                    cols.append(indep)
                else:
                    jt["new_col"] = False
                    jt["local_col"] = cols.index(indep)
                    jt["local_col_t"] = torch.tensor([jt["local_col"]], dtype=torch.long, device=device)
            self._body_cols.append(cols)
        self._jac_flat_tracked = torch.tensor(
            [out_i * self.num_q + c for out_i, b_i in enumerate(self.tracked_idx) for c in self._body_cols[b_i]],
            dtype=torch.long,
            device=device,
        )
        self._jac_flat_all = torch.tensor(
            [b_i * self.num_q + c for b_i in range(self.num_bodies) for c in self._body_cols[b_i]],
            dtype=torch.long,
            device=device,
        )
        self._wp_fk_args = self._build_warp_fk_args(device) if str(device).startswith("cuda") and dtype == torch.float32 else None

    def _build_warp_fk_args(self, device: str) -> tuple:
        i32 = lambda x: torch.tensor(np.asarray(x, dtype=np.int32), dtype=torch.int32, device=device).contiguous()
        f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device).contiguous()
        body_jnt_adr, body_jnt_num = [], []
        j_slide, j_axis, j_pos, j_has_pos, j_q0, j_is_coupled, j_src_col = [], [], [], [], [], [], []
        for js in self.joints:
            body_jnt_adr.append(len(j_slide))
            body_jnt_num.append(len(js))
            for jt in js:
                j_slide.append(1 if jt["slide"] else 0)
                j_axis.append(jt["axis"].detach().cpu().numpy())
                if jt["pos"] is None:
                    j_pos.append(np.zeros(3, dtype=np.float32))
                    j_has_pos.append(0)
                else:
                    j_pos.append(jt["pos"].detach().cpu().numpy())
                    j_has_pos.append(1)
                j_q0.append(float(jt["qpos0"]))
                kind, c_idx = jt["src"]
                j_is_coupled.append(0 if kind == "q" else 1)
                j_src_col.append(int(c_idx))
        if not j_slide:
            j_axis_arr = np.zeros((1, 3), dtype=np.float32)
            j_pos_arr = np.zeros((1, 3), dtype=np.float32)
            j_slide, j_has_pos, j_q0, j_is_coupled, j_src_col = [0], [0], [0.0], [0], [0]
        else:
            j_axis_arr = np.asarray(j_axis, dtype=np.float32)
            j_pos_arr = np.asarray(j_pos, dtype=np.float32)
        if len(self.c_src) == 0:
            c_src = i32([0])
            c_coef = torch.zeros((1, 5), dtype=torch.float32, device=device)
            c_q0 = torch.zeros((1,), dtype=torch.float32, device=device)
            c_src_q0 = torch.zeros((1,), dtype=torch.float32, device=device)
        else:
            c_src = self.c_src.to(torch.int32).contiguous()
            c_coef = f32(self.c_coef)
            c_q0 = f32(self.c_q0)
            c_src_q0 = f32(self.c_src_q0)
        R_off_T = self.R_off.T.contiguous().unsqueeze(0).to(torch.float32)
        R_off = self.R_off.contiguous().unsqueeze(0).to(torch.float32)
        return (
            i32(self.parent), f32(self.off_p), f32(self.off_R), R_off_T, R_off,
            i32(body_jnt_adr), i32(body_jnt_num),
            i32(j_slide), f32(j_axis_arr), f32(j_pos_arr), i32(j_has_pos),
            f32(j_q0), i32(j_is_coupled), i32(j_src_col),
            c_src, c_coef, c_q0, c_src_q0,
        )

    def coupled_deriv(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions of the coupled joints and their partial derivatives w.r.t. each source independent joint."""
        d = q[..., self.c_src] - self.c_src_q0
        c = self.c_coef
        qc = self.c_q0 + c[:, 0] + d * (c[:, 1] + d * (c[:, 2] + d * (c[:, 3] + d * c[:, 4])))
        dqc = c[:, 1] + d * (2 * c[:, 2] + d * (3 * c[:, 3] + d * 4 * c[:, 4]))
        return qc, dqc

    def coupled(self, q: torch.Tensor, qd: torch.Tensor):
        """Positions and velocities of the coupled joints, (..., 42) each."""
        qc, dqc = self.coupled_deriv(q)
        return qc, dqc * qd[..., self.c_src]

    def full_joint_state(self, q: torch.Tensor, qd: torch.Tensor):
        """Independent coordinates (..., 37) -> every non-root joint (..., 79) in model (= entity) order."""
        qc, qdc = self.coupled(q, qd)
        return torch.cat((q, qc), -1)[..., self.full_index], torch.cat((qd, qdc), -1)[..., self.full_index]

    def _forward_torch(self, p, R, v, w, q, qd, all_bodies: bool = False):
        qc, qdc = self.coupled(q, qd)
        if len(self.j_col):
            qj_t = torch.cat((q, qc), -1)[..., self.j_col] - self.j_q0
            qj_all = qj_t.unbind(-1)
            qdj_all = torch.cat((qd, qdc), -1)[..., self.j_col].unbind(-1)
            R_hinges = axis_angle_to_mat(self.h_axis, qj_t[..., self.h_j]).unbind(-3) if len(self.h_j) else ()
        else:
            qj_all = qdj_all = R_hinges = ()
        n = self.num_bodies
        P, Rs, V, W = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, mm3(R, self.R_off.T), v, w
                continue
            Rp, pp = Rs[par], P[par]
            pi = pp + mv3(Rp, self.off_p[i])
            Ri = mm3(Rp, self.off_R[i])
            vi = V[par] + torch.cross(W[par], pi - pp, dim=-1)
            wi = W[par]
            for jt in self.joints[i]:
                qj, qdj = qj_all[jt["j"]], qdj_all[jt["j"]].unsqueeze(-1)
                axis_w = mv3(Ri, jt["axis"])
                if jt["slide"]:
                    dp = axis_w * qj.unsqueeze(-1)
                    pi = pi + dp
                    vi = vi + torch.cross(wi, dp, dim=-1) + axis_w * qdj
                    continue
                if jt["pos"] is None:
                    wi = wi + axis_w * qdj
                    Ri = mm3(Ri, R_hinges[jt["h"]])
                    continue
                anchor = pi + mv3(Ri, jt["pos"])
                va = vi + torch.cross(wi, anchor - pi, dim=-1)
                wi = wi + axis_w * qdj
                Ri = mm3(Ri, R_hinges[jt["h"]])
                pi = anchor - mv3(Ri, jt["pos"])
                vi = va + torch.cross(wi, pi - anchor, dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(n) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), canonical root rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: independent joint positions/velocities (B,37) in ``ModelInfo.indep_names`` order.
        """
        if self._wp_fk_args is not None and q.is_cuda and q.dtype == torch.float32:
            global _WP_KIN_READY
            if not _WP_KIN_READY:
                wp.init()
                _WP_KIN_READY = True
            lead = q.shape[:-1]
            P, Rb, V, W = _kin_fk_fwd_op(
                p.reshape(-1, 3), R.reshape(-1, 3, 3), v.reshape(-1, 3), w.reshape(-1, 3),
                q.reshape(-1, self.num_q), qd.reshape(-1, self.num_q),
                *self._wp_fk_args,
            )
            if not all_bodies:
                idx = self.tracked_idx_t
                P, Rb, V, W = P[:, idx], Rb[:, idx], V[:, idx], W[:, idx]
            nb_out = self.num_bodies if all_bodies else len(self.tracked_idx)
            return P.reshape(*lead, nb_out, 3), Rb.reshape(*lead, nb_out, 3, 3), V.reshape(*lead, nb_out, 3), W.reshape(*lead, nb_out, 3)
        return self._forward_torch(p, R, v, w, q, qd, all_bodies=all_bodies)

    def forward_jacobian(self, q: torch.Tensor, all_bodies: bool = False):
        """Tracked-body positions, rotations, and link-origin linear/angular Jacobians ``(..., nq, 3)`` w.r.t. ``q``."""
        qc, dqc = self.coupled_deriv(q)
        if len(self.j_col):
            qj_t = torch.cat((q, qc), -1)[..., self.j_col] - self.j_q0
            qj_all = qj_t.unbind(-1)
            R_hinges = axis_angle_to_mat(self.h_axis, qj_t[..., self.h_j]).unbind(-3) if len(self.h_j) else ()
        else:
            qj_all = R_hinges = ()
        lead = q.shape[:-1]
        z_p = q.new_zeros(lead + (3,))
        z_col = z_p.unsqueeze(-2)
        R_root = self.R_off.T.expand(lead + (3, 3))
        n = self.num_bodies
        P, Rs, Jv, Jw = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], Jv[i], Jw[i] = z_p, R_root, None, None
                continue
            Rp, pp = Rs[par], P[par]
            pi = pp + mv3(Rp, self.off_p[i])
            Ri = mm3(Rp, self.off_R[i])
            Jv_i = Jv[par] + torch.cross(Jw[par], (pi - pp).unsqueeze(-2), dim=-1) if Jv[par] is not None else None
            Jw_i = Jw[par]
            for jt in self.joints[i]:
                qj = qj_all[jt["j"]]
                axis_w = mv3(Ri, jt["axis"])
                delta = (axis_w if jt["coupled"] is None else axis_w * dqc[..., jt["coupled"]].unsqueeze(-1)).unsqueeze(-2)
                if jt["slide"]:
                    dp = axis_w * qj.unsqueeze(-1)
                    pi = pi + dp
                    if Jv_i is not None:
                        Jv_i = Jv_i + torch.cross(Jw_i, dp.unsqueeze(-2), dim=-1)
                    if jt["new_col"]:
                        Jv_i = delta if Jv_i is None else torch.cat((Jv_i, delta), dim=-2)
                        Jw_i = z_col if Jw_i is None else torch.cat((Jw_i, z_col), dim=-2)
                    else:
                        Jv_i = Jv_i.index_add(-2, jt["local_col_t"], delta)
                    continue
                if jt["pos"] is None:
                    if jt["new_col"]:
                        Jw_i = delta if Jw_i is None else torch.cat((Jw_i, delta), dim=-2)
                        Jv_i = z_col if Jv_i is None else torch.cat((Jv_i, z_col), dim=-2)
                    else:
                        Jw_i = Jw_i.index_add(-2, jt["local_col_t"], delta)
                    Ri = mm3(Ri, R_hinges[jt["h"]])
                    continue
                anchor = pi + mv3(Ri, jt["pos"])
                Jva = Jv_i + torch.cross(Jw_i, (anchor - pi).unsqueeze(-2), dim=-1) if Jv_i is not None else None
                if jt["new_col"]:
                    Jw_i = delta if Jw_i is None else torch.cat((Jw_i, delta), dim=-2)
                    Jva = z_col if Jva is None else torch.cat((Jva, z_col), dim=-2)
                else:
                    Jw_i = Jw_i.index_add(-2, jt["local_col_t"], delta)
                Ri = mm3(Ri, R_hinges[jt["h"]])
                pi = anchor - mv3(Ri, jt["pos"])
                Jv_i = Jva + torch.cross(Jw_i, (pi - anchor).unsqueeze(-2), dim=-1)
            P[i], Rs[i], Jv[i], Jw[i] = pi, Ri, Jv_i, Jw_i
        idx = range(n) if all_bodies else self.tracked_idx
        flat_idx = self._jac_flat_all if all_bodies else self._jac_flat_tracked
        nb_out = n if all_bodies else len(self.tracked_idx)
        jv_parts = [Jv[i] for i in idx if Jv[i] is not None]
        jw_parts = [Jw[i] for i in idx if Jw[i] is not None]
        Jv_out = q.new_zeros(lead + (nb_out * self.num_q, 3))
        Jw_out = q.new_zeros(lead + (nb_out * self.num_q, 3))
        if jv_parts:
            Jv_out = Jv_out.index_copy(-2, flat_idx, torch.cat(jv_parts, dim=-2))
            Jw_out = Jw_out.index_copy(-2, flat_idx, torch.cat(jw_parts, dim=-2))
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            Jv_out.view(*lead, nb_out, self.num_q, 3),
            Jw_out.view(*lead, nb_out, self.num_q, 3),
        )

    def root_body_quat(self, R: torch.Tensor) -> torch.Tensor:
        """Canonical root rotation -> root body rotation (the free joint's qpos quaternion is its wxyz)."""
        return R @ self.R_off.T

    def canonical_root(self, quat_body: torch.Tensor) -> torch.Tensor:
        """Free-joint quaternion (wxyz) of the root body -> canonical root rotation matrix."""
        return quat_to_mat(quat_body) @ self.R_off


class ShoeImpulseDynamics:
    """Map world-frame or root-frame calcaneus impulses to root and independent joint velocities."""

    def __init__(
        self,
        model: mujoco.MjModel,
        device: str,
        dtype: torch.dtype = torch.float32,
        body_inertia_updates: Sequence[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]] = (),
    ):
        body_mass = model.body_mass.copy()
        body_ipos = model.body_ipos.copy()
        body_inertia = model.body_inertia.copy()
        body_iquat = model.body_iquat.copy()
        for body_id, m_tot, c_tot, i_tot, q_tot in body_inertia_updates:
            body_mass[body_id] = float(m_tot)
            body_ipos[body_id] = np.asarray(c_tot, dtype=np.float64)
            body_inertia[body_id] = np.asarray(i_tot, dtype=np.float64)
            body_iquat[body_id] = np.asarray(q_tot, dtype=np.float64)

        feet = (model.body("calcn_r").id, model.body("calcn_l").id)
        root_id = ModelInfo(model).root_id
        moving = [i for i in range(1, model.nbody) if (body_mass[i] > 0 or i in feet) and model.body_weldid[i] != root_id]
        welded = [i for i in range(1, model.nbody) if body_mass[i] > 0 and model.body_weldid[i] == root_id]
        self.kin = SkeletonKinematics([model.body(i).name for i in moving], device, model, dtype)
        self.feet = [self.kin.body_names.index(model.body(foot).name) - 1 for foot in feet]
        mov_ids = [model.body(n).id for n in self.kin.body_names[1:]]
        nq = self.kin.num_q

        def tensor(values):
            return torch.as_tensor(values, device=device, dtype=dtype)

        self.com = tensor(body_ipos[mov_ids])
        self.inertia_rot = quat_to_mat(tensor(body_iquat[mov_ids]))
        self.mass = tensor(body_mass[mov_ids]).sqrt()[:, None]
        self.inertia = tensor(body_inertia[mov_ids]).sqrt()
        root_adr = model.jnt_dofadr[model.body_jntadr[root_id]]
        dofs = [*range(root_adr, root_adr + 6), *model.jnt_dofadr[self.kin.info.joint_ids]]
        armature = tensor(model.dof_armature[dofs]).sqrt()
        self.armature_j = armature[6:]

        root_arm = torch.eye(6, device=device, dtype=dtype)
        root_arm[3:, 3:] = self.kin.R_off.T
        M_root = (root_arm * armature[:6]) @ (root_arm * armature[:6]).transpose(-1, -2)
        if welded:
            kin_w = SkeletonKinematics([model.body(i).name for i in welded], device, model, dtype)
            idx_w = [kin_w.body_names.index(model.body(i).name) for i in welded]
            P0, R0, _, _ = kin_w.forward(
                torch.zeros((1, 3), device=device, dtype=dtype),
                torch.eye(3, device=device, dtype=dtype).unsqueeze(0),
                torch.zeros((1, 3), device=device, dtype=dtype),
                torch.zeros((1, 3), device=device, dtype=dtype),
                torch.zeros((1, nq), device=device, dtype=dtype),
                torch.zeros((1, nq), device=device, dtype=dtype),
                all_bodies=True,
            )
            com_w = P0[0, idx_w] + mv3(R0[0, idx_w], tensor(body_ipos[welded]))
            eye3 = torch.eye(3, device=device, dtype=dtype)[None].expand(len(welded), 3, 3)
            Jv_w = torch.cat((eye3, skew(com_w)), dim=-2)
            Jw_w = torch.cat((torch.zeros_like(eye3), eye3), dim=-2)
            irot_w = quat_to_mat(tensor(body_iquat[welded]))
            spin_w = mv3(mm3(R0[0, idx_w], irot_w).transpose(-1, -2).unsqueeze(-3), Jw_w)
            lw = (Jv_w * tensor(body_mass[welded]).sqrt()[:, None, None]).permute(1, 0, 2).reshape(6, -1)
            sw = (spin_w * tensor(body_inertia[welded]).sqrt().unsqueeze(-2)).permute(1, 0, 2).reshape(6, -1)
            M_root = M_root + lw @ lw.T + sw @ sw.T
        self.M_root_const = M_root

        self.eye_q = torch.eye(nq, device=device, dtype=dtype)
        nc = len(self.kin.c_src)
        self.c_mask = torch.zeros((nq, nc), device=device, dtype=dtype)
        if nc:
            self.c_mask[self.kin.c_src, torch.arange(nc, device=device)] = 1.0

    def matrices_root(self, q: torch.Tensor):
        """Root-frame reduced inertia ``M(q)`` and foot COM Jacobians ``J(q)^T`` (without root rotation ``R``)."""
        B, nq = q.shape[0], self.kin.num_q
        P_b, R_b, Jv_q, Jw_q = self.kin.forward_jacobian(q, all_bodies=True)
        P_m, R_m, Jv_m, Jw_m = P_b[:, 1:], R_b[:, 1:], Jv_q[:, 1:], Jw_q[:, 1:]
        com_off = mv3(R_m, self.com)
        com_b = P_m + com_off
        nb = P_m.shape[1]
        eye3 = torch.eye(3, device=q.device, dtype=q.dtype)[None, None].expand(B, nb, 3, 3)
        zero3 = torch.zeros_like(eye3)
        Jv_com = Jv_m + torch.cross(Jw_m, com_off.unsqueeze(-2), dim=-1)
        Jv_all = torch.cat((eye3, skew(com_b), Jv_com), dim=-2)
        Jw_all = torch.cat((zero3, eye3, Jw_m), dim=-2)
        spin = mv3(mm3(R_m, self.inertia_rot).transpose(-1, -2).unsqueeze(-3), Jw_all)
        lin_w = (Jv_all * self.mass.unsqueeze(-2)).permute(0, 2, 1, 3).reshape(B, 6 + nq, -1)
        spin_w = (spin * self.inertia.unsqueeze(-2)).permute(0, 2, 1, 3).reshape(B, 6 + nq, -1)
        M = lin_w @ lin_w.transpose(-1, -2) + spin_w @ spin_w.transpose(-1, -2)
        M[:, :6, :6] += self.M_root_const
        if len(self.kin.c_src):
            _, dqc = self.kin.coupled_deriv(q)
            full_c = torch.cat((self.eye_q.expand(B, -1, -1), self.c_mask.unsqueeze(0) * dqc.unsqueeze(1)), dim=-1)
        else:
            full_c = self.eye_q.expand(B, -1, -1)
        vel_j = full_c[:, :, self.kin.full_index] * self.armature_j
        M[:, 6:, 6:] += vel_j @ vel_j.transpose(-1, -2)
        rf, lf = self.feet
        Jf = torch.cat((torch.stack((Jv_all[:, rf], Jv_all[:, lf]), 1), torch.stack((Jw_all[:, rf], Jw_all[:, lf]), 1)), dim=-1)
        J_T = Jf.permute(0, 2, 1, 3).reshape(B, 6 + nq, 12)
        return M, J_T

    @staticmethod
    def _solve_spd(M: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        L, info = torch.linalg.cholesky_ex(M, check_errors=False)
        sol = torch.cholesky_solve(rhs, L)
        return torch.where((info == 0)[:, None, None], torch.nan_to_num(sol, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    def mobility_root(self, q: torch.Tensor) -> torch.Tensor:
        """Root-frame mobility ``M(q)^{-1} J_foot(q)^T`` mapping root-frame foot impulses to ``(dv_root, dw_root, dqd)``."""
        M, J_T = self.matrices_root(q)
        return self._solve_spd(M, J_T)

    def matrices(self, R: torch.Tensor, q: torch.Tensor):
        """Reduced inertia and foot Jacobians in coordinates (world root linear/angular, independent joints)."""
        M_r, JT_r = self.matrices_root(q)
        nq = self.kin.num_q
        B = q.shape[0]
        T = torch.zeros((B, 6 + nq, 6 + nq), device=q.device, dtype=q.dtype)
        T[:, :3, :3] = R
        T[:, 3:6, 3:6] = R
        T[:, 6:, 6:] = self.eye_q
        M = T @ M_r @ T.transpose(-1, -2)
        Rt = R.transpose(-1, -2)
        JT = ((T @ JT_r).unflatten(-1, (4, 3)) @ Rt[:, None]).flatten(-2)
        return M, JT

    def mobility(self, R: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        M, JT = self.matrices(R, q)
        return self._solve_spd(M, JT)

"""Muscle-tendon lengths, velocities and forces of a musculoskeletal model in torch, from the independent joint coordinates.

Replicates MuJoCo's spatial tendons (``mj_tendon``: straight site-site segments and site-geom-site wraps
around spheres and cylinders, with side sites and inside wraps, as in MuJoCo-Warp's ``util_misc.wrap``)
and its Hill-type muscle curves (``muscle_gain`` / ``muscle_bias``), so the muscle length, velocity and
force observations of MuscleMimic can be evaluated on imagined states.

Lengths are differentiable: straight segments and outside wraps through their closed forms; inside wraps
(side site within the wrap geom, solved by Newton's method) hold the solved tangent point fixed in the geom
frame, which is exact to first order because the path length is stationary in it. Velocities follow
MuJoCo's ``ten_velocity = ten_J qvel``: every straight piece contributes the rate of change of its length
with its end points moving with their bodies (wrap tangent points move with the wrap geom), the arc on the
geom none. Tendon length does not depend on the root, so the root is held fixed at the origin.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp

wp.set_module_options({"fast_math": True})

from muscle_supermimic.utils.rotations import mm3, mv3

from .kinematics import SkeletonKinematics

MINVAL = 1e-15  # mjMINVAL
_WP_MINVAL = wp.constant(1.0e-15)
_WP_EPS30 = wp.constant(1.0e-30)
_WP_TWO_PI = wp.constant(2.0 * math.pi)
_WP_BWD_BLOCK = wp.constant(128)
_WP_MAX_SMEM_BODIES = 64
_WP_READY = False


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def _wp_syncthreads(): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ float mg_wf[192];
int base = idx * 3;
if (mode == 1) {
    mg_wf[base] = v[0]; mg_wf[base + 1] = v[1]; mg_wf[base + 2] = v[2];
} else if (mode == 2) {
    atomicAdd(&mg_wf[base], v[0]); atomicAdd(&mg_wf[base + 1], v[1]); atomicAdd(&mg_wf[base + 2], v[2]);
} else if (mode == 3) {
    mg_wf[base] += v[0]; mg_wf[base + 1] += v[1]; mg_wf[base + 2] += v[2];
}
return wp::vec3(mg_wf[base], mg_wf[base + 1], mg_wf[base + 2]);
#else
return v;
#endif
""")
def _smem_wf(idx: int, v: wp.vec3, mode: int) -> wp.vec3: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ float mg_wt[192];
int base = idx * 3;
if (mode == 1) {
    mg_wt[base] = v[0]; mg_wt[base + 1] = v[1]; mg_wt[base + 2] = v[2];
} else if (mode == 2) {
    atomicAdd(&mg_wt[base], v[0]); atomicAdd(&mg_wt[base + 1], v[1]); atomicAdd(&mg_wt[base + 2], v[2]);
} else if (mode == 3) {
    mg_wt[base] += v[0]; mg_wt[base + 1] += v[1]; mg_wt[base + 2] += v[2];
}
return wp::vec3(mg_wt[base], mg_wt[base + 1], mg_wt[base + 2]);
#else
return v;
#endif
""")
def _smem_wt(idx: int, v: wp.vec3, mode: int) -> wp.vec3: ...


def _warp_stream(dev, torch_dev):
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@wp.func
def _wp_rodrigues(axis: wp.vec3, angle: float) -> wp.mat33:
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
def _wp_norm3(v: wp.vec3) -> float:
    return wp.sqrt(wp.max(wp.dot(v, v), _WP_EPS30))


@wp.func
def _wp_norm2(x: float, y: float) -> float:
    return wp.sqrt(wp.max(x * x + y * y, _WP_EPS30))


@wp.func
def _wp_is_intersect2(p1x: float, p1y: float, p2x: float, p2y: float, p3x: float, p3y: float, p4x: float, p4y: float) -> int:
    det = (p4y - p3y) * (p2x - p1x) - (p4x - p3x) * (p2y - p1y)
    if wp.abs(det) < _WP_MINVAL:
        return 0
    a = ((p4x - p3x) * (p1y - p3y) - (p4y - p3y) * (p1x - p3x)) / det
    b = ((p2x - p1x) * (p1y - p3y) - (p2y - p1y) * (p1x - p3x)) / det
    if a >= 0.0 and a <= 1.0 and b >= 0.0 and b <= 1.0:
        return 1
    return 0


@wp.func
def _wp_wrap_circle(
    e0x: float, e0y: float, e1x: float, e1y: float, sx: float, sy: float, has_side: int, r: float
) -> tuple[float, float, float, float, float]:
    sq0 = e0x * e0x + e0y * e0y
    sq1 = e1x * e1x + e1y * e1y
    sqr = r * r
    dx = e1x - e0x
    dy = e1y - e0y
    dd = dx * dx + dy * dy
    if sq0 < sqr or sq1 < sqr or r < _WP_MINVAL or dd < _WP_MINVAL:
        return -1.0, 0.0, 0.0, 0.0, 0.0
    a = wp.clamp(-(dx * e0x + dy * e0y) / wp.max(dd, _WP_MINVAL), 0.0, 1.0)
    nx = a * dx + e0x
    ny = a * dy + e0y
    if nx * nx + ny * ny > sqr and (has_side == 0 or (sx * nx + sy * ny) >= 0.0):
        return -1.0, 0.0, 0.0, 0.0, 0.0
    s0 = wp.sqrt(wp.max(sq0 - sqr, _WP_EPS30))
    s1 = wp.sqrt(wp.max(sq1 - sqr, _WP_EPS30))
    q0 = wp.max(sq0, _WP_MINVAL)
    q1 = wp.max(sq1, _WP_MINVAL)
    # sg = +1
    t00x = (e0x * sqr + r * e0y * s0) / q0
    t00y = (e0y * sqr - r * e0x * s0) / q0
    t01x = (e1x * sqr - r * e1y * s1) / q1
    t01y = (e1y * sqr + r * e1x * s1) / q1
    # sg = -1
    t10x = (e0x * sqr - r * e0y * s0) / q0
    t10y = (e0y * sqr + r * e0x * s0) / q0
    t11x = (e1x * sqr + r * e1y * s1) / q1
    t11y = (e1y * sqr - r * e1x * s1) / q1

    if has_side != 0:
        m0x = t00x + t01x
        m0y = t00y + t01y
        n0 = _wp_norm2(m0x, m0y)
        good0 = (m0x * sx + m0y * sy) / n0
        m1x = t10x + t11x
        m1y = t10y + t11y
        n1 = _wp_norm2(m1x, m1y)
        good1 = (m1x * sx + m1y * sy) / n1
    else:
        d0x = t00x - t01x
        d0y = t00y - t01y
        good0 = -(d0x * d0x + d0y * d0y)
        d1x = t10x - t11x
        d1y = t10y - t11y
        good1 = -(d1x * d1x + d1y * d1y)
    if _wp_is_intersect2(e0x, e0y, t00x, t00y, e1x, e1y, t01x, t01y) != 0:
        good0 = -10000.0
    if _wp_is_intersect2(e0x, e0y, t10x, t10y, e1x, e1y, t11x, t11y) != 0:
        good1 = -10000.0
    first = good0 > good1
    if first:
        p0x, p0y, p1x, p1y = t00x, t00y, t01x, t01y
    else:
        p0x, p0y, p1x, p1y = t10x, t10y, t11x, t11y
    if _wp_is_intersect2(e0x, e0y, p0x, p0y, e1x, e1y, p1x, p1y) != 0:
        return -1.0, p0x, p0y, p1x, p1y
    np0 = _wp_norm2(p0x, p0y)
    np1 = _wp_norm2(p1x, p1y)
    cos_a = wp.clamp((p0x * p1x + p0y * p1y) / (np0 * np1), -1.0 + 1.0e-7, 1.0 - 1.0e-7)
    ang = wp.acos(cos_a)
    cross = p0y * p1x - p0x * p1y
    if (cross > 0.0 and not first) or (cross < 0.0 and first):
        ang = _WP_TWO_PI - ang
    return r * ang, p0x, p0y, p1x, p1y


@wp.func
def _wp_wrap_inside(e0x: float, e0y: float, e1x: float, e1y: float, r: float) -> tuple[float, float, float]:
    len0 = _wp_norm2(e0x, e0y)
    len1 = _wp_norm2(e1x, e1y)
    dx = e1x - e0x
    dy = e1y - e0y
    dd = dx * dx + dy * dy
    if len0 <= r or len1 <= r or r < _WP_MINVAL or len0 < _WP_MINVAL or len1 < _WP_MINVAL:
        return -1.0, 0.0, 0.0
    a = -(dx * e0x + dy * e0y) / wp.max(dd, _WP_MINVAL)
    if dd > _WP_MINVAL and a > 0.0 and a < 1.0:
        if _wp_norm2(e0x + a * dx, e0y + a * dy) <= r:
            return -1.0, 0.0, 0.0
    mx = 0.5 * (e0x + e1x)
    my = 0.5 * (e0y + e1y)
    mn = _wp_norm2(mx, my)
    pntx = (mx / mn) * r
    pnty = (my / mn) * r
    A = r / wp.max(len0, _WP_MINVAL)
    B = r / wp.max(len1, _WP_MINVAL)
    cosG = (len0 * len0 + len1 * len1 - dd) / wp.max(2.0 * len0 * len1, _WP_MINVAL)
    if cosG < -1.0 + _WP_MINVAL:
        return -1.0, pntx, pnty
    if cosG > 1.0 - _WP_MINVAL:
        return 0.0, pntx, pnty
    G = wp.acos(wp.clamp(cosG, -1.0, 1.0))
    z = 1.0 - 1.0e-7
    f = wp.asin(wp.clamp(A * z, -1.0, 1.0)) + wp.asin(wp.clamp(B * z, -1.0, 1.0)) - 2.0 * wp.asin(wp.clamp(z, -1.0, 1.0)) + G
    if f > 0.0:
        return 0.0, pntx, pnty
    tol = 1.0e-6
    done = int(0)
    for _ in range(20):
        if done == 0 and wp.abs(f) > tol:
            sz = z * z
            df = (
                A / wp.max(wp.sqrt(wp.max(1.0 - sz * A * A, 0.0)), _WP_MINVAL)
                + B / wp.max(wp.sqrt(wp.max(1.0 - sz * B * B, 0.0)), _WP_MINVAL)
                - 2.0 / wp.max(wp.sqrt(wp.max(1.0 - sz, 0.0)), _WP_MINVAL)
            )
            if df > -_WP_MINVAL:
                done = 1
            else:
                z1 = z - f / df
                if z1 > z:
                    done = 1
                else:
                    f1 = (
                        wp.asin(wp.clamp(A * z1, -1.0, 1.0))
                        + wp.asin(wp.clamp(B * z1, -1.0, 1.0))
                        - 2.0 * wp.asin(wp.clamp(z1, -1.0, 1.0))
                        + G
                    )
                    if f1 > tol:
                        done = 1
                    else:
                        z = z1
                        f = f1
    if done != 0 or wp.abs(f) > tol:
        return 0.0, pntx, pnty
    pos = (e0x * e1y - e0y * e1x) > 0.0
    if pos:
        vx, vy, ab = e0x, e0y, A
    else:
        vx, vy, ab = e1x, e1y, B
    vn = _wp_norm2(vx, vy)
    vx = vx / vn
    vy = vy / vn
    ang = wp.asin(wp.clamp(z, -1.0, 1.0)) - wp.asin(wp.clamp(ab * z, -1.0, 1.0))
    cs = wp.cos(ang)
    sn = wp.sin(ang)
    return 0.0, r * (cs * vx - sn * vy), r * (sn * vx + cs * vy)


@wp.func
def _wp_wrap_cyl_outside(
    x0: wp.vec3, x1: wp.vec3, gpos: wp.vec3, gR: wp.mat33, sd: wp.vec3, has_side: int, r: float
) -> tuple[float, wp.vec3, wp.vec3]:
    gRt = wp.transpose(gR)
    p0 = gRt * (x0 - gpos)
    p1 = gRt * (x1 - gpos)
    if _wp_norm3(p0) < _WP_MINVAL or _wp_norm3(p1) < _WP_MINVAL:
        return -1.0, gpos, gpos
    sp = gRt * (sd - gpos)
    e0x, e0y = p0[0], p0[1]
    e1x, e1y = p1[0], p1[1]
    sn = _wp_norm2(sp[0], sp[1])
    s2x = (sp[0] / sn) * r
    s2y = (sp[1] / sn) * r
    wl, q0x, q0y, q1x, q1y = _wp_wrap_circle(e0x, e0y, e1x, e1y, s2x, s2y, has_side, r)
    if wl < 0.0:
        return -1.0, gpos, gpos
    L0 = _wp_norm2(p0[0] - q0x, p0[1] - q0y)
    L1 = _wp_norm2(p1[0] - q1x, p1[1] - q1y)
    tot = wp.max(L0 + wl + L1, _WP_MINVAL)
    z0 = p0[2] + (p1[2] - p0[2]) * (L0 / tot)
    z1 = p0[2] + (p1[2] - p0[2]) * ((L0 + wl) / tot)
    wl_h = wp.sqrt(wp.max(wl * wl + (z1 - z0) * (z1 - z0), _WP_EPS30))
    return wl_h, gR * wp.vec3(q0x, q0y, z0) + gpos, gR * wp.vec3(q1x, q1y, z1) + gpos


@wp.func
def _wp_wrap_triple(
    x0: wp.vec3, x1: wp.vec3, gpos: wp.vec3, gR: wp.mat33, sd: wp.vec3, has_side: int, is_cyl: int, r: float
) -> tuple[float, wp.vec3, wp.vec3]:
    gRt = wp.transpose(gR)
    p0 = gRt * (x0 - gpos)
    p1 = gRt * (x1 - gpos)
    if _wp_norm3(p0) < _WP_MINVAL or _wp_norm3(p1) < _WP_MINVAL:
        return -1.0, gpos, gpos
    sp = gRt * (sd - gpos)
    if is_cyl != 0:
        e0x, e0y = p0[0], p0[1]
        e1x, e1y = p1[0], p1[1]
        sn = _wp_norm2(sp[0], sp[1])
        s2x = (sp[0] / sn) * r
        s2y = (sp[1] / sn) * r
        inside = has_side != 0 and _wp_norm3(sp) < r
        if inside:
            wl, q0x, q0y = _wp_wrap_inside(e0x, e0y, e1x, e1y, r)
            q1x, q1y = q0x, q0y
        else:
            wl, q0x, q0y, q1x, q1y = _wp_wrap_circle(e0x, e0y, e1x, e1y, s2x, s2y, has_side, r)
        if wl < 0.0:
            return -1.0, gpos, gpos
        L0 = _wp_norm2(p0[0] - q0x, p0[1] - q0y)
        L1 = _wp_norm2(p1[0] - q1x, p1[1] - q1y)
        tot = wp.max(L0 + wl + L1, _WP_MINVAL)
        z0 = p0[2] + (p1[2] - p0[2]) * (L0 / tot)
        z1 = p0[2] + (p1[2] - p0[2]) * ((L0 + wl) / tot)
        wl_h = wp.sqrt(wp.max(wl * wl + (z1 - z0) * (z1 - z0), _WP_EPS30))
        res0 = wp.vec3(q0x, q0y, z0)
        res1 = wp.vec3(q1x, q1y, z1)
        return wl_h, gR * res0 + gpos, gR * res1 + gpos

    ax0 = p0 / _wp_norm3(p0)
    normal = wp.cross(p0, p1)
    if _wp_norm3(normal) < _WP_MINVAL:
        ax = wp.abs(ax0[0])
        ay = wp.abs(ax0[1])
        az = wp.abs(ax0[2])
        if ax >= ay and ax >= az:
            alt = wp.vec3(0.0, 1.0, 1.0)
        elif ay >= az:
            alt = wp.vec3(1.0, 0.0, 1.0)
        else:
            alt = wp.vec3(1.0, 1.0, 0.0)
        normal = wp.cross(ax0, alt)
    normal = normal / _wp_norm3(normal)
    ax1 = wp.cross(normal, ax0)
    ax1 = ax1 / _wp_norm3(ax1)
    e0x, e0y = wp.dot(p0, ax0), wp.dot(p0, ax1)
    e1x, e1y = wp.dot(p1, ax0), wp.dot(p1, ax1)
    spx, spy = wp.dot(sp, ax0), wp.dot(sp, ax1)
    sn = _wp_norm2(spx, spy)
    s2x = (spx / sn) * r
    s2y = (spy / sn) * r
    inside = has_side != 0 and _wp_norm3(sp) < r
    if inside:
        wl, q0x, q0y = _wp_wrap_inside(e0x, e0y, e1x, e1y, r)
        q1x, q1y = q0x, q0y
    else:
        wl, q0x, q0y, q1x, q1y = _wp_wrap_circle(e0x, e0y, e1x, e1y, s2x, s2y, has_side, r)
    if wl < 0.0:
        return -1.0, gpos, gpos
    res0 = ax0 * q0x + ax1 * q0y
    res1 = ax0 * q1x + ax1 * q1y
    return wl, gR * res0 + gpos, gR * res1 + gpos


@wp.func
def _wp_eval_joint(
    q: wp.array2d[float],
    b: int,
    jt: int,
    j_is_coupled: wp.array[int],
    j_src_col: wp.array[int],
    j_q0: wp.array[float],
    c_src: wp.array[int],
    c_coef: wp.array2d[float],
    c_q0: wp.array[float],
    c_src_q0: wp.array[float],
) -> tuple[float, float, int]:
    col = j_src_col[jt]
    if j_is_coupled[jt] == 0:
        return q[b, col] - j_q0[jt], 1.0, col
    src = c_src[col]
    d = q[b, src] - c_src_q0[col]
    c0 = c_coef[col, 0]
    c1 = c_coef[col, 1]
    c2 = c_coef[col, 2]
    c3 = c_coef[col, 3]
    c4 = c_coef[col, 4]
    qc = c_q0[col] + c0 + d * (c1 + d * (c2 + d * (c3 + d * c4)))
    dqc = c1 + d * (2.0 * c2 + d * (3.0 * c3 + d * 4.0 * c4))
    return qc - j_q0[jt], dqc, src


@wp.kernel
def _fk_bodies_kernel(
    q: wp.array2d[float],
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
):
    b = wp.tid()
    eye = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    for i in range(nb):
        par = parent[i]
        if par < 0:
            P_out[b, i] = wp.vec3(0.0, 0.0, 0.0)
            R_out[b, i] = eye
        else:
            pp = P_out[b, par]
            Rp = R_out[b, par]
            pi = pp + Rp * off_p[i]
            Ri = Rp * off_R[i]
            adr = body_jnt_adr[i]
            num = body_jnt_num[i]
            for k in range(num):
                jt = adr + k
                qj, _dqc, _src = _wp_eval_joint(q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0)
                if j_slide[jt] != 0:
                    pi = pi + (Ri * j_axis[jt]) * qj
                elif j_has_pos[jt] == 0:
                    Ri = Ri * _wp_rodrigues(j_axis[jt], qj)
                else:
                    jp = j_pos[jt]
                    anchor = pi + Ri * jp
                    Ri = Ri * _wp_rodrigues(j_axis[jt], qj)
                    pi = anchor - Ri * jp
            P_out[b, i] = pi
            R_out[b, i] = Ri


@wp.kernel
def _muscle_lengths_fwd_cyl_kernel(
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    M: int,
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    m_pair_adr: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    m_tri_adr: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    L_out: wp.array2d[float],
):
    tid = wp.tid()
    b = tid // M
    m = tid - b * M
    total = float(0.0)
    p0_i = m_pair_adr[m]
    p1_i = m_pair_adr[m + 1]
    for k in range(p0_i, p1_i):
        s0 = pair_s0[k]
        s1 = pair_s1[k]
        b0 = site_body[s0]
        b1 = site_body[s1]
        x0 = P[b, b0] + R[b, b0] * site_pos[s0]
        x1 = P[b, b1] + R[b, b1] * site_pos[s1]
        total = total + _wp_norm3(x1 - x0)
    t0_i = m_tri_adr[m]
    t1_i = m_tri_adr[m + 1]
    for k in range(t0_i, t1_i):
        s0 = tri_s0[k]
        g = tri_g[k]
        s1 = tri_s1[k]
        ss = tri_side[k]
        b0 = site_body[s0]
        bg = geom_body[g]
        b1 = site_body[s1]
        bs = site_body[ss]
        x0 = P[b, b0] + R[b, b0] * site_pos[s0]
        x1 = P[b, b1] + R[b, b1] * site_pos[s1]
        sd = P[b, bs] + R[b, bs] * site_pos[ss]
        gpos = P[b, bg] + R[b, bg] * geom_pos[g]
        gR = R[b, bg] * geom_R[g]
        wl, tp0, tp1 = _wp_wrap_cyl_outside(x0, x1, gpos, gR, sd, tri_has_side[k], geom_radius[g])
        if wl >= 0.0:
            total = total + _wp_norm3(tp0 - x0) + wl + _wp_norm3(x1 - tp1)
        else:
            total = total + _wp_norm3(x1 - x0)
    L_out[b, m] = total


@wp.kernel
def _muscle_lengths_bwd_wrenches_cyl_tiled(
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    grad_L: wp.array2d[float],
    nb: int,
    n_pairs: int,
    n_tris: int,
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    pair_col: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    tri_col: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    W_f: wp.array2d[wp.vec3],
    W_t: wp.array2d[wp.vec3],
):
    b, lane = wp.tid()
    z3 = wp.vec3(0.0, 0.0, 0.0)
    if lane < nb:
        _smem_wf(lane, z3, 1)
        _smem_wt(lane, z3, 1)
    _wp_syncthreads()

    for k in range(lane, n_pairs, 64):
        gl = grad_L[b, pair_col[k]]
        if gl != 0.0:
            s0 = pair_s0[k]
            s1 = pair_s1[k]
            b0 = site_body[s0]
            b1 = site_body[s1]
            r0 = R[b, b0] * site_pos[s0]
            r1 = R[b, b1] * site_pos[s1]
            x0 = P[b, b0] + r0
            x1 = P[b, b1] + r1
            d = x1 - x0
            u = d * (gl / _wp_norm3(d))
            _smem_wf(b1, u, 2)
            _smem_wt(b1, wp.cross(r1, u), 2)
            _smem_wf(b0, -u, 2)
            _smem_wt(b0, wp.cross(u, r0), 2)

    for k in range(lane, n_tris, 64):
        gl = grad_L[b, tri_col[k]]
        if gl != 0.0:
            s0 = tri_s0[k]
            g = tri_g[k]
            s1 = tri_s1[k]
            ss = tri_side[k]
            b0 = site_body[s0]
            bg = geom_body[g]
            b1 = site_body[s1]
            bs = site_body[ss]
            r0 = R[b, b0] * site_pos[s0]
            r1 = R[b, b1] * site_pos[s1]
            x0 = P[b, b0] + r0
            x1 = P[b, b1] + r1
            sd = P[b, bs] + R[b, bs] * site_pos[ss]
            gp = P[b, bg]
            gpos = gp + R[b, bg] * geom_pos[g]
            gR = R[b, bg] * geom_R[g]
            wl, tp0, tp1 = _wp_wrap_cyl_outside(x0, x1, gpos, gR, sd, tri_has_side[k], geom_radius[g])
            if wl >= 0.0:
                da = tp0 - x0
                db = x1 - tp1
                ua = da * (gl / _wp_norm3(da))
                ub = db * (gl / _wp_norm3(db))
                _smem_wf(b0, -ua, 2)
                _smem_wt(b0, wp.cross(ua, r0), 2)
                _smem_wf(b1, ub, 2)
                _smem_wt(b1, wp.cross(r1, ub), 2)
                _smem_wf(bg, ua - ub, 2)
                _smem_wt(bg, wp.cross(tp0 - gp, ua) - wp.cross(tp1 - gp, ub), 2)
            else:
                ds = x1 - x0
                us = ds * (gl / _wp_norm3(ds))
                _smem_wf(b0, -us, 2)
                _smem_wt(b0, wp.cross(us, r0), 2)
                _smem_wf(b1, us, 2)
                _smem_wt(b1, wp.cross(r1, us), 2)

    _wp_syncthreads()
    if lane < nb:
        W_f[b, lane] = _smem_wf(lane, z3, 0)
        W_t[b, lane] = _smem_wt(lane, z3, 0)


@wp.kernel
def _muscle_lengths_bwd_joints_only_kernel(
    q: wp.array2d[float],
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    W_f: wp.array2d[wp.vec3],
    W_t: wp.array2d[wp.vec3],
    nb: int,
    nq: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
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
    grad_q: wp.array2d[float],
):
    b = wp.tid()
    for j in range(nq):
        grad_q[b, j] = 0.0
    for rev in range(nb - 1):
        i = nb - 1 - rev
        par = parent[i]
        if par < 0:
            continue
        fi = W_f[b, i]
        ti = W_t[b, i]
        Pi = P[b, i]
        pp = P[b, par]
        Rp = R[b, par]
        W_f[b, par] = W_f[b, par] + fi
        W_t[b, par] = W_t[b, par] + ti + wp.cross(Pi - pp, fi)
        num = body_jnt_num[i]
        if num == 0:
            continue
        pi = pp + Rp * off_p[i]
        Ri = Rp * off_R[i]
        adr = body_jnt_adr[i]
        for k in range(num):
            jt = adr + k
            qj, dqc, src = _wp_eval_joint(q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0)
            axis_w = Ri * j_axis[jt]
            if j_slide[jt] != 0:
                g_jt = wp.dot(fi, axis_w)
                pi = pi + axis_w * qj
            else:
                anchor = pi
                if j_has_pos[jt] != 0:
                    anchor = pi + Ri * j_pos[jt]
                g_jt = wp.dot(ti + wp.cross(Pi - anchor, fi), axis_w)
                Ri = Ri * _wp_rodrigues(j_axis[jt], qj)
                if j_has_pos[jt] != 0:
                    pi = anchor - Ri * j_pos[jt]
            grad_q[b, src] = grad_q[b, src] + g_jt * dqc


@wp.kernel
def _muscle_lengths_fwd_kernel(
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    M: int,
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    m_pair_adr: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    m_tri_adr: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    tri_cyl: wp.array[int],
    L_out: wp.array2d[float],
):
    tid = wp.tid()
    b = tid // M
    m = tid - b * M
    total = float(0.0)
    p0_i = m_pair_adr[m]
    p1_i = m_pair_adr[m + 1]
    for k in range(p0_i, p1_i):
        s0 = pair_s0[k]
        s1 = pair_s1[k]
        b0 = site_body[s0]
        b1 = site_body[s1]
        x0 = P[b, b0] + R[b, b0] * site_pos[s0]
        x1 = P[b, b1] + R[b, b1] * site_pos[s1]
        total = total + _wp_norm3(x1 - x0)
    t0_i = m_tri_adr[m]
    t1_i = m_tri_adr[m + 1]
    for k in range(t0_i, t1_i):
        s0 = tri_s0[k]
        g = tri_g[k]
        s1 = tri_s1[k]
        ss = tri_side[k]
        b0 = site_body[s0]
        bg = geom_body[g]
        b1 = site_body[s1]
        bs = site_body[ss]
        x0 = P[b, b0] + R[b, b0] * site_pos[s0]
        x1 = P[b, b1] + R[b, b1] * site_pos[s1]
        sd = P[b, bs] + R[b, bs] * site_pos[ss]
        gpos = P[b, bg] + R[b, bg] * geom_pos[g]
        gR = R[b, bg] * geom_R[g]
        wl, tp0, tp1 = _wp_wrap_triple(x0, x1, gpos, gR, sd, tri_has_side[k], tri_cyl[k], geom_radius[g])
        if wl >= 0.0:
            total = total + _wp_norm3(tp0 - x0) + wl + _wp_norm3(x1 - tp1)
        else:
            total = total + _wp_norm3(x1 - x0)
    L_out[b, m] = total


@wp.kernel
def _muscle_lengths_bwd_kernel(
    q: wp.array2d[float],
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    grad_L: wp.array2d[float],
    W_f: wp.array2d[wp.vec3],
    W_t: wp.array2d[wp.vec3],
    nb: int,
    nq: int,
    n_pairs: int,
    n_tris: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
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
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    pair_col: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    tri_col: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    tri_cyl: wp.array[int],
    grad_q: wp.array2d[float],
):
    b = wp.tid()
    z3 = wp.vec3(0.0, 0.0, 0.0)
    for i in range(nb):
        W_f[b, i] = z3
        W_t[b, i] = z3
    for k in range(n_pairs):
        gl = grad_L[b, pair_col[k]]
        if gl != 0.0:
            s0 = pair_s0[k]
            s1 = pair_s1[k]
            b0 = site_body[s0]
            b1 = site_body[s1]
            r0 = R[b, b0] * site_pos[s0]
            r1 = R[b, b1] * site_pos[s1]
            x0 = P[b, b0] + r0
            x1 = P[b, b1] + r1
            d = x1 - x0
            u = d * (gl / _wp_norm3(d))
            W_f[b, b1] = W_f[b, b1] + u
            W_t[b, b1] = W_t[b, b1] + wp.cross(r1, u)
            W_f[b, b0] = W_f[b, b0] - u
            W_t[b, b0] = W_t[b, b0] + wp.cross(u, r0)
    for k in range(n_tris):
        gl = grad_L[b, tri_col[k]]
        if gl != 0.0:
            s0 = tri_s0[k]
            g = tri_g[k]
            s1 = tri_s1[k]
            ss = tri_side[k]
            b0 = site_body[s0]
            bg = geom_body[g]
            b1 = site_body[s1]
            bs = site_body[ss]
            r0 = R[b, b0] * site_pos[s0]
            r1 = R[b, b1] * site_pos[s1]
            x0 = P[b, b0] + r0
            x1 = P[b, b1] + r1
            sd = P[b, bs] + R[b, bs] * site_pos[ss]
            gp = P[b, bg]
            gpos = gp + R[b, bg] * geom_pos[g]
            gR = R[b, bg] * geom_R[g]
            wl, tp0, tp1 = _wp_wrap_triple(x0, x1, gpos, gR, sd, tri_has_side[k], tri_cyl[k], geom_radius[g])
            if wl >= 0.0:
                da = tp0 - x0
                db = x1 - tp1
                ua = da * (gl / _wp_norm3(da))
                ub = db * (gl / _wp_norm3(db))
                W_f[b, b0] = W_f[b, b0] - ua
                W_t[b, b0] = W_t[b, b0] + wp.cross(ua, r0)
                W_f[b, b1] = W_f[b, b1] + ub
                W_t[b, b1] = W_t[b, b1] + wp.cross(r1, ub)
                W_f[b, bg] = W_f[b, bg] + (ua - ub)
                W_t[b, bg] = W_t[b, bg] + wp.cross(tp0 - gp, ua) - wp.cross(tp1 - gp, ub)
            else:
                ds = x1 - x0
                us = ds * (gl / _wp_norm3(ds))
                W_f[b, b0] = W_f[b, b0] - us
                W_t[b, b0] = W_t[b, b0] + wp.cross(us, r0)
                W_f[b, b1] = W_f[b, b1] + us
                W_t[b, b1] = W_t[b, b1] + wp.cross(r1, us)
    for j in range(nq):
        grad_q[b, j] = 0.0
    for rev in range(nb - 1):
        i = nb - 1 - rev
        par = parent[i]
        if par < 0:
            continue
        fi = W_f[b, i]
        ti = W_t[b, i]
        Pi = P[b, i]
        pp = P[b, par]
        Rp = R[b, par]
        W_f[b, par] = W_f[b, par] + fi
        W_t[b, par] = W_t[b, par] + ti + wp.cross(Pi - pp, fi)
        num = body_jnt_num[i]
        if num == 0:
            continue
        pi = pp + Rp * off_p[i]
        Ri = Rp * off_R[i]
        adr = body_jnt_adr[i]
        for k in range(num):
            jt = adr + k
            qj, dqc, src = _wp_eval_joint(q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0)
            axis_w = Ri * j_axis[jt]
            if j_slide[jt] != 0:
                g_jt = wp.dot(fi, axis_w)
                pi = pi + axis_w * qj
            else:
                anchor = pi
                if j_has_pos[jt] != 0:
                    anchor = pi + Ri * j_pos[jt]
                g_jt = wp.dot(ti + wp.cross(Pi - anchor, fi), axis_w)
                Ri = Ri * _wp_rodrigues(j_axis[jt], qj)
                if j_has_pos[jt] != 0:
                    pi = anchor - Ri * j_pos[jt]
            grad_q[b, src] = grad_q[b, src] + g_jt * dqc


@torch.library.custom_op("shoemimic::muscle_lengths_fwd", mutates_args=())
def _muscle_lengths_fwd_op(
    q: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor, R_off_T: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
    site_body: torch.Tensor, site_pos: torch.Tensor,
    geom_body: torch.Tensor, geom_pos: torch.Tensor, geom_R: torch.Tensor, geom_radius: torch.Tensor,
    m_pair_adr: torch.Tensor, pair_col: torch.Tensor, pair_s0: torch.Tensor, pair_s1: torch.Tensor,
    m_tri_adr: torch.Tensor, tri_col: torch.Tensor, tri_s0: torch.Tensor, tri_g: torch.Tensor, tri_s1: torch.Tensor,
    tri_side: torch.Tensor, tri_has_side: torch.Tensor, tri_cyl: torch.Tensor,
    num_muscles: int, n_pairs: int, n_tris: int, cyl_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c = q.float().contiguous()
    B = q_c.shape[0]
    nb = parent.shape[0]
    P = q_c.new_empty((B, nb, 3))
    R = q_c.new_empty((B, nb, 3, 3))
    L = q_c.new_empty((B, num_muscles))
    dev = wp.device_from_torch(q_c.device)
    st = _warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _fk_bodies_kernel, dim=B, block_dim=32,
        inputs=[
            wf(q_c, wp.float32), nb, wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33), wf(R_off_T, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(P, wp.vec3), wf(R, wp.mat33),
        ],
        stream=st, device=dev,
    )
    if cyl_only:
        wp.launch(
            _muscle_lengths_fwd_cyl_kernel, dim=B * num_muscles,
            inputs=[
                wf(P, wp.vec3), wf(R, wp.mat33), num_muscles,
                wf(site_body, wp.int32), wf(site_pos, wp.vec3),
                wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
                wf(m_pair_adr, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
                wf(m_tri_adr, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
                wf(tri_side, wp.int32), wf(tri_has_side, wp.int32),
                wf(L, wp.float32),
            ],
            stream=st, device=dev,
        )
    else:
        wp.launch(
            _muscle_lengths_fwd_kernel, dim=B * num_muscles,
            inputs=[
                wf(P, wp.vec3), wf(R, wp.mat33), num_muscles,
                wf(site_body, wp.int32), wf(site_pos, wp.vec3),
                wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
                wf(m_pair_adr, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
                wf(m_tri_adr, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
                wf(tri_side, wp.int32), wf(tri_has_side, wp.int32), wf(tri_cyl, wp.int32),
                wf(L, wp.float32),
            ],
            stream=st, device=dev,
        )
    return L, P, R


@_muscle_lengths_fwd_op.register_fake
def _(q, parent, off_p, off_R, R_off_T, body_jnt_adr, body_jnt_num, j_slide, j_axis, j_pos, j_has_pos,
      j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0, site_body, site_pos,
      geom_body, geom_pos, geom_R, geom_radius, m_pair_adr, pair_col, pair_s0, pair_s1,
      m_tri_adr, tri_col, tri_s0, tri_g, tri_s1, tri_side, tri_has_side, tri_cyl,
      num_muscles, n_pairs, n_tris, cyl_only):
    B = q.shape[0]
    nb = parent.shape[0]
    return (
        q.new_empty((B, num_muscles), dtype=torch.float32),
        q.new_empty((B, nb, 3), dtype=torch.float32),
        q.new_empty((B, nb, 3, 3), dtype=torch.float32),
    )


@torch.library.custom_op("shoemimic::muscle_lengths_bwd", mutates_args=())
def _muscle_lengths_bwd_op(
    q: torch.Tensor, P: torch.Tensor, R: torch.Tensor, grad_L: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
    site_body: torch.Tensor, site_pos: torch.Tensor,
    geom_body: torch.Tensor, geom_pos: torch.Tensor, geom_R: torch.Tensor, geom_radius: torch.Tensor,
    pair_col: torch.Tensor, pair_s0: torch.Tensor, pair_s1: torch.Tensor,
    tri_col: torch.Tensor, tri_s0: torch.Tensor, tri_g: torch.Tensor, tri_s1: torch.Tensor,
    tri_side: torch.Tensor, tri_has_side: torch.Tensor, tri_cyl: torch.Tensor,
    n_pairs: int, n_tris: int, cyl_only: bool,
) -> torch.Tensor:
    q_c = q.float().contiguous()
    P_c = P.float().contiguous()
    R_c = R.float().contiguous()
    gL_c = grad_L.float().contiguous()
    B, nq = q_c.shape[0], q_c.shape[1]
    nb = parent.shape[0]
    grad_q = torch.empty_like(q_c)
    dev = wp.device_from_torch(q_c.device)
    st = _warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    W_f = q_c.new_empty((B, nb, 3))
    W_t = q_c.new_empty((B, nb, 3))
    if cyl_only and nb <= _WP_MAX_SMEM_BODIES:
        wp.launch_tiled(
            _muscle_lengths_bwd_wrenches_cyl_tiled, dim=B, block_dim=64,
            inputs=[
                wf(P_c, wp.vec3), wf(R_c, wp.mat33), wf(gL_c, wp.float32),
                nb, n_pairs, n_tris,
                wf(site_body, wp.int32), wf(site_pos, wp.vec3),
                wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
                wf(pair_col, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
                wf(tri_col, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
                wf(tri_side, wp.int32), wf(tri_has_side, wp.int32),
                wf(W_f, wp.vec3), wf(W_t, wp.vec3),
            ],
            stream=st, device=dev,
        )
        wp.launch(
            _muscle_lengths_bwd_joints_only_kernel, dim=B, block_dim=32,
            inputs=[
                wf(q_c, wp.float32), wf(P_c, wp.vec3), wf(R_c, wp.mat33), wf(W_f, wp.vec3), wf(W_t, wp.vec3),
                nb, nq, wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33),
                wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
                wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
                wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
                wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
                wf(grad_q, wp.float32),
            ],
            stream=st, device=dev,
        )
        return grad_q
    wp.launch(
        _muscle_lengths_bwd_kernel, dim=B,
        inputs=[
            wf(q_c, wp.float32), wf(P_c, wp.vec3), wf(R_c, wp.mat33), wf(gL_c, wp.float32),
            wf(W_f, wp.vec3), wf(W_t, wp.vec3), nb, nq, n_pairs, n_tris,
            wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(site_body, wp.int32), wf(site_pos, wp.vec3),
            wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
            wf(pair_col, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
            wf(tri_col, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
            wf(tri_side, wp.int32), wf(tri_has_side, wp.int32), wf(tri_cyl, wp.int32),
            wf(grad_q, wp.float32),
        ],
        stream=st, device=dev,
    )
    return grad_q


@_muscle_lengths_bwd_op.register_fake
def _(q, P, R, grad_L, parent, off_p, off_R, body_jnt_adr, body_jnt_num, j_slide, j_axis, j_pos, j_has_pos,
      j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0, site_body, site_pos,
      geom_body, geom_pos, geom_R, geom_radius, pair_col, pair_s0, pair_s1,
      tri_col, tri_s0, tri_g, tri_s1, tri_side, tri_has_side, tri_cyl, n_pairs, n_tris, cyl_only):
    return q.new_empty(q.shape, dtype=torch.float32)


def _muscle_lengths_setup_context(ctx, inputs, output):
    q = inputs[0]
    _, P, R = output
    # Skip R_off_T (4), m_pair_adr (24), m_tri_adr (28), and the 4 trailing scalars.
    ctx.save_for_backward(
        q, P, R,
        inputs[1], inputs[2], inputs[3],
        *inputs[5:24],
        inputs[25], inputs[26], inputs[27],
        *inputs[29:36],
    )
    ctx.meta = (int(inputs[37]), int(inputs[38]), bool(inputs[39]))


def _muscle_lengths_autograd(ctx, grad_L, _grad_P, _grad_R):
    saved = ctx.saved_tensors
    q, P, R = saved[0], saved[1], saved[2]
    n_pairs, n_tris, cyl_only = ctx.meta
    grad_q = _muscle_lengths_bwd_op(q, P, R, grad_L, *saved[3:], n_pairs, n_tris, cyl_only)
    return (grad_q,) + (None,) * 39


_muscle_lengths_fwd_op.register_autograd(_muscle_lengths_autograd, setup_context=_muscle_lengths_setup_context)


@wp.func
def _wp_skew(v: wp.vec3) -> wp.mat33:
    return wp.mat33(
        0.0, -v[2], v[1],
        v[2], 0.0, -v[0],
        -v[1], v[0], 0.0,
    )


@wp.func
def _wp_outer(a: wp.vec3, b: wp.vec3) -> wp.mat33:
    return wp.mat33(
        a[0] * b[0], a[0] * b[1], a[0] * b[2],
        a[1] * b[0], a[1] * b[1], a[1] * b[2],
        a[2] * b[0], a[2] * b[1], a[2] * b[2],
    )


@wp.func
def _wp_eval_joint_d2(
    q: wp.array2d[float],
    b: int,
    jt: int,
    j_is_coupled: wp.array[int],
    j_src_col: wp.array[int],
    j_q0: wp.array[float],
    c_src: wp.array[int],
    c_coef: wp.array2d[float],
    c_q0: wp.array[float],
    c_src_q0: wp.array[float],
) -> tuple[float, float, float, int]:
    col = j_src_col[jt]
    if j_is_coupled[jt] == 0:
        return q[b, col] - j_q0[jt], 1.0, 0.0, col
    src = c_src[col]
    d = q[b, src] - c_src_q0[col]
    c0 = c_coef[col, 0]
    c1 = c_coef[col, 1]
    c2 = c_coef[col, 2]
    c3 = c_coef[col, 3]
    c4 = c_coef[col, 4]
    qc = c_q0[col] + c0 + d * (c1 + d * (c2 + d * (c3 + d * c4)))
    dqc = c1 + d * (2.0 * c2 + d * (3.0 * c3 + d * 4.0 * c4))
    ddqc = 2.0 * c2 + d * (6.0 * c3 + d * 12.0 * c4)
    return qc - j_q0[jt], dqc, ddqc, src


@wp.func
def _wp_wrap_cyl_outside_bwd(
    x0: wp.vec3, x1: wp.vec3, gpos: wp.vec3, gR: wp.mat33, sd: wp.vec3, has_side: int, r: float,
    g_t0: wp.vec3, g_t1: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.mat33]:
    """Exact reverse-mode gradient of ``_wp_wrap_cyl_outside`` w.r.t. ``(x0, x1, gpos, gR)`` given ``(g_t0, g_t1)``."""
    gRt = wp.transpose(gR)
    d0 = x0 - gpos
    d1 = x1 - gpos
    p0 = gRt * d0
    p1 = gRt * d1
    sp = gRt * (sd - gpos)
    e0x, e0y = p0[0], p0[1]
    e1x, e1y = p1[0], p1[1]
    sn = _wp_norm2(sp[0], sp[1])
    s2x = (sp[0] / sn) * r
    s2y = (sp[1] / sn) * r

    sq0 = e0x * e0x + e0y * e0y
    sq1 = e1x * e1x + e1y * e1y
    sqr = r * r
    s0 = wp.sqrt(wp.max(sq0 - sqr, _WP_EPS30))
    s1 = wp.sqrt(wp.max(sq1 - sqr, _WP_EPS30))
    q0_den = wp.max(sq0, _WP_MINVAL)
    q1_den = wp.max(sq1, _WP_MINVAL)
    t00x = (e0x * sqr + r * e0y * s0) / q0_den
    t00y = (e0y * sqr - r * e0x * s0) / q0_den
    t01x = (e1x * sqr - r * e1y * s1) / q1_den
    t01y = (e1y * sqr + r * e1x * s1) / q1_den
    t10x = (e0x * sqr - r * e0y * s0) / q0_den
    t10y = (e0y * sqr + r * e0x * s0) / q0_den
    t11x = (e1x * sqr + r * e1y * s1) / q1_den
    t11y = (e1y * sqr - r * e1x * s1) / q1_den
    if has_side != 0:
        m0x, m0y = t00x + t01x, t00y + t01y
        good0 = (m0x * s2x + m0y * s2y) / _wp_norm2(m0x, m0y)
        m1x, m1y = t10x + t11x, t10y + t11y
        good1 = (m1x * s2x + m1y * s2y) / _wp_norm2(m1x, m1y)
    else:
        d0x, d0y = t00x - t01x, t00y - t01y
        good0 = -(d0x * d0x + d0y * d0y)
        d1x, d1y = t10x - t11x, t10y - t11y
        good1 = -(d1x * d1x + d1y * d1y)
    if _wp_is_intersect2(e0x, e0y, t00x, t00y, e1x, e1y, t01x, t01y) != 0:
        good0 = -10000.0
    if _wp_is_intersect2(e0x, e0y, t10x, t10y, e1x, e1y, t11x, t11y) != 0:
        good1 = -10000.0
    first = good0 > good1
    if first:
        p0x, p0y, p1x, p1y, sg = t00x, t00y, t01x, t01y, float(1.0)
    else:
        p0x, p0y, p1x, p1y, sg = t10x, t10y, t11x, t11y, float(-1.0)

    np0 = _wp_norm2(p0x, p0y)
    np1 = _wp_norm2(p1x, p1y)
    cos_raw = (p0x * p1x + p0y * p1y) / (np0 * np1)
    cos_c = wp.clamp(cos_raw, -1.0 + 1.0e-7, 1.0 - 1.0e-7)
    ang = wp.acos(cos_c)
    cross = p0y * p1x - p0x * p1y
    reflex = (cross > 0.0 and not first) or (cross < 0.0 and first)
    if reflex:
        ang = _WP_TWO_PI - ang
    wl = r * ang
    dx0, dy0 = e0x - p0x, e0y - p0y
    dx1, dy1 = e1x - p1x, e1y - p1y
    L0 = _wp_norm2(dx0, dy0)
    L1 = _wp_norm2(dx1, dy1)
    tot_raw = L0 + wl + L1
    tot = wp.max(tot_raw, _WP_MINVAL)
    inv_tot = 1.0 / tot
    r0 = L0 * inv_tot
    r1 = (L0 + wl) * inv_tot
    dz = p1[2] - p0[2]
    z0 = p0[2] + dz * r0
    z1 = p0[2] + dz * r1
    res0 = wp.vec3(p0x, p0y, z0)
    res1 = wp.vec3(p1x, p1y, z1)

    g_gpos = g_t0 + g_t1
    g_gR = _wp_outer(g_t0, res0) + _wp_outer(g_t1, res1)
    g_res0 = gRt * g_t0
    g_res1 = gRt * g_t1
    gp0x, gp0y, gz0 = g_res0[0], g_res0[1], g_res0[2]
    gp1x, gp1y, gz1 = g_res1[0], g_res1[1], g_res1[2]

    gp0z = gz0 * (1.0 - r0) + gz1 * (1.0 - r1)
    gp1z = gz0 * r0 + gz1 * r1
    g_r0 = gz0 * dz
    g_r1 = gz1 * dz
    g_tot = (-(g_r0 * r0 + g_r1 * r1) * inv_tot) if (tot_raw >= _WP_MINVAL) else 0.0
    g_L0 = (g_r0 + g_r1) * inv_tot + g_tot
    g_wl = g_r1 * inv_tot + g_tot
    g_L1 = g_tot

    c0 = g_L0 / L0
    ge0x, ge0y = c0 * dx0, c0 * dy0
    gp0x = gp0x - c0 * dx0
    gp0y = gp0y - c0 * dy0
    c1 = g_L1 / L1
    ge1x, ge1y = c1 * dx1, c1 * dy1
    gp1x = gp1x - c1 * dx1
    gp1y = gp1y - c1 * dy1

    if cos_raw > -1.0 + 1.0e-7 and cos_raw < 1.0 - 1.0e-7:
        g_ang = g_wl * r * (-1.0 if reflex else 1.0)
        g_cos = g_ang * (-1.0 / wp.sqrt(wp.max(1.0 - cos_c * cos_c, _WP_EPS30)))
        inv_n = 1.0 / (np0 * np1)
        gp0x = gp0x + g_cos * (p1x * inv_n - cos_raw * p0x / (np0 * np0))
        gp0y = gp0y + g_cos * (p1y * inv_n - cos_raw * p0y / (np0 * np0))
        gp1x = gp1x + g_cos * (p0x * inv_n - cos_raw * p1x / (np1 * np1))
        gp1y = gp1y + g_cos * (p0y * inv_n - cos_raw * p1y / (np1 * np1))

    iq0 = 1.0 / q0_den
    cs0 = sg * r * iq0
    ge0x = ge0x + gp0x * (sqr * iq0) + gp0y * (-cs0 * s0)
    ge0y = ge0y + gp0x * (cs0 * s0) + gp0y * (sqr * iq0)
    g_s0 = (gp0x * e0y - gp0y * e0x) * cs0
    g_sq0 = (-(gp0x * p0x + gp0y * p0y) * iq0 if sq0 >= _WP_MINVAL else 0.0) + (g_s0 / (2.0 * s0) if (sq0 - sqr > _WP_EPS30) else 0.0)
    ge0x = ge0x + 2.0 * e0x * g_sq0
    ge0y = ge0y + 2.0 * e0y * g_sq0

    iq1 = 1.0 / q1_den
    cs1 = -sg * r * iq1
    ge1x = ge1x + gp1x * (sqr * iq1) + gp1y * (-cs1 * s1)
    ge1y = ge1y + gp1x * (cs1 * s1) + gp1y * (sqr * iq1)
    g_s1 = (gp1x * e1y - gp1y * e1x) * cs1
    g_sq1 = (-(gp1x * p1x + gp1y * p1y) * iq1 if sq1 >= _WP_MINVAL else 0.0) + (g_s1 / (2.0 * s1) if (sq1 - sqr > _WP_EPS30) else 0.0)
    ge1x = ge1x + 2.0 * e1x * g_sq1
    ge1y = ge1y + 2.0 * e1y * g_sq1

    gp0_3 = wp.vec3(ge0x, ge0y, gp0z)
    gp1_3 = wp.vec3(ge1x, ge1y, gp1z)
    g_x0 = gR * gp0_3
    g_x1 = gR * gp1_3
    g_gpos = g_gpos - g_x0 - g_x1
    g_gR = g_gR + _wp_outer(d0, gp0_3) + _wp_outer(d1, gp1_3)
    return g_x0, g_x1, g_gpos, g_gR


@wp.kernel
def _fk_body_jac_col_fwd_kernel(
    q: wp.array2d[float],
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    nb: int,
    nq: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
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
    Jv_out: wp.array3d[wp.vec3],
    Jw_out: wp.array3d[wp.vec3],
):
    tid = wp.tid()
    b = tid // nq
    j = tid - b * nq
    z3 = wp.vec3(0.0, 0.0, 0.0)
    for i in range(nb):
        par = parent[i]
        if par < 0:
            Jv_out[b, i, j] = z3
            Jw_out[b, i, j] = z3
        else:
            Rp = R[b, par]
            off_w = Rp * off_p[i]
            Ri = Rp * off_R[i]
            jw_i = Jw_out[b, par, j]
            jv_i = Jv_out[b, par, j] + wp.cross(jw_i, off_w)
            adr = body_jnt_adr[i]
            num = body_jnt_num[i]
            for k in range(num):
                jt = adr + k
                qj, dqc, _ddqc, src = _wp_eval_joint_d2(
                    q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                )
                axis_l = j_axis[jt]
                axis_w = Ri * axis_l
                if j_slide[jt] != 0:
                    dp = axis_w * qj
                    jv_i = jv_i + wp.cross(jw_i, dp)
                    if j == src:
                        jv_i = jv_i + axis_w * dqc
                elif j_has_pos[jt] == 0:
                    if j == src:
                        jw_i = jw_i + axis_w * dqc
                    Ri = Ri * _wp_rodrigues(axis_l, qj)
                else:
                    jp = j_pos[jt]
                    off0 = Ri * jp
                    jv_i = jv_i + wp.cross(jw_i, off0)
                    if j == src:
                        jw_i = jw_i + axis_w * dqc
                    Ri = Ri * _wp_rodrigues(axis_l, qj)
                    off1 = Ri * jp
                    jv_i = jv_i - wp.cross(jw_i, off1)
            Jv_out[b, i, j] = jv_i
            Jw_out[b, i, j] = jw_i


@wp.kernel
def _muscle_lma_fwd_cyl_kernel(
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    Jv: wp.array3d[wp.vec3],
    Jw: wp.array3d[wp.vec3],
    qd: wp.array2d[float],
    M: int,
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    m_pair_adr: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    m_tri_adr: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    m_jnt_adr: wp.array[int],
    m_jnt_idx: wp.array[int],
    L_out: wp.array2d[float],
    Ld_out: wp.array2d[float],
    JL_out: wp.array3d[float],
):
    tid = wp.tid()
    b = tid // M
    m = tid - b * M
    total_L = float(0.0)
    j0 = m_jnt_adr[m]
    j1 = m_jnt_adr[m + 1]
    p0_i = m_pair_adr[m]
    p1_i = m_pair_adr[m + 1]
    for k in range(p0_i, p1_i):
        s0 = pair_s0[k]
        s1 = pair_s1[k]
        b0 = site_body[s0]
        b1 = site_body[s1]
        r0 = R[b, b0] * site_pos[s0]
        r1 = R[b, b1] * site_pos[s1]
        x0 = P[b, b0] + r0
        x1 = P[b, b1] + r1
        d = x1 - x0
        n = _wp_norm3(d)
        total_L = total_L + n
        if b0 == b1:
            continue
        u = d / n
        t1 = wp.cross(r1, u)
        t0 = wp.cross(u, r0)
        for ji in range(j0, j1):
            j = m_jnt_idx[ji]
            val = (
                wp.dot(u, Jv[b, b1, j]) + wp.dot(t1, Jw[b, b1, j])
                - wp.dot(u, Jv[b, b0, j]) + wp.dot(t0, Jw[b, b0, j])
            )
            JL_out[b, m, j] = JL_out[b, m, j] + val
    t0_i = m_tri_adr[m]
    t1_i = m_tri_adr[m + 1]
    for k in range(t0_i, t1_i):
        s0 = tri_s0[k]
        g = tri_g[k]
        s1 = tri_s1[k]
        ss = tri_side[k]
        b0 = site_body[s0]
        bg = geom_body[g]
        b1 = site_body[s1]
        bs = site_body[ss]
        r0 = R[b, b0] * site_pos[s0]
        r1 = R[b, b1] * site_pos[s1]
        x0 = P[b, b0] + r0
        x1 = P[b, b1] + r1
        sd = P[b, bs] + R[b, bs] * site_pos[ss]
        gp = P[b, bg]
        gpos = gp + R[b, bg] * geom_pos[g]
        gR = R[b, bg] * geom_R[g]
        wl, tp0, tp1 = _wp_wrap_cyl_outside(x0, x1, gpos, gR, sd, tri_has_side[k], geom_radius[g])
        if wl >= 0.0:
            da = tp0 - x0
            db = x1 - tp1
            na = _wp_norm3(da)
            nb_l = _wp_norm3(db)
            ua = da / na
            ub = db / nb_l
            total_L = total_L + na + wl + nb_l
            t0w = wp.cross(ua, r0)
            t1w = wp.cross(r1, ub)
            ug = ua - ub
            tg = wp.cross(tp0 - gp, ua) - wp.cross(tp1 - gp, ub)
            for ji in range(j0, j1):
                j = m_jnt_idx[ji]
                val = (
                    -wp.dot(ua, Jv[b, b0, j]) + wp.dot(t0w, Jw[b, b0, j])
                    + wp.dot(ub, Jv[b, b1, j]) + wp.dot(t1w, Jw[b, b1, j])
                    + wp.dot(ug, Jv[b, bg, j]) + wp.dot(tg, Jw[b, bg, j])
                )
                JL_out[b, m, j] = JL_out[b, m, j] + val
        else:
            ds = x1 - x0
            ns = _wp_norm3(ds)
            us = ds / ns
            total_L = total_L + ns
            t0w = wp.cross(us, r0)
            t1w = wp.cross(r1, us)
            for ji in range(j0, j1):
                j = m_jnt_idx[ji]
                val = (
                    -wp.dot(us, Jv[b, b0, j]) + wp.dot(t0w, Jw[b, b0, j])
                    + wp.dot(us, Jv[b, b1, j]) + wp.dot(t1w, Jw[b, b1, j])
                )
                JL_out[b, m, j] = JL_out[b, m, j] + val
    ld = float(0.0)
    for ji in range(j0, j1):
        j = m_jnt_idx[ji]
        ld = ld + JL_out[b, m, j] * qd[b, j]
    L_out[b, m] = total_L
    Ld_out[b, m] = ld


@wp.kernel
def _muscle_lma_bwd_wrenches_cyl_kernel(
    P: wp.array2d[wp.vec3],
    R: wp.array2d[wp.mat33],
    Jv: wp.array3d[wp.vec3],
    Jw: wp.array3d[wp.vec3],
    G: wp.array3d[float],
    M: int,
    site_body: wp.array[int],
    site_pos: wp.array[wp.vec3],
    geom_body: wp.array[int],
    geom_pos: wp.array[wp.vec3],
    geom_R: wp.array[wp.mat33],
    geom_radius: wp.array[float],
    m_pair_adr: wp.array[int],
    pair_s0: wp.array[int],
    pair_s1: wp.array[int],
    m_tri_adr: wp.array[int],
    tri_s0: wp.array[int],
    tri_g: wp.array[int],
    tri_s1: wp.array[int],
    tri_side: wp.array[int],
    tri_has_side: wp.array[int],
    m_jnt_adr: wp.array[int],
    m_jnt_idx: wp.array[int],
    gP: wp.array2d[wp.vec3],
    gR: wp.array2d[wp.mat33],
    gJv: wp.array3d[wp.vec3],
    gJw: wp.array3d[wp.vec3],
):
    tid = wp.tid()
    b = tid // M
    m = tid - b * M
    j0 = m_jnt_adr[m]
    j1 = m_jnt_adr[m + 1]
    z3 = wp.vec3(0.0, 0.0, 0.0)

    p0_i = m_pair_adr[m]
    p1_i = m_pair_adr[m + 1]
    for k in range(p0_i, p1_i):
        s0 = pair_s0[k]
        s1 = pair_s1[k]
        b0 = site_body[s0]
        b1 = site_body[s1]
        if b0 == b1:
            continue
        sp0 = site_pos[s0]
        sp1 = site_pos[s1]
        r0 = R[b, b0] * sp0
        r1 = R[b, b1] * sp1
        x0 = P[b, b0] + r0
        x1 = P[b, b1] + r1
        d = x1 - x0
        n = _wp_norm3(d)
        u = d / n
        t1 = wp.cross(r1, u)
        t0 = wp.cross(u, r0)
        v0 = wp.vec3(0.0, 0.0, 0.0)
        w0 = wp.vec3(0.0, 0.0, 0.0)
        v1 = wp.vec3(0.0, 0.0, 0.0)
        w1 = wp.vec3(0.0, 0.0, 0.0)
        for ji in range(j0, j1):
            j = m_jnt_idx[ji]
            gv = G[b, m, j]
            if gv != 0.0:
                v0 = v0 + Jv[b, b0, j] * gv
                w0 = w0 + Jw[b, b0, j] * gv
                v1 = v1 + Jv[b, b1, j] * gv
                w1 = w1 + Jw[b, b1, j] * gv
                wp.atomic_add(gJv, b, b1, j, u * gv)
                wp.atomic_add(gJw, b, b1, j, t1 * gv)
                wp.atomic_add(gJv, b, b0, j, -u * gv)
                wp.atomic_add(gJw, b, b0, j, t0 * gv)
        u_v = (v1 + wp.cross(w1, r1)) - (v0 + wp.cross(w0, r0))
        g_d = (u_v - u * wp.dot(u, u_v)) / n
        g_r1 = g_d + wp.cross(u, w1)
        g_r0 = -g_d + wp.cross(w0, u)
        wp.atomic_add(gP, b, b1, g_d)
        wp.atomic_add(gR, b, b1, _wp_outer(g_r1, sp1))
        wp.atomic_add(gP, b, b0, -g_d)
        wp.atomic_add(gR, b, b0, _wp_outer(g_r0, sp0))

    t0_i = m_tri_adr[m]
    t1_i = m_tri_adr[m + 1]
    for k in range(t0_i, t1_i):
        s0 = tri_s0[k]
        g = tri_g[k]
        s1 = tri_s1[k]
        ss = tri_side[k]
        b0 = site_body[s0]
        bg = geom_body[g]
        b1 = site_body[s1]
        bs = site_body[ss]
        sp0 = site_pos[s0]
        sp1 = site_pos[s1]
        r0 = R[b, b0] * sp0
        r1 = R[b, b1] * sp1
        x0 = P[b, b0] + r0
        x1 = P[b, b1] + r1
        sd = P[b, bs] + R[b, bs] * site_pos[ss]
        gp = P[b, bg]
        gpos = gp + R[b, bg] * geom_pos[g]
        gR_m = R[b, bg] * geom_R[g]
        wl, tp0, tp1 = _wp_wrap_cyl_outside(x0, x1, gpos, gR_m, sd, tri_has_side[k], geom_radius[g])
        v0 = wp.vec3(0.0, 0.0, 0.0)
        w0 = wp.vec3(0.0, 0.0, 0.0)
        v1 = wp.vec3(0.0, 0.0, 0.0)
        w1 = wp.vec3(0.0, 0.0, 0.0)
        vg = wp.vec3(0.0, 0.0, 0.0)
        wg = wp.vec3(0.0, 0.0, 0.0)
        if wl >= 0.0:
            da = tp0 - x0
            db = x1 - tp1
            na = _wp_norm3(da)
            nb_l = _wp_norm3(db)
            ua = da / na
            ub = db / nb_l
            rg0 = tp0 - gp
            rg1 = tp1 - gp
            t0w = wp.cross(ua, r0)
            t1w = wp.cross(r1, ub)
            ug = ua - ub
            tg = wp.cross(rg0, ua) - wp.cross(rg1, ub)
            for ji in range(j0, j1):
                j = m_jnt_idx[ji]
                gv = G[b, m, j]
                v0 = v0 + Jv[b, b0, j] * gv
                w0 = w0 + Jw[b, b0, j] * gv
                v1 = v1 + Jv[b, b1, j] * gv
                w1 = w1 + Jw[b, b1, j] * gv
                vg = vg + Jv[b, bg, j] * gv
                wg = wg + Jw[b, bg, j] * gv
                wp.atomic_add(gJv, b, b0, j, -ua * gv)
                wp.atomic_add(gJw, b, b0, j, t0w * gv)
                wp.atomic_add(gJv, b, b1, j, ub * gv)
                wp.atomic_add(gJw, b, b1, j, t1w * gv)
                wp.atomic_add(gJv, b, bg, j, ug * gv)
                wp.atomic_add(gJw, b, bg, j, tg * gv)
            va_rel = (vg + wp.cross(wg, rg0)) - (v0 + wp.cross(w0, r0))
            vb_rel = (v1 + wp.cross(w1, r1)) - (vg + wp.cross(wg, rg1))
            g_da = (va_rel - ua * wp.dot(ua, va_rel)) / na
            g_db = (vb_rel - ub * wp.dot(ub, vb_rel)) / nb_l
            g_t0 = g_da + wp.cross(ua, wg)
            g_t1 = -g_db + wp.cross(wg, ub)
            gx0_w, gx1_w, ggpos_w, ggR_w = _wp_wrap_cyl_outside_bwd(
                x0, x1, gpos, gR_m, sd, tri_has_side[k], geom_radius[g], g_t0, g_t1
            )
            g_x0 = -g_da + gx0_w
            g_x1 = g_db + gx1_w
            g_r0 = g_x0 + wp.cross(w0, ua)
            g_r1 = g_x1 + wp.cross(ub, w1)
            g_gp = ggpos_w - wp.cross(ua, wg) - wp.cross(wg, ub)
            g_Rbg = _wp_outer(ggpos_w, geom_pos[g]) + ggR_w * wp.transpose(geom_R[g])
            wp.atomic_add(gP, b, b0, g_x0)
            wp.atomic_add(gR, b, b0, _wp_outer(g_r0, sp0))
            wp.atomic_add(gP, b, b1, g_x1)
            wp.atomic_add(gR, b, b1, _wp_outer(g_r1, sp1))
            wp.atomic_add(gP, b, bg, g_gp)
            wp.atomic_add(gR, b, bg, g_Rbg)
        else:
            ds = x1 - x0
            ns = _wp_norm3(ds)
            us = ds / ns
            t0w = wp.cross(us, r0)
            t1w = wp.cross(r1, us)
            for ji in range(j0, j1):
                j = m_jnt_idx[ji]
                gv = G[b, m, j]
                v0 = v0 + Jv[b, b0, j] * gv
                w0 = w0 + Jw[b, b0, j] * gv
                v1 = v1 + Jv[b, b1, j] * gv
                w1 = w1 + Jw[b, b1, j] * gv
                wp.atomic_add(gJv, b, b0, j, -us * gv)
                wp.atomic_add(gJw, b, b0, j, t0w * gv)
                wp.atomic_add(gJv, b, b1, j, us * gv)
                wp.atomic_add(gJw, b, b1, j, t1w * gv)
            u_v = (v1 + wp.cross(w1, r1)) - (v0 + wp.cross(w0, r0))
            g_d = (u_v - us * wp.dot(us, u_v)) / ns
            g_r1 = g_d + wp.cross(us, w1)
            g_r0 = -g_d + wp.cross(w0, us)
            wp.atomic_add(gP, b, b1, g_d)
            wp.atomic_add(gR, b, b1, _wp_outer(g_r1, sp1))
            wp.atomic_add(gP, b, b0, -g_d)
            wp.atomic_add(gR, b, b0, _wp_outer(g_r0, sp0))


@wp.kernel
def _fk_body_jac_bwd_col_kernel(
    q: wp.array2d[float],
    R: wp.array2d[wp.mat33],
    Jw_work: wp.array3d[wp.vec3],
    gJv: wp.array3d[wp.vec3],
    gJw: wp.array3d[wp.vec3],
    nb: int,
    nq: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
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
    gR: wp.array2d[wp.mat33],
    grad_q: wp.array2d[float],
):
    tid = wp.tid()
    b = tid // nq
    j = tid - b * nq
    zmat = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for rev in range(nb - 1):
        i = nb - 1 - rev
        par = parent[i]
        if par < 0:
            continue
        gjv = gJv[b, i, j]
        gjw = gJw[b, i, j]
        gR_j = zmat
        Rp = R[b, par]
        R0 = Rp * off_R[i]
        adr = body_jnt_adr[i]
        num = body_jnt_num[i]
        for rev_k in range(num):
            k = num - 1 - rev_k
            Rk = R0
            for m_idx in range(k):
                jm = adr + m_idx
                qm, _dqm, _ddqm, _sm = _wp_eval_joint_d2(
                    q, b, jm, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                )
                if j_slide[jm] == 0:
                    Rk = Rk * _wp_rodrigues(j_axis[jm], qm)
            jt = adr + k
            qj, dqc, ddqc, src = _wp_eval_joint_d2(
                q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
            )
            axis_l = j_axis[jt]
            axis_w = Rk * axis_l
            delta = axis_w * dqc
            if j_slide[jt] != 0:
                dp = axis_w * qj
                g_dp = wp.cross(gjv, Jw_work[b, i, j])
                gjw = gjw + wp.cross(dp, gjv)
                g_qj = wp.dot(g_dp, axis_w)
                gR_j = gR_j + _wp_outer(g_dp * qj, axis_l)
                dq_add = g_qj * dqc
                if j == src:
                    g_dqc = wp.dot(gjv, axis_w)
                    dq_add = dq_add + g_dqc * ddqc
                    gR_j = gR_j + _wp_outer(gjv * dqc, axis_l)
                if dq_add != 0.0:
                    wp.atomic_add(grad_q, b, src, dq_add)
            elif j_has_pos[jt] == 0:
                Rh = _wp_rodrigues(axis_l, qj)
                g_Rh = wp.transpose(Rk) * gR_j
                g_qj = wp.ddot(g_Rh, _wp_skew(axis_l) * Rh)
                gR_j = gR_j * wp.transpose(Rh)
                dq_add = g_qj * dqc
                if j == src:
                    Jw_work[b, i, j] = Jw_work[b, i, j] - delta
                    g_dqc = wp.dot(gjw, axis_w)
                    dq_add = dq_add + g_dqc * ddqc
                    gR_j = gR_j + _wp_outer(gjw * dqc, axis_l)
                if dq_add != 0.0:
                    wp.atomic_add(grad_q, b, src, dq_add)
            else:
                jp = j_pos[jt]
                off0 = Rk * jp
                Rh = _wp_rodrigues(axis_l, qj)
                R1 = Rk * Rh
                off1 = R1 * jp
                g_off1 = wp.cross(Jw_work[b, i, j], gjv)
                gjw = gjw - wp.cross(off1, gjv)
                gR1 = gR_j + _wp_outer(g_off1, jp)
                g_Rh = wp.transpose(Rk) * gR1
                g_qj = wp.ddot(g_Rh, _wp_skew(axis_l) * Rh)
                gR_j = gR1 * wp.transpose(Rh)
                dq_add = g_qj * dqc
                if j == src:
                    g_dqc = wp.dot(gjw, axis_w)
                    dq_add = dq_add + g_dqc * ddqc
                    Jw_work[b, i, j] = Jw_work[b, i, j] - delta
                    gR_j = gR_j + _wp_outer(gjw * dqc, axis_l)
                g_off0 = wp.cross(gjv, Jw_work[b, i, j])
                gjw = gjw + wp.cross(off0, gjv)
                gR_j = gR_j + _wp_outer(g_off0, jp)
                if dq_add != 0.0:
                    wp.atomic_add(grad_q, b, src, dq_add)
        off_w = Rp * off_p[i]
        g_off_w = wp.cross(gjv, Jw_work[b, par, j])
        gJv[b, par, j] = gJv[b, par, j] + gjv
        gJw[b, par, j] = gJw[b, par, j] + gjw + wp.cross(off_w, gjv)
        gR_par_j = gR_j * wp.transpose(off_R[i]) + _wp_outer(g_off_w, off_p[i])
        wp.atomic_add(gR, b, par, gR_par_j)


@wp.kernel
def _fk_poses_bwd_kernel(
    q: wp.array2d[float],
    R: wp.array2d[wp.mat33],
    gP: wp.array2d[wp.vec3],
    gR: wp.array2d[wp.mat33],
    nb: int,
    parent: wp.array[int],
    off_p: wp.array[wp.vec3],
    off_R: wp.array[wp.mat33],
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
    grad_q: wp.array2d[float],
):
    b = wp.tid()
    for rev in range(nb - 1):
        i = nb - 1 - rev
        par = parent[i]
        if par < 0:
            continue
        gp_i = gP[b, i]
        gR_i = gR[b, i]
        Rp = R[b, par]
        R0 = Rp * off_R[i]
        adr = body_jnt_adr[i]
        num = body_jnt_num[i]
        for rev_k in range(num):
            k = num - 1 - rev_k
            Rk = R0
            for m_idx in range(k):
                jm = adr + m_idx
                qm, _dqm, _ddqm, _sm = _wp_eval_joint_d2(
                    q, b, jm, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
                )
                if j_slide[jm] == 0:
                    Rk = Rk * _wp_rodrigues(j_axis[jm], qm)
            jt = adr + k
            qj, dqc, _ddqc, src = _wp_eval_joint_d2(
                q, b, jt, j_is_coupled, j_src_col, j_q0, c_src, c_coef, c_q0, c_src_q0
            )
            axis_l = j_axis[jt]
            axis_w = Rk * axis_l
            if j_slide[jt] != 0:
                g_qj = wp.dot(gp_i, axis_w)
                gR_i = gR_i + _wp_outer(gp_i * qj, axis_l)
            elif j_has_pos[jt] == 0:
                Rh = _wp_rodrigues(axis_l, qj)
                g_Rh = wp.transpose(Rk) * gR_i
                g_qj = wp.ddot(g_Rh, _wp_skew(axis_l) * Rh)
                gR_i = gR_i * wp.transpose(Rh)
            else:
                jp = j_pos[jt]
                Rh = _wp_rodrigues(axis_l, qj)
                gR1 = gR_i + _wp_outer(-gp_i, jp)
                g_Rh = wp.transpose(Rk) * gR1
                g_qj = wp.ddot(g_Rh, _wp_skew(axis_l) * Rh)
                gR_i = gR1 * wp.transpose(Rh) + _wp_outer(gp_i, jp)
            grad_q[b, src] = grad_q[b, src] + g_qj * dqc
        gP[b, par] = gP[b, par] + gp_i
        gR[b, par] = gR[b, par] + gR_i * wp.transpose(off_R[i]) + _wp_outer(gp_i, off_p[i])


@torch.library.custom_op("shoemimic::muscle_lma_fwd", mutates_args=())
def _muscle_lma_fwd_op(
    q: torch.Tensor, qd: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor, R_off_T: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
    site_body: torch.Tensor, site_pos: torch.Tensor,
    geom_body: torch.Tensor, geom_pos: torch.Tensor, geom_R: torch.Tensor, geom_radius: torch.Tensor,
    m_pair_adr: torch.Tensor, pair_s0: torch.Tensor, pair_s1: torch.Tensor,
    m_tri_adr: torch.Tensor, tri_s0: torch.Tensor, tri_g: torch.Tensor, tri_s1: torch.Tensor,
    tri_side: torch.Tensor, tri_has_side: torch.Tensor,
    m_jnt_adr: torch.Tensor, m_jnt_idx: torch.Tensor,
    num_muscles: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_c, qd_c = q.float().contiguous(), qd.float().contiguous()
    B, nq = q_c.shape
    nb = parent.shape[0]
    P = q_c.new_empty((B, nb, 3))
    Rb = q_c.new_empty((B, nb, 3, 3))
    Jv = q_c.new_empty((B, nb, nq, 3))
    Jw = q_c.new_empty((B, nb, nq, 3))
    L = q_c.new_empty((B, num_muscles))
    Ld = q_c.new_empty((B, num_muscles))
    JL = q_c.new_zeros((B, num_muscles, nq))
    dev = wp.device_from_torch(q_c.device)
    st = _warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _fk_bodies_kernel, dim=B, block_dim=32,
        inputs=[
            wf(q_c, wp.float32), nb, wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33), wf(R_off_T, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(P, wp.vec3), wf(Rb, wp.mat33),
        ],
        stream=st, device=dev,
    )
    wp.launch(
        _fk_body_jac_col_fwd_kernel, dim=B * nq, block_dim=64,
        inputs=[
            wf(q_c, wp.float32), wf(P, wp.vec3), wf(Rb, wp.mat33), nb, nq,
            wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(Jv, wp.vec3), wf(Jw, wp.vec3),
        ],
        stream=st, device=dev,
    )
    wp.launch(
        _muscle_lma_fwd_cyl_kernel, dim=B * num_muscles,
        inputs=[
            wf(P, wp.vec3), wf(Rb, wp.mat33), wf(Jv, wp.vec3), wf(Jw, wp.vec3), wf(qd_c, wp.float32),
            num_muscles,
            wf(site_body, wp.int32), wf(site_pos, wp.vec3),
            wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
            wf(m_pair_adr, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
            wf(m_tri_adr, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
            wf(tri_side, wp.int32), wf(tri_has_side, wp.int32),
            wf(m_jnt_adr, wp.int32), wf(m_jnt_idx, wp.int32),
            wf(L, wp.float32), wf(Ld, wp.float32), wf(JL, wp.float32),
        ],
        stream=st, device=dev,
    )
    return L, Ld, JL, P, Rb, Jv, Jw


@_muscle_lma_fwd_op.register_fake
def _(q, qd, parent, off_p, off_R, R_off_T, body_jnt_adr, body_jnt_num, j_slide, j_axis, j_pos, j_has_pos,
      j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0, site_body, site_pos,
      geom_body, geom_pos, geom_R, geom_radius, m_pair_adr, pair_s0, pair_s1,
      m_tri_adr, tri_s0, tri_g, tri_s1, tri_side, tri_has_side, m_jnt_adr, m_jnt_idx, num_muscles):
    B, nq = q.shape
    nb = parent.shape[0]
    return (
        q.new_empty((B, num_muscles), dtype=torch.float32),
        q.new_empty((B, num_muscles), dtype=torch.float32),
        q.new_empty((B, num_muscles, nq), dtype=torch.float32),
        q.new_empty((B, nb, 3), dtype=torch.float32),
        q.new_empty((B, nb, 3, 3), dtype=torch.float32),
        q.new_empty((B, nb, nq, 3), dtype=torch.float32),
        q.new_empty((B, nb, nq, 3), dtype=torch.float32),
    )


@torch.library.custom_op("shoemimic::muscle_lma_bwd", mutates_args=())
def _muscle_lma_bwd_op(
    q: torch.Tensor, P: torch.Tensor, Rb: torch.Tensor, Jv: torch.Tensor, Jw: torch.Tensor, G: torch.Tensor,
    parent: torch.Tensor, off_p: torch.Tensor, off_R: torch.Tensor,
    body_jnt_adr: torch.Tensor, body_jnt_num: torch.Tensor,
    j_slide: torch.Tensor, j_axis: torch.Tensor, j_pos: torch.Tensor, j_has_pos: torch.Tensor,
    j_q0: torch.Tensor, j_is_coupled: torch.Tensor, j_src_col: torch.Tensor,
    c_src: torch.Tensor, c_coef: torch.Tensor, c_q0: torch.Tensor, c_src_q0: torch.Tensor,
    site_body: torch.Tensor, site_pos: torch.Tensor,
    geom_body: torch.Tensor, geom_pos: torch.Tensor, geom_R: torch.Tensor, geom_radius: torch.Tensor,
    m_pair_adr: torch.Tensor, pair_s0: torch.Tensor, pair_s1: torch.Tensor,
    m_tri_adr: torch.Tensor, tri_s0: torch.Tensor, tri_g: torch.Tensor, tri_s1: torch.Tensor,
    tri_side: torch.Tensor, tri_has_side: torch.Tensor,
    m_jnt_adr: torch.Tensor, m_jnt_idx: torch.Tensor,
) -> torch.Tensor:
    q_c = q.float().contiguous()
    P_c, R_c = P.float().contiguous(), Rb.float().contiguous()
    Jv_c, Jw_c = Jv.float().contiguous(), Jw.float().contiguous()
    Jw_work = Jw_c.clone()
    G_c = G.float().contiguous()
    B, nq = q_c.shape
    M = G_c.shape[1]
    nb = parent.shape[0]
    gP = q_c.new_zeros((B, nb, 3))
    gR = q_c.new_zeros((B, nb, 3, 3))
    gJv = q_c.new_zeros((B, nb, nq, 3))
    gJw = q_c.new_zeros((B, nb, nq, 3))
    grad_q = q_c.new_zeros((B, nq))
    dev = wp.device_from_torch(q_c.device)
    st = _warp_stream(dev, q_c.device)
    wf = lambda t, dt: wp.from_torch(t, dtype=dt, requires_grad=False)
    wp.launch(
        _muscle_lma_bwd_wrenches_cyl_kernel, dim=B * M,
        inputs=[
            wf(P_c, wp.vec3), wf(R_c, wp.mat33), wf(Jv_c, wp.vec3), wf(Jw_c, wp.vec3), wf(G_c, wp.float32),
            M,
            wf(site_body, wp.int32), wf(site_pos, wp.vec3),
            wf(geom_body, wp.int32), wf(geom_pos, wp.vec3), wf(geom_R, wp.mat33), wf(geom_radius, wp.float32),
            wf(m_pair_adr, wp.int32), wf(pair_s0, wp.int32), wf(pair_s1, wp.int32),
            wf(m_tri_adr, wp.int32), wf(tri_s0, wp.int32), wf(tri_g, wp.int32), wf(tri_s1, wp.int32),
            wf(tri_side, wp.int32), wf(tri_has_side, wp.int32),
            wf(m_jnt_adr, wp.int32), wf(m_jnt_idx, wp.int32),
            wf(gP, wp.vec3), wf(gR, wp.mat33), wf(gJv, wp.vec3), wf(gJw, wp.vec3),
        ],
        stream=st, device=dev,
    )
    wp.launch(
        _fk_body_jac_bwd_col_kernel, dim=B * nq, block_dim=64,
        inputs=[
            wf(q_c, wp.float32), wf(R_c, wp.mat33), wf(Jw_work, wp.vec3),
            wf(gJv, wp.vec3), wf(gJw, wp.vec3),
            nb, nq,
            wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(gR, wp.mat33), wf(grad_q, wp.float32),
        ],
        stream=st, device=dev,
    )
    wp.launch(
        _fk_poses_bwd_kernel, dim=B, block_dim=32,
        inputs=[
            wf(q_c, wp.float32), wf(R_c, wp.mat33), wf(gP, wp.vec3), wf(gR, wp.mat33), nb,
            wf(parent, wp.int32), wf(off_p, wp.vec3), wf(off_R, wp.mat33),
            wf(body_jnt_adr, wp.int32), wf(body_jnt_num, wp.int32),
            wf(j_slide, wp.int32), wf(j_axis, wp.vec3), wf(j_pos, wp.vec3), wf(j_has_pos, wp.int32),
            wf(j_q0, wp.float32), wf(j_is_coupled, wp.int32), wf(j_src_col, wp.int32),
            wf(c_src, wp.int32), wf(c_coef, wp.float32), wf(c_q0, wp.float32), wf(c_src_q0, wp.float32),
            wf(grad_q, wp.float32),
        ],
        stream=st, device=dev,
    )
    return grad_q


@_muscle_lma_bwd_op.register_fake
def _(q, P, Rb, Jv, Jw, G, parent, off_p, off_R, body_jnt_adr, body_jnt_num, j_slide, j_axis, j_pos, j_has_pos,
      j_q0, j_is_coupled, j_src_col, c_src, c_coef, c_q0, c_src_q0, site_body, site_pos,
      geom_body, geom_pos, geom_R, geom_radius, m_pair_adr, pair_s0, pair_s1,
      m_tri_adr, tri_s0, tri_g, tri_s1, tri_side, tri_has_side, m_jnt_adr, m_jnt_idx):
    return q.new_empty(q.shape, dtype=torch.float32)


def _muscle_lma_setup_context(ctx, inputs, output):
    q, qd = inputs[0], inputs[1]
    _, _, JL, P, Rb, Jv, Jw = output
    # Skip R_off_T (inputs[5]) and trailing num_muscles (inputs[-1]).
    ctx.save_for_backward(q, qd, JL, P, Rb, Jv, Jw, inputs[2], inputs[3], inputs[4], *inputs[6:-1])


def _muscle_lma_autograd(ctx, gL, gLd, gJL, _gP, _gR, _gJv, _gJw):
    s = ctx.saved_tensors
    q, qd, JL, P, Rb, Jv, Jw = s[:7]
    grad_qd = torch.einsum("bm,bmj->bj", gLd, JL) if gLd is not None else None
    grad_q_L = torch.einsum("bm,bmj->bj", gL, JL) if gL is not None else None
    G = None
    if gJL is not None and gLd is not None:
        G = gJL + gLd.unsqueeze(-1) * qd.unsqueeze(-2)
    elif gJL is not None:
        G = gJL
    elif gLd is not None:
        G = gLd.unsqueeze(-1) * qd.unsqueeze(-2)
    grad_q_jl = _muscle_lma_bwd_op(q, P, Rb, Jv, Jw, G, *s[7:]) if G is not None else None
    if grad_q_L is not None and grad_q_jl is not None:
        grad_q = grad_q_L + grad_q_jl
    else:
        grad_q = grad_q_L if grad_q_L is not None else grad_q_jl
    return (grad_q, grad_qd) + (None,) * 35


_muscle_lma_fwd_op.register_autograd(_muscle_lma_autograd, setup_context=_muscle_lma_setup_context)


def _sqrt(x: torch.Tensor) -> torch.Tensor:
    """sqrt with a finite gradient where x <= 0 (unselected torch.where branches would otherwise give NaN)."""
    return x.clamp(min=1e-30).sqrt()


def _norm(x: torch.Tensor) -> torch.Tensor:
    return _sqrt((x * x).sum(-1))


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / _norm(x).unsqueeze(-1)


def _dot2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _intersect(p1, p2, p3, p4) -> torch.Tensor:
    """Whether the 2D segments p1-p2 and p3-p4 intersect (util_misc.is_intersect)."""
    det = (p4[..., 1] - p3[..., 1]) * (p2[..., 0] - p1[..., 0]) - (p4[..., 0] - p3[..., 0]) * (p2[..., 1] - p1[..., 1])
    ok = det.abs() >= MINVAL
    det = torch.where(ok, det, torch.ones_like(det))
    a = ((p4[..., 0] - p3[..., 0]) * (p1[..., 1] - p3[..., 1]) - (p4[..., 1] - p3[..., 1]) * (p1[..., 0] - p3[..., 0])) / det
    b = ((p2[..., 0] - p1[..., 0]) * (p1[..., 1] - p3[..., 1]) - (p2[..., 1] - p1[..., 1]) * (p1[..., 0] - p3[..., 0])) / det
    return ok & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)


def wrap_circle(e0: torch.Tensor, e1: torch.Tensor, side: torch.Tensor, has_side: torch.Tensor, r: torch.Tensor):
    """2D circle wrap of the segment e0-e1 around a circle of radius r at the origin (util_misc.wrap_circle).
    Returns (wrap length or -1, tangent point 0, tangent point 1)."""
    sq0, sq1, sqr = _dot2(e0, e0), _dot2(e1, e1), r * r
    dif = e1 - e0
    dd = _dot2(dif, dif)
    a = (-_dot2(dif, e0) / dd.clamp(min=MINVAL)).clamp(0.0, 1.0)
    near = a.unsqueeze(-1) * dif + e0
    nowrap = (sq0 < sqr) | (sq1 < sqr) | (r < MINVAL) | (dd < MINVAL)
    nowrap |= (_dot2(near, near) > sqr) & (~has_side | (_dot2(side, near) >= 0))
    s0, s1 = _sqrt(sq0 - sqr), _sqrt(sq1 - sqr)
    q0, q1 = sq0.clamp(min=MINVAL), sq1.clamp(min=MINVAL)

    def sol(sg):
        t0 = torch.stack(((e0[..., 0] * sqr + sg * r * e0[..., 1] * s0) / q0, (e0[..., 1] * sqr - sg * r * e0[..., 0] * s0) / q0), -1)
        t1 = torch.stack(((e1[..., 0] * sqr - sg * r * e1[..., 1] * s1) / q1, (e1[..., 1] * sqr + sg * r * e1[..., 0] * s1) / q1), -1)
        return t0, t1

    t00, t01 = sol(1.0)
    t10, t11 = sol(-1.0)
    good0 = torch.where(has_side, _dot2(_unit(t00 + t01), side), -_dot2(t00 - t01, t00 - t01))
    good1 = torch.where(has_side, _dot2(_unit(t10 + t11), side), -_dot2(t10 - t11, t10 - t11))
    good0 = torch.where(_intersect(e0, t00, e1, t01), torch.full_like(good0, -10000.0), good0)
    good1 = torch.where(_intersect(e0, t10, e1, t11), torch.full_like(good1, -10000.0), good1)
    first = good0 > good1
    p0 = torch.where(first.unsqueeze(-1), t00, t10)
    p1 = torch.where(first.unsqueeze(-1), t01, t11)
    nowrap |= _intersect(e0, p0, e1, p1)
    # length along the circle (util_misc.length_circle)
    ang = torch.acos(_dot2(_unit(p0), _unit(p1)).clamp(-1 + 1e-7, 1 - 1e-7))
    cross = p0[..., 1] * p1[..., 0] - p0[..., 0] * p1[..., 1]
    flip = ((cross > 0) & ~first) | ((cross < 0) & first)
    ang = torch.where(flip, 2 * math.pi - ang, ang)
    return torch.where(nowrap, -torch.ones_like(ang), r * ang), p0, p1


@torch.no_grad()
def wrap_inside(e0: torch.Tensor, e1: torch.Tensor, r: torch.Tensor, maxiter: int = 20, zinit: float = 1.0 - 1e-7,
                tol: float = 1e-6):  # fmt: skip
    """2D inside wrap (util_misc.wrap_inside): the single tangent point, without gradient. Returns
    (0 if wrapped else -1, point)."""
    len0, len1 = _norm(e0), _norm(e1)
    dif = e1 - e0
    dd = _dot2(dif, dif)
    nowrap = (len0 <= r) | (len1 <= r) | (r < MINVAL) | (len0 < MINVAL) | (len1 < MINVAL)
    a = -_dot2(dif, e0) / dd.clamp(min=MINVAL)
    seg = (dd > MINVAL) & (a > 0) & (a < 1)
    nowrap |= seg & (_norm(e0 + a.unsqueeze(-1) * dif) <= r)
    pnt = _unit(0.5 * (e0 + e1)) * r.unsqueeze(-1)  # default on numerical failure
    A, B = r / len0.clamp(min=MINVAL), r / len1.clamp(min=MINVAL)
    cosG = (len0 * len0 + len1 * len1 - dd) / (2 * len0 * len1).clamp(min=MINVAL)
    nowrap |= cosG < -1 + MINVAL
    done = cosG > 1 - MINVAL  # wrap at the default point
    G = torch.acos(cosG.clamp(-1, 1))

    def fun(z):
        return torch.asin((A * z).clamp(-1, 1)) + torch.asin((B * z).clamp(-1, 1)) - 2 * torch.asin(z.clamp(-1, 1)) + G

    z = torch.full_like(A, zinit)
    f = fun(z)
    done |= f > 0
    for _ in range(maxiter):
        run = ~done & (f.abs() > tol)
        sz = z * z
        df = (A / (1 - sz * A * A).clamp(min=0).sqrt().clamp(min=MINVAL) + B / (1 - sz * B * B).clamp(min=0).sqrt().clamp(min=MINVAL)
              - 2 / (1 - sz).clamp(min=0).sqrt().clamp(min=MINVAL))  # fmt: skip
        bad = run & (df > -MINVAL)
        z1 = z - f / torch.where(df.abs() < MINVAL, torch.full_like(df, -MINVAL), df)
        bad |= run & (z1 > z)
        f1 = fun(z1)
        bad |= run & ~bad & (f1 > tol)
        done |= bad
        ok = run & ~bad
        z, f = torch.where(ok, z1, z), torch.where(ok, f1, f)
    # not converged within maxiter: default point
    done |= ~done & (f.abs() > tol)
    pos = e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0] > 0
    vec = _unit(torch.where(pos.unsqueeze(-1), e0, e1))
    ang = torch.asin(z.clamp(-1, 1)) - torch.asin((torch.where(pos, A, B) * z).clamp(-1, 1))
    c, s = torch.cos(ang), torch.sin(ang)
    rot = r.unsqueeze(-1) * torch.stack((c * vec[..., 0] - s * vec[..., 1], s * vec[..., 0] + c * vec[..., 1]), -1)
    pnt = torch.where(done.unsqueeze(-1), pnt, rot)
    return torch.where(nowrap, -torch.ones_like(len0), torch.zeros_like(len0)), pnt


def muscle_gain_length(L: torch.Tensor, lmin: torch.Tensor, lmax: torch.Tensor) -> torch.Tensor:
    a, b = 0.5 * (lmin + 1), 0.5 * (1 + lmax)
    x1 = (L - lmin) / (a - lmin).clamp(min=MINVAL)
    x2 = (1 - L) / (1 - a).clamp(min=MINVAL)
    x3 = (L - 1) / (b - 1).clamp(min=MINVAL)
    x4 = (lmax - L) / (lmax - b).clamp(min=MINVAL)
    out = torch.where(L <= a, 0.5 * x1 * x1, torch.where(L <= 1, 1 - 0.5 * x2 * x2, torch.where(L <= b, 1 - 0.5 * x3 * x3, 0.5 * x4 * x4)))
    return torch.where((L < lmin) | (L > lmax), torch.zeros_like(L), out)


class MuscleGeometry:
    """Muscle length, velocity and force of every muscle (actuator order) from (q, qd, act)."""

    def __init__(self, m: mujoco.MjModel, device: str, dtype: torch.dtype = torch.float32):
        assert (m.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON).all() and (m.actuator_gear[:, 0] == 1).all()
        assert not m.actuator_forcelimited.any() and (m.actuator_gainprm[:, 2] > 0).all() and (m.actuator_biasprm[:, 2] > 0).all()
        S, SPH, CYL = mujoco.mjtWrap.mjWRAP_SITE, mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER
        pairs, triples, sites, geoms = [], [], {}, {}
        for col in range(m.nu):
            t = int(m.actuator_trnid[col, 0])
            adr, num = int(m.tendon_adr[t]), int(m.tendon_num[t])
            typ, obj = m.wrap_type[adr : adr + num], m.wrap_objid[adr : adr + num]
            assert typ[0] == S and typ[-1] == S and not ((typ != S) & (typ != SPH) & (typ != CYL)).any(), m.tendon(t).name
            for j in range(num - 1):
                if typ[j] == S and typ[j + 1] == S:
                    pairs.append((col, sites.setdefault(int(obj[j]), len(sites)), sites.setdefault(int(obj[j + 1]), len(sites))))
                elif typ[j + 1] != S:  # site-geom-site
                    side = round(float(m.wrap_prm[adr + j + 1]))
                    triples.append((col, sites.setdefault(int(obj[j]), len(sites)), geoms.setdefault(int(obj[j + 1]), len(geoms)),
                                    sites.setdefault(int(obj[j + 2]), len(sites)), -1 if side < 0 else sites.setdefault(side, len(sites)),
                                    typ[j + 1] == CYL))  # fmt: skip
        site_ids, geom_ids = list(sites), list(geoms)
        bodies = sorted({int(m.site_bodyid[s]) for s in site_ids} | {int(m.geom_bodyid[g]) for g in geom_ids})
        self.kin = SkeletonKinematics([m.body(b).name for b in bodies], device, m, dtype)
        col = {b: i for i, b in enumerate(bodies)}
        t = lambda x, **kw: torch.tensor(np.asarray(x), device=device, **kw)  # noqa: E731
        self.site_body = t([col[int(m.site_bodyid[s])] for s in site_ids])
        self.site_pos = t(m.site_pos[site_ids], dtype=dtype)
        self.geom_body = t([col[int(m.geom_bodyid[g])] for g in geom_ids])
        self.geom_pos = t(m.geom_pos[geom_ids], dtype=dtype)
        gR = np.zeros((len(geom_ids), 9))
        for i, g in enumerate(geom_ids):
            mujoco.mju_quat2Mat(gR[i], m.geom_quat[g])
        self.geom_R = t(gR.reshape(-1, 3, 3), dtype=dtype)
        self.geom_radius = t(m.geom_size[geom_ids, 0], dtype=dtype)
        p = np.array(pairs, dtype=np.int64).reshape(-1, 3)
        self.pair_col, self.pair_s0, self.pair_s1 = t(p[:, 0]), t(p[:, 1]), t(p[:, 2])
        tr = np.array([x[:5] for x in triples], dtype=np.int64)
        self.tri_col, self.tri_s0, self.tri_g, self.tri_s1, side = (t(tr[:, i]) for i in range(5))
        self.tri_has_side = side >= 0
        self.tri_side = side.clamp(min=0)
        self.tri_cyl = t([x[5] for x in triples])
        self.num_bodies = len(bodies)
        self.num_muscles = m.nu
        self._wrench_mb = torch.cat((
            self.pair_col * self.num_bodies + self.site_body[self.pair_s1],
            self.pair_col * self.num_bodies + self.site_body[self.pair_s0],
            self.tri_col * self.num_bodies + self.site_body[self.tri_s0],
            self.tri_col * self.num_bodies + self.site_body[self.tri_s1],
            self.tri_col * self.num_bodies + self.geom_body[self.tri_g],
        ))
        # muscle curves: gainprm = (range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax)
        g = m.actuator_gainprm
        self.range0, self.range1, self.F0 = t(g[:, 0], dtype=dtype), t(g[:, 1], dtype=dtype), t(g[:, 2], dtype=dtype)
        self.lmin, self.lmax, self.vmax = t(g[:, 4], dtype=dtype), t(g[:, 5], dtype=dtype), t(g[:, 6], dtype=dtype)
        self.fvmax = t(g[:, 8], dtype=dtype)
        # the passive force reads biasprm (same layout), which MyoFullBody's supraspinatus sets apart from gainprm
        b = m.actuator_biasprm
        self.b_range0, self.b_range1, self.b_F0 = t(b[:, 0], dtype=dtype), t(b[:, 1], dtype=dtype), t(b[:, 2], dtype=dtype)
        self.b_lmax, self.b_fpmax = t(b[:, 5], dtype=dtype), t(b[:, 7], dtype=dtype)
        self.lr0, self.lr1 = t(m.actuator_lengthrange[:, 0], dtype=dtype), t(m.actuator_lengthrange[:, 1], dtype=dtype)
        self._all_cyl = bool(self.tri_cyl.all().item()) if len(triples) > 0 else False
        if len(triples) > 0:
            same_body = self.tri_has_side & (self.site_body[self.tri_side] == self.geom_body[self.tri_g])
            if bool(same_body.any().item()):
                d_side = self.site_pos[self.tri_side] - self.geom_pos[self.tri_g]
                never_inside_same = d_side.norm(dim=-1) >= self.geom_radius[self.tri_g]
            else:
                never_inside_same = torch.zeros_like(same_body)
            self._can_wrap_inside = bool((self.tri_has_side & ~(same_body & never_inside_same)).any().item())
        else:
            self._can_wrap_inside = False
        self._wp_args = self._build_warp_args(device, dtype) if str(device).startswith("cuda") and dtype == torch.float32 else None
        self._wp_lma_args = self._build_warp_lma_args(device) if (self._wp_args is not None and self._all_cyl and not self._can_wrap_inside) else None

    def _build_warp_lma_args(self, device: str) -> tuple:
        wa = self._wp_args
        assert wa is not None
        k = self.kin
        M = self.num_muscles
        active = [set() for _ in range(M)]
        def add_b(mc: int, b_tr: int):
            active[mc].update(k._body_cols[k.tracked_idx[b_tr]])
        p_col = self.pair_col.detach().cpu().numpy()
        p_s0 = self.pair_s0.detach().cpu().numpy()
        p_s1 = self.pair_s1.detach().cpu().numpy()
        sb = self.site_body.detach().cpu().numpy()
        gb = self.geom_body.detach().cpu().numpy()
        for i in range(len(p_col)):
            mc = int(p_col[i])
            add_b(mc, int(sb[p_s0[i]]))
            add_b(mc, int(sb[p_s1[i]]))
        t_col = self.tri_col.detach().cpu().numpy()
        t_s0 = self.tri_s0.detach().cpu().numpy()
        t_s1 = self.tri_s1.detach().cpu().numpy()
        t_g = self.tri_g.detach().cpu().numpy()
        t_ss = self.tri_side.detach().cpu().numpy()
        t_hs = self.tri_has_side.detach().cpu().numpy()
        for i in range(len(t_col)):
            mc = int(t_col[i])
            add_b(mc, int(sb[t_s0[i]]))
            add_b(mc, int(sb[t_s1[i]]))
            add_b(mc, int(gb[t_g[i]]))
            if bool(t_hs[i]):
                add_b(mc, int(sb[t_ss[i]]))
        m_jnt_adr = np.zeros(M + 1, dtype=np.int32)
        jnt_list: list[int] = []
        for mc in range(M):
            cols = sorted(active[mc])
            jnt_list.extend(cols)
            m_jnt_adr[mc + 1] = len(jnt_list)
        if not jnt_list:
            jnt_list = [0]
        i32 = lambda x: torch.tensor(np.asarray(x, dtype=np.int32), dtype=torch.int32, device=device).contiguous()
        # Reuse static tensors from _wp_args (keep R_off_T at [3]; skip pair_col [24], tri_col [28], tri_cyl [34], scalars [35:]).
        return (
            wa[0], wa[1], wa[2], wa[3],
            *wa[4:24],
            wa[25], wa[26],
            wa[27], *wa[29:34],
            i32(m_jnt_adr), i32(jnt_list),
            M,
        )

    def _build_warp_args(self, device: str, dtype: torch.dtype) -> tuple:
        k = self.kin
        i32 = lambda x: torch.tensor(np.asarray(x, dtype=np.int32), dtype=torch.int32, device=device).contiguous()
        f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device).contiguous()
        body_jnt_adr, body_jnt_num = [], []
        j_slide, j_axis, j_pos, j_has_pos, j_q0, j_is_coupled, j_src_col = [], [], [], [], [], [], []
        for js in k.joints:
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
        if len(k.c_src) == 0:
            c_src = i32([0])
            c_coef = torch.zeros((1, 5), dtype=torch.float32, device=device)
            c_q0 = torch.zeros((1,), dtype=torch.float32, device=device)
            c_src_q0 = torch.zeros((1,), dtype=torch.float32, device=device)
        else:
            c_src = k.c_src.to(torch.int32).contiguous()
            c_coef = f32(k.c_coef)
            c_q0 = f32(k.c_q0)
            c_src_q0 = f32(k.c_src_q0)
        # Map tracked-body indices into full SkeletonKinematics body indices (0..k.num_bodies-1).
        tracked_map = torch.tensor(k.tracked_idx, dtype=torch.int32, device=device)
        site_body_full = tracked_map[self.site_body].contiguous()
        geom_body_full = tracked_map[self.geom_body].contiguous() if len(self.geom_body) else i32([0])
        geom_pos_f = f32(self.geom_pos) if len(self.geom_pos) else torch.zeros((1, 3), dtype=torch.float32, device=device)
        geom_R_f = f32(self.geom_R) if len(self.geom_R) else torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
        geom_r_f = f32(self.geom_radius) if len(self.geom_radius) else torch.ones((1,), dtype=torch.float32, device=device)
        # Group straight pairs and wrap triples by muscle in CSR format for atomic-free forward.
        M = self.num_muscles
        p_col = self.pair_col.detach().cpu().numpy()
        p_s0 = self.pair_s0.detach().cpu().numpy()
        p_s1 = self.pair_s1.detach().cpu().numpy()
        p_order = np.argsort(p_col, kind="stable")
        p_counts = np.bincount(p_col, minlength=M)
        m_pair_adr = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(p_counts, out=m_pair_adr[1:])
        pair_col_csr = i32(p_col[p_order]) if len(p_order) else i32([0])
        pair_s0_csr = i32(p_s0[p_order]) if len(p_order) else i32([0])
        pair_s1_csr = i32(p_s1[p_order]) if len(p_order) else i32([0])

        t_col = self.tri_col.detach().cpu().numpy()
        t_order = np.argsort(t_col, kind="stable")
        t_counts = np.bincount(t_col, minlength=M)
        m_tri_adr = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(t_counts, out=m_tri_adr[1:])
        if len(t_order):
            tri_col_csr = i32(t_col[t_order])
            tri_s0_csr = i32(self.tri_s0.detach().cpu().numpy()[t_order])
            tri_g_csr = i32(self.tri_g.detach().cpu().numpy()[t_order])
            tri_s1_csr = i32(self.tri_s1.detach().cpu().numpy()[t_order])
            tri_side_csr = i32(self.tri_side.detach().cpu().numpy()[t_order])
            tri_hs_csr = i32(self.tri_has_side.detach().cpu().numpy().astype(np.int32)[t_order])
            tri_cyl_csr = i32(self.tri_cyl.detach().cpu().numpy().astype(np.int32)[t_order])
        else:
            tri_col_csr = tri_s0_csr = tri_g_csr = tri_s1_csr = tri_side_csr = tri_hs_csr = tri_cyl_csr = i32([0])
        R_off_T = k.R_off.T.contiguous().unsqueeze(0).to(torch.float32)
        return (
            i32(k.parent), f32(k.off_p), f32(k.off_R), R_off_T,
            i32(body_jnt_adr), i32(body_jnt_num),
            i32(j_slide), f32(j_axis_arr), f32(j_pos_arr), i32(j_has_pos),
            f32(j_q0), i32(j_is_coupled), i32(j_src_col),
            c_src, c_coef, c_q0, c_src_q0,
            site_body_full, f32(self.site_pos),
            geom_body_full, geom_pos_f, geom_R_f, geom_r_f,
            i32(m_pair_adr), pair_col_csr, pair_s0_csr, pair_s1_csr,
            i32(m_tri_adr), tri_col_csr, tri_s0_csr, tri_g_csr, tri_s1_csr, tri_side_csr, tri_hs_csr, tri_cyl_csr,
            M, len(p_order), len(t_order), bool(self._all_cyl and not self._can_wrap_inside),
        )

    def lengths(self, q: torch.Tensor) -> torch.Tensor:
        """Muscle (= tendon) lengths ``(..., nm)`` from independent joint positions ``(..., nq)``."""
        if self._wp_args is not None and q.is_cuda and q.dtype == torch.float32:
            global _WP_READY
            if not _WP_READY:
                wp.init()
                _WP_READY = True
            lead = q.shape[:-1]
            q_flat = q.reshape(-1, q.shape[-1])
            L, _, _ = _muscle_lengths_fwd_op(q_flat, *self._wp_args)
            return L.reshape(*lead, self.num_muscles)
        return self.length_velocity(q, torch.zeros_like(q))[0]

    def length_velocity(self, q: torch.Tensor, qd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Muscle (= tendon) lengths and velocities, (..., nm) each, from the independent joints (..., nq)."""
        lead = q.shape[:-1]
        z = q.new_zeros(lead + (3,))
        R = self.kin.R_off.expand(lead + (3, 3))  # pelvis body frame = world
        P, Rb, V, W = self.kin.forward(z, R, z, z, q, qd)
        X = P[..., self.site_body, :] + mv3(Rb[..., self.site_body, :, :], self.site_pos)
        # site velocities: link-origin velocity + w x (x - origin)
        Xd = V[..., self.site_body, :] + torch.cross(W[..., self.site_body, :], X - P[..., self.site_body, :], dim=-1)
        L = q.new_zeros(lead + (self.num_muscles,))
        Ld = q.new_zeros(lead + (self.num_muscles,))
        # straight site-site segments
        d = X[..., self.pair_s1, :] - X[..., self.pair_s0, :]
        n = _norm(d)
        u = d / n.unsqueeze(-1)
        L = L.index_add(-1, self.pair_col, n)
        Ld = Ld.index_add(-1, self.pair_col, (u * (Xd[..., self.pair_s1, :] - Xd[..., self.pair_s0, :])).sum(-1))
        # site-geom-site
        gb = self.geom_body[self.tri_g]
        gpos = P[..., gb, :] + mv3(Rb[..., gb, :, :], self.geom_pos[self.tri_g])
        gR = mm3(Rb[..., gb, :, :], self.geom_R[self.tri_g])
        x0, x1, sd = X[..., self.tri_s0, :], X[..., self.tri_s1, :], X[..., self.tri_side, :]
        wl, t0, t1 = self._wrap(x0, x1, gpos, gR, sd)
        wrapped = wl >= 0
        # tangent points move with the geom's body
        gv, gw, gp = V[..., gb, :], W[..., gb, :], P[..., gb, :]
        t0d = gv + torch.cross(gw, t0 - gp, dim=-1)
        t1d = gv + torch.cross(gw, t1 - gp, dim=-1)
        x0d, x1d = Xd[..., self.tri_s0, :], Xd[..., self.tri_s1, :]
        da, db, ds = t0 - x0, x1 - t1, x1 - x0
        na, nb, ns = _norm(da), _norm(db), _norm(ds)
        seg_len = torch.where(wrapped, na + wl + nb, ns)
        rate_w = (da / na.unsqueeze(-1) * (t0d - x0d)).sum(-1) + (db / nb.unsqueeze(-1) * (x1d - t1d)).sum(-1)
        rate_s = (ds / ns.unsqueeze(-1) * (x1d - x0d)).sum(-1)
        L = L.index_add(-1, self.tri_col, seg_len)
        Ld = Ld.index_add(-1, self.tri_col, torch.where(wrapped, rate_w, rate_s))
        return L, Ld

    def _length_moment_arms_torch(self, q: torch.Tensor, qd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = q.shape[:-1]
        P, Rb, Jv, Jw = self.kin.forward_jacobian(q)
        sb = self.site_body
        r_site = mv3(Rb[..., sb, :, :], self.site_pos)
        X = P[..., sb, :] + r_site
        L = q.new_zeros(lead + (self.num_muscles,))
        nb = self.num_bodies
        # Accumulate per-(muscle, body) 6D spatial wrenches using u . (Jv + Jw x r) = u . Jv + (r x u) . Jw,
        # avoiding materializing per-site (..., n_sites, nq, 3) Jacobians.
        W = q.new_zeros(lead + (self.num_muscles * nb, 6))

        d = X[..., self.pair_s1, :] - X[..., self.pair_s0, :]
        n = _norm(d)
        u = d / n.unsqueeze(-1)
        L = L.index_add(-1, self.pair_col, n)
        r0_p, r1_p = r_site[..., self.pair_s0, :], r_site[..., self.pair_s1, :]
        w_p1 = torch.cat((u, torch.cross(r1_p, u, dim=-1)), -1)
        w_p0 = torch.cat((-u, torch.cross(u, r0_p, dim=-1)), -1)

        gb = self.geom_body[self.tri_g]
        gp = P[..., gb, :]
        gpos = gp + mv3(Rb[..., gb, :, :], self.geom_pos[self.tri_g])
        gR = mm3(Rb[..., gb, :, :], self.geom_R[self.tri_g])
        x0, x1, sd = X[..., self.tri_s0, :], X[..., self.tri_s1, :], X[..., self.tri_side, :]
        wl, t0, t1 = self._wrap(x0, x1, gpos, gR, sd)
        wrapped = wl >= 0
        da, db, ds = t0 - x0, x1 - t1, x1 - x0
        na, nb_len, ns = _norm(da), _norm(db), _norm(ds)
        L = L.index_add(-1, self.tri_col, torch.where(wrapped, na + wl + nb_len, ns))
        ua = da / na.unsqueeze(-1)
        ub = db / nb_len.unsqueeze(-1)
        us = ds / ns.unsqueeze(-1)
        w_mask = wrapped.unsqueeze(-1)
        u0 = torch.where(w_mask, ua, us)
        u1 = torch.where(w_mask, ub, us)
        r0_t, r1_t = r_site[..., self.tri_s0, :], r_site[..., self.tri_s1, :]
        w_t0 = torch.cat((-u0, torch.cross(u0, r0_t, dim=-1)), -1)
        w_t1 = torch.cat((u1, torch.cross(r1_t, u1, dim=-1)), -1)
        ug = torch.where(w_mask, ua - ub, 0.0)
        tg = torch.where(w_mask, torch.cross(t0 - gp, ua, dim=-1) - torch.cross(t1 - gp, ub, dim=-1), 0.0)
        w_tg = torch.cat((ug, tg), -1)
        W = W.index_add(-2, self._wrench_mb, torch.cat((w_p1, w_p0, w_t0, w_t1, w_tg), -2))

        J_body = torch.cat((Jv, Jw), dim=-1).transpose(-2, -1).reshape(*lead, nb * 6, self.kin.num_q)
        J_L = torch.matmul(W.reshape(*lead, self.num_muscles, nb * 6), J_body)
        Ld = (J_L * qd.unsqueeze(-2)).sum(-1)
        return L, Ld, J_L

    def length_moment_arms(self, q: torch.Tensor, qd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Muscle lengths ``(..., nm)``, velocities ``(..., nm)``, and length Jacobians ``dL/dq`` ``(..., nm, nq)``."""
        if self._wp_lma_args is not None and q.is_cuda and q.dtype == torch.float32 and qd.dtype == torch.float32:
            global _WP_READY
            if not _WP_READY:
                wp.init()
                _WP_READY = True
            lead = q.shape[:-1]
            nq = q.shape[-1]
            L, Ld, JL, _, _, _, _ = _muscle_lma_fwd_op(q.reshape(-1, nq), qd.reshape(-1, nq), *self._wp_lma_args)
            return L.reshape(*lead, self.num_muscles), Ld.reshape(*lead, self.num_muscles), JL.reshape(*lead, self.num_muscles, nq)
        return self._length_moment_arms_torch(q, qd)

    def _wrap(self, x0, x1, gpos, gR, side):
        """util_misc.wrap for every site-geom-site triple: (wrap length or -1, 3D tangent points in world)."""
        r = self.geom_radius[self.tri_g].expand(x0.shape[:-1])
        gRt = gR.transpose(-1, -2)
        p0, p1, sp = mv3(gRt, x0 - gpos), mv3(gRt, x1 - gpos), mv3(gRt, side - gpos)
        has_side = self.tri_has_side.expand(r.shape)
        if self._all_cyl:
            e0, e1 = p0[..., :2], p1[..., :2]
            s2 = _unit(sp[..., :2]) * r.unsqueeze(-1)
            wl, q0, q1 = wrap_circle(e0, e1, s2, has_side, r)
            if self._can_wrap_inside:
                inside = has_side & (_norm(sp) < r)
                wl_i, ci = wrap_inside(e0, e1, r)
                wl = torch.where(inside, wl_i, wl)
                q0 = torch.where(inside.unsqueeze(-1), ci.detach(), q0)
                q1 = torch.where(inside.unsqueeze(-1), ci.detach(), q1)
            tooclose = (_norm(p0) < MINVAL) | (_norm(p1) < MINVAL)
            wl = torch.where(tooclose, -torch.ones_like(wl), wl)
            L0 = _norm(e0 - q0)
            L1 = _norm(e1 - q1)
            tot = (L0 + wl + L1).clamp(min=MINVAL)
            z0 = p0[..., 2] + (p1[..., 2] - p0[..., 2]) * L0 / tot
            z1 = p0[..., 2] + (p1[..., 2] - p0[..., 2]) * (L0 + wl) / tot
            res0 = torch.cat((q0, z0.unsqueeze(-1)), -1)
            res1 = torch.cat((q1, z1.unsqueeze(-1)), -1)
            wl = torch.where(wl >= 0, _sqrt(wl * wl + (z1 - z0) ** 2), wl)
            return wl, mv3(gR, res0) + gpos, mv3(gR, res1) + gpos

        cyl = self.tri_cyl.expand(r.shape).unsqueeze(-1)
        # 2D frame: sphere - plane of (0, p0, p1); cylinder - local xy
        ax0 = _unit(p0)
        normal = torch.cross(p0, p1, dim=-1)
        par = _norm(normal) < MINVAL
        # (p0, p1) parallel: any normal to p0 (util_misc.wrap's choice)
        i = ax0.abs().argmax(-1, keepdim=True)
        alt = torch.ones_like(ax0).scatter(-1, i, 0.0)
        normal = torch.where(par.unsqueeze(-1), torch.cross(ax0, alt, dim=-1), normal)
        ax1 = _unit(torch.cross(_unit(normal), ax0, dim=-1))
        ex, ey = torch.zeros_like(p0), torch.zeros_like(p0)
        ex[..., 0], ey[..., 1] = 1.0, 1.0
        ax0, ax1 = torch.where(cyl, ex, ax0), torch.where(cyl, ey, ax1)
        e0 = torch.stack(((p0 * ax0).sum(-1), (p0 * ax1).sum(-1)), -1)
        e1 = torch.stack(((p1 * ax0).sum(-1), (p1 * ax1).sum(-1)), -1)
        s2 = _unit(torch.stack(((sp * ax0).sum(-1), (sp * ax1).sum(-1)), -1)) * r.unsqueeze(-1)
        wl, q0, q1 = wrap_circle(e0, e1, s2, has_side, r)
        if self._can_wrap_inside:
            inside = has_side & (_norm(sp) < r)
            wl_i, ci = wrap_inside(e0, e1, r)
            wl = torch.where(inside, wl_i, wl)
            q0 = torch.where(inside.unsqueeze(-1), ci, q0)
            q1 = torch.where(inside.unsqueeze(-1), ci, q1)
        tooclose = (_norm(p0) < MINVAL) | (_norm(p1) < MINVAL)
        wl = torch.where(tooclose, -torch.ones_like(wl), wl)
        res0 = ax0 * q0[..., :1] + ax1 * q0[..., 1:]
        res1 = ax0 * q1[..., :1] + ax1 * q1[..., 1:]
        if self._can_wrap_inside:
            res0 = torch.where(inside.unsqueeze(-1), res0.detach(), res0)
            res1 = torch.where(inside.unsqueeze(-1), res1.detach(), res1)
        # cylinder: heights of the tangent points by arc length, helix length
        L0 = _norm(p0[..., :2] - res0[..., :2])
        L1 = _norm(p1[..., :2] - res1[..., :2])
        tot = (L0 + wl + L1).clamp(min=MINVAL)
        z0 = p0[..., 2] + (p1[..., 2] - p0[..., 2]) * L0 / tot
        z1 = p0[..., 2] + (p1[..., 2] - p0[..., 2]) * (L0 + wl) / tot
        c = cyl.squeeze(-1)
        res0 = torch.cat((res0[..., :2], torch.where(c, z0, res0[..., 2]).unsqueeze(-1)), -1)
        res1 = torch.cat((res1[..., :2], torch.where(c, z1, res1[..., 2]).unsqueeze(-1)), -1)
        wl = torch.where(c & (wl >= 0), _sqrt(wl * wl + (z1 - z0) ** 2), wl)
        w0 = mv3(gR, res0) + gpos
        w1 = mv3(gR, res1) + gpos
        return wl, w0, w1

    def hill_gains(self, L: torch.Tensor, Ld: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positive active force capacity ``F0 * FL * FV`` and passive tendon tension ``b_F0 * b_fpmax * FP``."""
        L0 = (self.lr1 - self.lr0) / (self.range1 - self.range0).clamp(min=MINVAL)
        Ln = self.range0 + (L - self.lr0) / L0.clamp(min=MINVAL)
        Vn = Ld / (L0 * self.vmax).clamp(min=MINVAL)
        FL = muscle_gain_length(Ln, self.lmin, self.lmax)
        y = self.fvmax - 1
        FV = torch.where(Vn <= -1, torch.zeros_like(Vn),
                         torch.where(Vn <= 0, (Vn + 1) ** 2,
                                     torch.where(Vn <= y, self.fvmax - (y - Vn) ** 2 / y.clamp(min=MINVAL), self.fvmax)))  # fmt: skip
        L0b = (self.lr1 - self.lr0) / (self.b_range1 - self.b_range0).clamp(min=MINVAL)
        Lnb = self.b_range0 + (L - self.lr0) / L0b.clamp(min=MINVAL)
        b = 0.5 * (1 + self.b_lmax)
        xb = (Lnb - 1) / (b - 1).clamp(min=MINVAL)
        FP = torch.where(Lnb <= 1, torch.zeros_like(Lnb),
                         torch.where(Lnb <= b, 0.5 * xb * xb, 0.5 + (Lnb - b) / (b - 1).clamp(min=MINVAL)))  # fmt: skip
        return self.F0 * FL * FV, self.b_F0 * self.b_fpmax * FP

    def force(self, L: torch.Tensor, Ld: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Actuator force gain(L, V) act + bias(L) (MuJoCo's muscle_gain on gainprm / muscle_bias on biasprm;
        negative = pulling)."""
        f_act, f_pass = self.hill_gains(L, Ld)
        return -f_act * act - f_pass

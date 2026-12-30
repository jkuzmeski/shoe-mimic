"""Differentiable per-joint impedance layer mapped onto Hill-type muscles (ImpedanceMimic)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp

wp.set_module_options({"fast_math": True})

_WP_IMP_READY = False


def _imp_warp_stream(dev, torch_dev):
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __shared__ float s_Bn[32 * 129];
    __shared__ float s_y[128];
    __shared__ float s_v[32];
    __shared__ float s_vp[128];

    int m = lane;
    int bn_base = b * D * M;
    int tn_base = b * D;
    int bm = b * M + m;

    float bnm[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        float val = (m < M && d < D) ? Bn.data[bn_base + d * M + m] : 0.0f;
        bnm[d] = val;
        if (m < M) {
            s_Bn[d * 129 + m] = val;
        }
    }
    if (m < 32) {
        s_v[m] = (m < D) ? tn.data[tn_base + m] : 0.0f;
    }
    __syncthreads();

    float reg_m = 0.0f;
    float g_m = 0.0f;
    float sum_abs = 0.0f;
    float eta_m = 0.0f;
    float lo_m = 0.0f;
    float hi_m = 1.0f;
    float u_m = 0.0f;
    float y_m = 0.0f;

    if (m < M) {
        reg_m = reg.data[m];
        g_m = g_extra.data[bm];
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            g_m += bnm[d] * s_v[d];
        }
        int j = 0;
        for (; j + 7 < M; j += 8) {
            float h0 = (j + 0 == m) ? reg_m : 0.0f;
            float h1 = (j + 1 == m) ? reg_m : 0.0f;
            float h2 = (j + 2 == m) ? reg_m : 0.0f;
            float h3 = (j + 3 == m) ? reg_m : 0.0f;
            float h4 = (j + 4 == m) ? reg_m : 0.0f;
            float h5 = (j + 5 == m) ? reg_m : 0.0f;
            float h6 = (j + 6 == m) ? reg_m : 0.0f;
            float h7 = (j + 7 == m) ? reg_m : 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                int row = d * 129 + j;
                float a = bnm[d];
                h0 += a * s_Bn[row + 0];
                h1 += a * s_Bn[row + 1];
                h2 += a * s_Bn[row + 2];
                h3 += a * s_Bn[row + 3];
                h4 += a * s_Bn[row + 4];
                h5 += a * s_Bn[row + 5];
                h6 += a * s_Bn[row + 6];
                h7 += a * s_Bn[row + 7];
            }
            sum_abs += fabsf(h0) + fabsf(h1) + fabsf(h2) + fabsf(h3)
                     + fabsf(h4) + fabsf(h5) + fabsf(h6) + fabsf(h7);
        }
        for (; j < M; ++j) {
            float h = (j == m) ? reg_m : 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                h += bnm[d] * s_Bn[d * 129 + j];
            }
            sum_abs += fabsf(h);
        }
        sum_abs_out.data[bm] = sum_abs;
        eta_m = 1.0f / (sum_abs > 1.0e-4f ? sum_abs : 1.0e-4f);
        lo_m = lo.data[bm];
        hi_m = hi.data[bm];
        u_m = u0.data[bm];
        y_m = u_m;
    }
    s_y[m] = (m < M) ? y_m : 0.0f;
    __syncthreads();

    int c = lane >> 5;
    int d_lane = lane & 31;
    int m0 = c * 32;
    int m1 = m0 + 32;
    if (m1 > M) m1 = M;

    float t_f = 1.0f;
    for (int k = 0; k < pgd_iters; ++k) {
        if (d_lane < D) {
            float psum = 0.0f;
            int row = d_lane * 129;
            for (int j = m0; j < m1; ++j) {
                psum += s_Bn[row + j] * s_y[j];
            }
            s_vp[c * 32 + d_lane] = psum;
        }
        __syncthreads();
        if (lane < 32) {
            s_v[lane] = (lane < D) ? (s_vp[lane] + s_vp[32 + lane] + s_vp[64 + lane] + s_vp[96 + lane]) : 0.0f;
        }
        __syncthreads();

        float t_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t_f * t_f));
        float beta_k = (t_f - 1.0f) / t_next;
        if (m < M) {
            float grad_m = reg_m * y_m - g_m;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                grad_m += bnm[d] * s_v[d];
            }
            float z = y_m - eta_m * grad_m;
            float u_next = z > hi_m ? hi_m : (z < lo_m ? lo_m : z);
            y_m = u_next + beta_k * (u_next - u_m);
            u_m = u_next;
            s_y[m] = y_m;
        }
        t_f = t_next;
        __syncthreads();
    }
    if (m < M) {
        u_out.data[bm] = u_m;
    }
#endif
""")
def _fista_block_fwd_native(
    b: int, lane: int, D: int, M: int, pgd_iters: int,
    Bn: wp.array[float], tn: wp.array[float], reg: wp.array[float],
    g_extra: wp.array[float], u0: wp.array[float], lo: wp.array[float], hi: wp.array[float],
    u_out: wp.array[float], sum_abs_out: wp.array[float],
): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __shared__ float s_Bn[32 * 129];
    __shared__ float s_yhist[20 * 128];
    __shared__ float s_beta[20];
    __shared__ float s_vec[128];
    __shared__ float s_v[32];
    __shared__ float s_vp[128];
    __shared__ float s_q[32];
    __shared__ float s_qp[128];

    int m = lane;
    int bn_base = b * D * M;
    int tn_base = b * D;
    int bm = b * M + m;

    float bnm[32];
    float gbn[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        float val = (m < M && d < D) ? Bn.data[bn_base + d * M + m] : 0.0f;
        bnm[d] = val;
        gbn[d] = 0.0f;
        if (m < M) {
            s_Bn[d * 129 + m] = val;
        }
    }
    if (m < 32) {
        s_v[m] = (m < D) ? tn.data[tn_base + m] : 0.0f;
    }
    __syncthreads();

    float reg_m = 0.0f;
    float g_m = 0.0f;
    float sum_abs = 0.0f;
    float eta_m = 0.0f;
    float lo_m = 0.0f;
    float hi_m = 1.0f;
    float u_m = 0.0f;
    float y_m = 0.0f;

    if (m < M) {
        reg_m = reg.data[m];
        g_m = g_extra.data[bm];
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            g_m += bnm[d] * s_v[d];
        }
        sum_abs = sum_abs_in.data[bm];
        eta_m = 1.0f / (sum_abs > 1.0e-4f ? sum_abs : 1.0e-4f);
        lo_m = lo.data[bm];
        hi_m = hi.data[bm];
        u_m = u0.data[bm];
        y_m = u_m;
    }

    int c = lane >> 5;
    int d_lane = lane & 31;
    int m0 = c * 32;
    int m1 = m0 + 32;
    if (m1 > M) m1 = M;

    // Forward replay: store y_k in s_yhist and clamp masks in 2 register bitmasks.
    unsigned int lo_mask = 0u;
    unsigned int hi_mask = 0u;
    float t_f = 1.0f;
    for (int k = 0; k < pgd_iters; ++k) {
        s_yhist[k * 128 + m] = (m < M) ? y_m : 0.0f;
        __syncthreads();
        if (d_lane < D) {
            float psum = 0.0f;
            int row = d_lane * 129;
            int yrow = k * 128;
            for (int j = m0; j < m1; ++j) {
                psum += s_Bn[row + j] * s_yhist[yrow + j];
            }
            s_vp[c * 32 + d_lane] = psum;
        }
        __syncthreads();
        if (lane < 32) {
            s_v[lane] = (lane < D) ? (s_vp[lane] + s_vp[32 + lane] + s_vp[64 + lane] + s_vp[96 + lane]) : 0.0f;
        }
        __syncthreads();

        float t_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t_f * t_f));
        float beta_k = (t_f - 1.0f) / t_next;
        if (lane == 0) {
            s_beta[k] = beta_k;
        }
        if (m < M) {
            float grad_m = reg_m * y_m - g_m;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                grad_m += bnm[d] * s_v[d];
            }
            float z = y_m - eta_m * grad_m;
            float u_next;
            if (z > hi_m) {
                u_next = hi_m;
                hi_mask |= (1u << k);
            } else if (z < lo_m) {
                u_next = lo_m;
                lo_mask |= (1u << k);
            } else {
                u_next = z;
            }
            y_m = u_next + beta_k * (u_next - u_m);
            u_m = u_next;
        }
        t_f = t_next;
        __syncthreads();
    }

    // Reverse mode through k = pgd_iters - 1 .. 0.
    float adj_u = (m < M) ? g_u_out.data[bm] : 0.0f;
    float adj_y = 0.0f;
    float g_eta = 0.0f;
    float g_g = 0.0f;
    float g_reg_m = 0.0f;
    float g_lo_m = 0.0f;
    float g_hi_m = 0.0f;

    for (int k = pgd_iters - 1; k >= 0; --k) {
        float beta_k = s_beta[k];
        float g_z = 0.0f;
        float w_m = 0.0f;
        float next_adj_u = 0.0f;
        if (m < M) {
            float adj_u1 = adj_u + (1.0f + beta_k) * adj_y;
            next_adj_u = -beta_k * adj_y;
            if (hi_mask & (1u << k)) {
                g_hi_m += adj_u1;
                g_z = 0.0f;
            } else if (lo_mask & (1u << k)) {
                g_lo_m += adj_u1;
                g_z = 0.0f;
            } else {
                g_z = adj_u1;
            }
            w_m = -g_z * eta_m;
            g_g += g_z * eta_m;
        }
        s_vec[m] = w_m;
        __syncthreads();

        // Compute p = Bn @ y_k (into s_v) and q = Bn @ w (into s_q) together.
        if (d_lane < D) {
            float psum = 0.0f;
            float qsum = 0.0f;
            int row = d_lane * 129;
            int yrow = k * 128;
            for (int j = m0; j < m1; ++j) {
                float bval = s_Bn[row + j];
                psum += bval * s_yhist[yrow + j];
                qsum += bval * s_vec[j];
            }
            s_vp[c * 32 + d_lane] = psum;
            s_qp[c * 32 + d_lane] = qsum;
        }
        __syncthreads();
        if (lane < 32) {
            bool ok = lane < D;
            s_v[lane] = ok ? (s_vp[lane] + s_vp[32 + lane] + s_vp[64 + lane] + s_vp[96 + lane]) : 0.0f;
            s_q[lane] = ok ? (s_qp[lane] + s_qp[32 + lane] + s_qp[64 + lane] + s_qp[96 + lane]) : 0.0f;
        }
        __syncthreads();

        if (m < M) {
            float yk = s_yhist[k * 128 + m];
            float grad_m = reg_m * yk - g_m;
            float bt_q = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float vd = s_v[d];
                float qd = s_q[d];
                grad_m += bnm[d] * vd;
                bt_q += bnm[d] * qd;
                gbn[d] += vd * w_m + qd * yk;
            }
            g_eta += -g_z * grad_m;
            g_reg_m += w_m * yk;
            adj_y = g_z + bt_q + reg_m * w_m;
            adj_u = next_adj_u;
        }
        __syncthreads();
    }

    // Backprop u0 = y_0 = u_0, g = Bt @ tn + g_extra.
    if (m < 32) {
        s_v[m] = (m < D) ? tn.data[tn_base + m] : 0.0f;
    }
    s_vec[m] = (m < M) ? g_g : 0.0f;
    __syncthreads();
    if (m < M) {
        g_u0.data[bm] = adj_u + adj_y;
        g_lo.data[bm] = g_lo_m;
        g_hi.data[bm] = g_hi_m;
        g_g_extra.data[bm] = g_g;
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            gbn[d] += s_v[d] * g_g;
        }
    }
    if (d_lane < D) {
        float tsum = 0.0f;
        int row = d_lane * 129;
        for (int j = m0; j < m1; ++j) {
            tsum += s_Bn[row + j] * s_vec[j];
        }
        s_vp[c * 32 + d_lane] = tsum;
    }
    __syncthreads();
    if (lane < D) {
        g_tn.data[tn_base + lane] = s_vp[lane] + s_vp[32 + lane] + s_vp[64 + lane] + s_vp[96 + lane];
    }

    // Backprop eta[m] = 1 / max(sum_j |H[m, j]|, 1e-4) with 8-way j tiling and register bnm/gbn.
    float g_s_m = (m < M && sum_abs > 1.0e-4f) ? (-g_eta * eta_m * eta_m) : 0.0f;
    s_vec[m] = g_s_m;
    __syncthreads();
    if (m < M) {
        int j = 0;
        for (; j + 7 < M; j += 8) {
            float h0 = (j + 0 == m) ? reg_m : 0.0f;
            float h1 = (j + 1 == m) ? reg_m : 0.0f;
            float h2 = (j + 2 == m) ? reg_m : 0.0f;
            float h3 = (j + 3 == m) ? reg_m : 0.0f;
            float h4 = (j + 4 == m) ? reg_m : 0.0f;
            float h5 = (j + 5 == m) ? reg_m : 0.0f;
            float h6 = (j + 6 == m) ? reg_m : 0.0f;
            float h7 = (j + 7 == m) ? reg_m : 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                int row = d * 129 + j;
                float a = bnm[d];
                h0 += a * s_Bn[row + 0];
                h1 += a * s_Bn[row + 1];
                h2 += a * s_Bn[row + 2];
                h3 += a * s_Bn[row + 3];
                h4 += a * s_Bn[row + 4];
                h5 += a * s_Bn[row + 5];
                h6 += a * s_Bn[row + 6];
                h7 += a * s_Bn[row + 7];
            }
            float s0 = (h0 > 0.0f) ? 1.0f : ((h0 < 0.0f) ? -1.0f : 0.0f);
            float s1 = (h1 > 0.0f) ? 1.0f : ((h1 < 0.0f) ? -1.0f : 0.0f);
            float s2 = (h2 > 0.0f) ? 1.0f : ((h2 < 0.0f) ? -1.0f : 0.0f);
            float s3 = (h3 > 0.0f) ? 1.0f : ((h3 < 0.0f) ? -1.0f : 0.0f);
            float s4 = (h4 > 0.0f) ? 1.0f : ((h4 < 0.0f) ? -1.0f : 0.0f);
            float s5 = (h5 > 0.0f) ? 1.0f : ((h5 < 0.0f) ? -1.0f : 0.0f);
            float s6 = (h6 > 0.0f) ? 1.0f : ((h6 < 0.0f) ? -1.0f : 0.0f);
            float s7 = (h7 > 0.0f) ? 1.0f : ((h7 < 0.0f) ? -1.0f : 0.0f);
            float c0 = (g_s_m + s_vec[j + 0]) * s0;
            float c1 = (g_s_m + s_vec[j + 1]) * s1;
            float c2 = (g_s_m + s_vec[j + 2]) * s2;
            float c3 = (g_s_m + s_vec[j + 3]) * s3;
            float c4 = (g_s_m + s_vec[j + 4]) * s4;
            float c5 = (g_s_m + s_vec[j + 5]) * s5;
            float c6 = (g_s_m + s_vec[j + 6]) * s6;
            float c7 = (g_s_m + s_vec[j + 7]) * s7;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                int row = d * 129 + j;
                gbn[d] += c0 * s_Bn[row + 0] + c1 * s_Bn[row + 1]
                        + c2 * s_Bn[row + 2] + c3 * s_Bn[row + 3]
                        + c4 * s_Bn[row + 4] + c5 * s_Bn[row + 5]
                        + c6 * s_Bn[row + 6] + c7 * s_Bn[row + 7];
            }
            if (m >= j && m < j + 8) {
                int off = m - j;
                float sd = (off == 0) ? s0 : (off == 1) ? s1 : (off == 2) ? s2 : (off == 3) ? s3
                         : (off == 4) ? s4 : (off == 5) ? s5 : (off == 6) ? s6 : s7;
                g_reg_m += g_s_m * sd;
            }
        }
        for (; j < M; ++j) {
            float h = (j == m) ? reg_m : 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                h += bnm[d] * s_Bn[d * 129 + j];
            }
            float sgn = (h > 0.0f) ? 1.0f : ((h < 0.0f) ? -1.0f : 0.0f);
            float c_mj = (g_s_m + s_vec[j]) * sgn;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                gbn[d] += c_mj * s_Bn[d * 129 + j];
            }
            if (j == m) {
                g_reg_m += g_s_m * sgn;
            }
        }
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            if (d < D) {
                g_Bn.data[bn_base + d * M + m] = gbn[d];
            }
        }
        g_reg_b.data[bm] = g_reg_m;
    }
#endif
""")
def _fista_block_bwd_native(
    b: int, lane: int, D: int, M: int, pgd_iters: int,
    Bn: wp.array[float], tn: wp.array[float], reg: wp.array[float],
    g_extra: wp.array[float], u0: wp.array[float], lo: wp.array[float], hi: wp.array[float],
    sum_abs_in: wp.array[float], g_u_out: wp.array[float],
    g_Bn: wp.array[float], g_tn: wp.array[float], g_reg_b: wp.array[float],
    g_g_extra: wp.array[float], g_u0: wp.array[float], g_lo: wp.array[float], g_hi: wp.array[float],
): ...


@wp.kernel(enable_backward=False)
def _fista_qp_fwd_kernel(
    D: int, M: int, pgd_iters: int,
    Bn: wp.array[float], tn: wp.array[float], reg: wp.array[float],
    g_extra: wp.array[float], u0: wp.array[float], lo: wp.array[float], hi: wp.array[float],
    u_out: wp.array[float], sum_abs_out: wp.array[float],
):
    b, lane = wp.tid()
    _fista_block_fwd_native(b, lane, D, M, pgd_iters, Bn, tn, reg, g_extra, u0, lo, hi, u_out, sum_abs_out)


@wp.kernel(enable_backward=False)
def _fista_qp_bwd_kernel(
    D: int, M: int, pgd_iters: int,
    Bn: wp.array[float], tn: wp.array[float], reg: wp.array[float],
    g_extra: wp.array[float], u0: wp.array[float], lo: wp.array[float], hi: wp.array[float],
    sum_abs_in: wp.array[float], g_u_out: wp.array[float],
    g_Bn: wp.array[float], g_tn: wp.array[float], g_reg_b: wp.array[float],
    g_g_extra: wp.array[float], g_u0: wp.array[float], g_lo: wp.array[float], g_hi: wp.array[float],
):
    b, lane = wp.tid()
    _fista_block_bwd_native(
        b, lane, D, M, pgd_iters,
        Bn, tn, reg, g_extra, u0, lo, hi, sum_abs_in, g_u_out,
        g_Bn, g_tn, g_reg_b, g_g_extra, g_u0, g_lo, g_hi,
    )


@torch.library.custom_op("shoemimic::fista_qp_fwd", mutates_args=())
def _fista_qp_fwd_op(
    Bn: torch.Tensor,
    tn: torch.Tensor,
    reg: torch.Tensor,
    g_extra: torch.Tensor,
    u0: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    pgd_iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _WP_IMP_READY
    if not _WP_IMP_READY:
        wp.init()
        _WP_IMP_READY = True
    Bn_c = Bn.float().contiguous()
    tn_c = tn.float().contiguous()
    reg_c = reg.float().contiguous()
    ge_c = g_extra.float().contiguous()
    u0_c = u0.float().contiguous()
    lo_c = lo.float().contiguous()
    hi_c = hi.float().contiguous()
    B, D, M = Bn_c.shape
    u_out = Bn_c.new_empty((B, M))
    sum_abs = Bn_c.new_empty((B, M))
    dev = wp.device_from_torch(Bn_c.device)
    st = _imp_warp_stream(dev, Bn_c.device)
    wf1 = lambda t: wp.from_torch(t.reshape(-1), dtype=wp.float32, requires_grad=False)
    wp.launch_tiled(
        _fista_qp_fwd_kernel, dim=[B], block_dim=128,
        inputs=[D, M, int(pgd_iters), wf1(Bn_c), wf1(tn_c), wf1(reg_c), wf1(ge_c), wf1(u0_c), wf1(lo_c), wf1(hi_c), wf1(u_out), wf1(sum_abs)],
        stream=st, device=dev,
    )
    return u_out, sum_abs


@_fista_qp_fwd_op.register_fake
def _(Bn, tn, reg, g_extra, u0, lo, hi, pgd_iters):
    return (
        Bn.new_empty((Bn.shape[0], Bn.shape[2]), dtype=torch.float32),
        Bn.new_empty((Bn.shape[0], Bn.shape[2]), dtype=torch.float32),
    )


@torch.library.custom_op("shoemimic::fista_qp_bwd", mutates_args=())
def _fista_qp_bwd_op(
    Bn: torch.Tensor,
    tn: torch.Tensor,
    reg: torch.Tensor,
    g_extra: torch.Tensor,
    u0: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    sum_abs: torch.Tensor,
    g_u_out: torch.Tensor,
    pgd_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Bn_c = Bn.float().contiguous()
    tn_c = tn.float().contiguous()
    reg_c = reg.float().contiguous()
    ge_c = g_extra.float().contiguous()
    u0_c = u0.float().contiguous()
    lo_c = lo.float().contiguous()
    hi_c = hi.float().contiguous()
    sa_c = sum_abs.float().contiguous()
    gu_c = g_u_out.float().contiguous()
    B, D, M = Bn_c.shape
    g_Bn = torch.empty_like(Bn_c)
    g_tn = torch.empty_like(tn_c)
    g_reg_b = Bn_c.new_empty((B, M))
    g_ge = torch.empty_like(ge_c)
    g_u0 = torch.empty_like(u0_c)
    g_lo = torch.empty_like(lo_c)
    g_hi = torch.empty_like(hi_c)
    dev = wp.device_from_torch(Bn_c.device)
    st = _imp_warp_stream(dev, Bn_c.device)
    wf1 = lambda t: wp.from_torch(t.reshape(-1), dtype=wp.float32, requires_grad=False)
    wp.launch_tiled(
        _fista_qp_bwd_kernel, dim=[B], block_dim=128,
        inputs=[
            D, M, int(pgd_iters),
            wf1(Bn_c), wf1(tn_c), wf1(reg_c), wf1(ge_c), wf1(u0_c), wf1(lo_c), wf1(hi_c), wf1(sa_c), wf1(gu_c),
            wf1(g_Bn), wf1(g_tn), wf1(g_reg_b), wf1(g_ge), wf1(g_u0), wf1(g_lo), wf1(g_hi),
        ],
        stream=st, device=dev,
    )
    return g_Bn, g_tn, g_reg_b.sum(dim=0), g_ge, g_u0, g_lo, g_hi


@_fista_qp_bwd_op.register_fake
def _(Bn, tn, reg, g_extra, u0, lo, hi, sum_abs, g_u_out, pgd_iters):
    return (
        Bn.new_empty(Bn.shape, dtype=torch.float32),
        tn.new_empty(tn.shape, dtype=torch.float32),
        reg.new_empty(reg.shape, dtype=torch.float32),
        g_extra.new_empty(g_extra.shape, dtype=torch.float32),
        u0.new_empty(u0.shape, dtype=torch.float32),
        lo.new_empty(lo.shape, dtype=torch.float32),
        hi.new_empty(hi.shape, dtype=torch.float32),
    )


def _fista_qp_setup_context(ctx, inputs, output):
    Bn, tn, reg, g_extra, u0, lo, hi, pgd_iters = inputs
    _, sum_abs = output
    ctx.save_for_backward(Bn, tn, reg, g_extra, u0, lo, hi, sum_abs)
    ctx.pgd_iters = int(pgd_iters)


def _fista_qp_autograd(ctx, g_u_out, _g_sum_abs):
    Bn, tn, reg, g_extra, u0, lo, hi, sum_abs = ctx.saved_tensors
    g_Bn, g_tn, g_reg, g_ge, g_u0, g_lo, g_hi = _fista_qp_bwd_op(
        Bn, tn, reg, g_extra, u0, lo, hi, sum_abs, g_u_out, ctx.pgd_iters,
    )
    return g_Bn, g_tn, g_reg, g_ge, g_u0, g_lo, g_hi, None


_fista_qp_fwd_op.register_autograd(_fista_qp_autograd, setup_context=_fista_qp_setup_context)


@wp.func
def _wp_fl_curve(ln: float) -> float:
    if ln <= 0.5 or ln >= 1.9:
        return 0.0
    if ln <= 0.75:
        x = (ln - 0.5) / 0.25
        return 0.5 * x * x
    if ln <= 1.0:
        x = (1.0 - ln) / 0.25
        return wp.max(1.0 - 0.5 * x * x, 0.0)
    if ln <= 1.3:
        x = (ln - 1.0) / 0.30
        return wp.max(1.0 - 0.5 * x * x, 0.0)
    x = (1.9 - ln) / 0.60
    return 0.5 * x * x


@wp.func
def _wp_fp_curve(ln: float) -> float:
    if ln <= 1.0:
        return 0.0
    if ln <= 1.6:
        return (wp.exp(4.0 * wp.clamp(ln - 1.0, 0.0, 0.6) / 0.6) - 1.0) / 53.598150033144236
    return 1.0 + 6.791038 * (ln - 1.6)


@wp.kernel
def _hill_bisect_fwd_kernel(
    L: wp.array[float],
    fv: wp.array[float],
    a_eq: wp.array[float],
    lm_u: wp.array[float],
    l_opt: wp.array[float],
    l_t_slack: wp.array[float],
    sin_alpha0: wp.array[float],
    eps0: wp.array[float],
    M: int,
    beta: float,
    ln_inv_beta: float,
    lm_star_out: wp.array[float],
    dl_t_out: wp.array[float],
):
    tid = wp.tid()
    m = tid - (tid // M) * M
    lo_b = float(0.4)
    hi_b = lm_u[tid]
    l_val = L[tid]
    fv_val = fv[tid]
    a_val = a_eq[tid]
    lo_m = l_opt[m]
    lts_m = l_t_slack[m]
    sa0_m = sin_alpha0[m]
    eps0_m = eps0[m]
    for _ in range(8):
        mid = 0.5 * (lo_b + hi_b)
        s_rat = wp.min(sa0_m / mid, 0.90)
        cos_m = wp.sqrt(wp.max(1.0 - s_rat * s_rat, 0.01))
        eps = (l_val - mid * lo_m * cos_m - lts_m) / lts_m
        ft = float(0.0)
        if eps > 0.0:
            ft = wp.min(beta * (wp.exp(wp.min((eps / eps0_m) * ln_inv_beta, 3.5)) - 1.0), 2.5)
        fm = (a_val * _wp_fl_curve(mid) * fv_val + _wp_fp_curve(mid)) * cos_m
        if ft > fm:
            lo_b = mid
        else:
            hi_b = mid
    lm_s = 0.5 * (lo_b + hi_b)
    s_rat = wp.min(sa0_m / lm_s, 0.90)
    cos_s = wp.sqrt(wp.max(1.0 - s_rat * s_rat, 0.01))
    fm_s = (a_val * _wp_fl_curve(lm_s) * fv_val + _wp_fp_curve(lm_s)) * cos_s
    lm_star_out[tid] = lm_s
    dl_t_out[tid] = lts_m * (eps0_m / ln_inv_beta) * wp.log(1.0 + wp.max(fm_s / beta, 0.0))


@torch.library.custom_op("shoemimic::hill_bisect_fwd", mutates_args=())
def _hill_bisect_fwd_op(
    L: torch.Tensor,
    fv: torch.Tensor,
    a_eq: torch.Tensor,
    lm_u: torch.Tensor,
    l_opt: torch.Tensor,
    l_t_slack: torch.Tensor,
    sin_alpha0: torch.Tensor,
    eps0: torch.Tensor,
    beta: float,
    ln_inv_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    L_c = L.float().contiguous()
    fv_c = fv.float().contiguous()
    a_c = a_eq.float().contiguous()
    lmu_c = lm_u.float().contiguous()
    M = l_opt.shape[0]
    lm_star = torch.empty_like(L_c)
    dl_t = torch.empty_like(L_c)
    dev = wp.device_from_torch(L_c.device)
    st = _imp_warp_stream(dev, L_c.device)
    wf1 = lambda t: wp.from_torch(t.reshape(-1), dtype=wp.float32, requires_grad=False)
    wp.launch(
        _hill_bisect_fwd_kernel,
        dim=L_c.numel(),
        inputs=[
            wf1(L_c), wf1(fv_c), wf1(a_c), wf1(lmu_c),
            wf1(l_opt), wf1(l_t_slack), wf1(sin_alpha0), wf1(eps0),
            M, float(beta), float(ln_inv_beta),
            wf1(lm_star), wf1(dl_t),
        ],
        stream=st,
        device=dev,
    )
    return lm_star, dl_t


@_hill_bisect_fwd_op.register_fake
def _(L, fv, a_eq, lm_u, l_opt, l_t_slack, sin_alpha0, eps0, beta, ln_inv_beta):
    return L.new_empty(L.shape, dtype=torch.float32), L.new_empty(L.shape, dtype=torch.float32)

from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.metabolics import (
    PLANTARFLEXOR_BASES,
    TENDON_STRAIN_AT_FMAX,
    TENDON_TOE_BETA,
    VMAX_OPENSIM_LOPT_S,
    extract_muscle_params,
    resolve_tendon_strain_at_fmax,
    strip_side,
)
from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry


KNEE_RECRUITMENT_BASES: tuple[str, ...] = (
    "vasint",
    "vaslat",
    "vasmed",
    "recfem",
    "bflh",
    "bfsh",
    "semimem",
    "semiten",
)
BIARTICULAR_RECRUITMENT_BASES: tuple[str, ...] = (
    "bflh",
    "semimem",
    "semiten",
    "recfem",
    "gasmed",
    "gaslat",
)
SOLEUS_RECRUITMENT_BASES: tuple[str, ...] = ("soleus",)
GASTROC_RECRUITMENT_BASES: tuple[str, ...] = ("gasmed", "gaslat")
ANKLE_JOINT_BASES: tuple[str, ...] = ("ankle_angle",)


def _strip_side_suffix(name: str) -> str:
    """Remove only a trailing bilateral side suffix (``_r`` or ``_l``)."""
    return name[:-2] if name.endswith(("_r", "_l")) else name


def human_muscle_map(names, device):
    """Rows in actuator order. The last two columns contrast joint membership fractions."""
    rows, groups = [], []
    for name in names:
        b = _strip_side_suffix(name)
        gas = b in GASTROC_RECRUITMENT_BASES
        soleus = b == "soleus"
        ankle = gas or soleus or b in {"edl", "ehl", "fdl", "fhl", "perbrev", "perlong", "tibant", "tibpost"}
        knee = gas or b in KNEE_RECRUITMENT_BASES or b in {"grac", "sart"}
        hip = b.startswith(("Ps_", "add", "glmax", "glmed", "glmin")) or b in {
            "iliacus", "piri", "tfl", "bflh", "recfem", "semimem", "semiten", "grac", "sart",
        }
        n = max(ankle + knee + hip, 1)
        rows.append([int(b in BIARTICULAR_RECRUITMENT_BASES), soleus - gas, (ankle - knee) / n, (hip - ankle - knee) / n])
        if soleus:
            group = 0
        elif gas:
            group = 1
        elif ankle:
            group = 3 if b in {"edl", "ehl", "tibant"} else 2
        elif b.startswith("vas") or b == "recfem":
            group = 4
        elif b in {"bflh", "bfsh", "semimem", "semiten"}:
            group = 5
        else:
            group = 6 if b.startswith(("glmax", "glmed", "glmin")) else 7
        groups.append(group)
    return torch.tensor(rows, device=device), torch.eye(8, device=device)[groups]


def _fl_curve(ln: torch.Tensor) -> torch.Tensor:
    """Smooth active force-length curve matching ``CompliantTendonPhysics._fl_curve`` (lmin=0.5, lmax=1.6)."""
    x1 = (ln - 0.5) / 0.25
    x2 = (1.0 - ln) / 0.25
    x3 = (ln - 1.0) / 0.30
    x4 = (1.9 - ln) / 0.60
    out = torch.where(
        ln <= 0.75,
        0.5 * x1 * x1,
        torch.where(
            ln <= 1.0,
            (1.0 - 0.5 * x2 * x2).clamp(min=0.0),
            torch.where(ln <= 1.3, (1.0 - 0.5 * x3 * x3).clamp(min=0.0), 0.5 * x4 * x4),
        ),
    )
    return torch.where((ln <= 0.5) | (ln >= 1.9), torch.zeros_like(ln), out)


def _fp_curve(ln: torch.Tensor) -> torch.Tensor:
    """Rajagopal (2016) / Thelen (2003) passive fiber force-length curve matching ``CompliantTendonPhysics``."""
    return torch.where(
        ln <= 1.0,
        torch.zeros_like(ln),
        torch.where(
            ln <= 1.6,
            (torch.exp(4.0 * (ln - 1.0).clamp(0.0, 0.6) / 0.6) - 1.0) / 53.598150033144236,
            1.0 + 6.791038 * (ln - 1.6),
        ),
    )


def _fv_curve(vn: torch.Tensor) -> torch.Tensor:
    """Smooth Hill force-velocity curve matching ``CompliantTendonPhysics._fv_curve`` (vn in [-1, 1])."""
    t1 = vn + 1.0
    t2 = 0.4 - vn
    return torch.where(
        vn <= -1.0,
        torch.zeros_like(vn),
        torch.where(vn <= 0.0, t1 * t1, torch.where(vn <= 0.4, 1.4 - (t2 * t2) / 0.4, torch.full_like(vn, 1.4))),
    )


class ImpedanceMuscleMapper:
    """Map policy impedance parameters ``(delta_q, alpha_kp, alpha_kd)`` to muscle excitations ``u in [0, 1]^nm``.

    At neutral output ``theta = 0``, the mapper tracks the next reference frame ``(q_ref, qd_ref)(f1)`` with
    subject-scaled nominal stiffness/damping priors while preserving full L/R asymmetry.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        kin: SkeletonKinematics,
        geo: MuscleGeometry,
        ref_q: torch.Tensor,
        step_dt: float,
        device: str,
        *,
        ref_qd: torch.Tensor | None = None,
        muscle: MuscleActivation | None = None,
        tau_act: float = 0.0,
        omega_n: float = 15.0,
        zeta: float = 0.7,
        tau_cap_frac: float = 0.35,
        dq_max: float = 0.5,
        gain_log_range: float = 1.8,
        reg: float = 1e-2,
        pgd_iters: int = 8,
        metabolic_reg: bool = False,
        metabolic_reg_clip: tuple[float, float] = (0.2, 6.0),
        cocontract_scale: float = 0.0,
        recruitment_knee_target: float = 0.0,
        recruitment_bi_multiplier: float = 1.0,
        recruitment_soleus_multiplier: float = 1.0,
        recruitment_gastroc_multiplier: float = 1.0,
        ankle_gain_multiplier: float = 1.0,
        ankle_kp_multiplier: float | None = None,
        ankle_kd_multiplier: float | None = None,
        ankle_telemetry: bool = False,
        plantarflexor_tendon_eps0: float | None = None,
        passive_joints: tuple[str, ...] = (),
        compliant_tendons: bool = True,
    ):
        if omega_n <= 0.0 or not np.isfinite(omega_n):
            raise ValueError(f"omega_n must be finite and > 0, got {omega_n}")
        if pgd_iters < 1:
            raise ValueError(f"pgd_iters must be >= 1, got {pgd_iters}")
        if reg < 0.0 or not np.isfinite(reg):
            raise ValueError(f"reg must be finite and nonnegative, got {reg}")
        if len(metabolic_reg_clip) != 2:
            raise ValueError(f"metabolic_reg_clip must be a (lo, hi) pair, got {metabolic_reg_clip}")
        reg_lo, reg_hi = float(metabolic_reg_clip[0]), float(metabolic_reg_clip[1])
        if not (np.isfinite(reg_lo) and np.isfinite(reg_hi) and 0.0 < reg_lo <= reg_hi):
            raise ValueError(f"metabolic_reg_clip must satisfy 0 < lo <= hi, got {metabolic_reg_clip}")
        if cocontract_scale < 0.0 or not np.isfinite(cocontract_scale):
            raise ValueError(f"cocontract_scale must be finite and nonnegative, got {cocontract_scale}")
        control = [i for i, name in enumerate(kin.info.indep_names) if name not in passive_joints]
        self.control = torch.as_tensor(control, device=device) if passive_joints else slice(None)
        self.geo, self.muscle = geo, muscle
        self.ref_q = ref_q[..., self.control]
        self.ref_qd = ref_qd[..., self.control] if ref_qd is not None else None
        self.nq, self.nm = len(control), geo.num_muscles
        self.step_dt = float(step_dt)
        self.tau_act = float(tau_act)
        self.omega_n = float(omega_n)
        self.dq_max = float(dq_max)
        self.gain_log_range = float(gain_log_range)
        self.pgd_iters = int(pgd_iters)
        self.metabolic_reg = bool(metabolic_reg)
        self.metabolic_reg_clip = (reg_lo, reg_hi)
        self.cocontract_scale = float(cocontract_scale)
        self.compliant_tendons = bool(compliant_tendons)

        self.muscle_names = tuple(kin.info.muscle_names)
        self.control_joint_names = tuple(kin.info.indep_names[i] for i in control)
        self.plantarflexor_muscle_names = tuple(
            n for n in self.muscle_names if strip_side(n) in set(PLANTARFLEXOR_BASES)
        )
        self.base_tendon_eps0 = float(TENDON_STRAIN_AT_FMAX)
        self.plantarflexor_tendon_eps0: float | None = None

        params = extract_muscle_params(model) if (self.compliant_tendons or self.metabolic_reg) else None
        if self.compliant_tendons:
            assert params is not None
            pen = params.pennation_angle_rad if params.pennation_angle_rad is not None else np.zeros(self.nm)
            self.f_max = torch.as_tensor(params.f_max, dtype=torch.float32, device=device)
            self.l_opt = torch.as_tensor(params.l_opt, dtype=torch.float32, device=device).clamp(min=1e-4)
            self.l_t_slack = torch.as_tensor(np.maximum(params.l_t_slack, 0.02), dtype=torch.float32, device=device)
            self.sin_alpha0 = torch.as_tensor(np.sin(pen), dtype=torch.float32, device=device)
            self.tendon_eps0 = self.base_tendon_eps0
            self.tendon_beta = float(TENDON_TOE_BETA)
            self.tendon_ln_inv_beta = float(math.log1p(1.0 / self.tendon_beta))
            self.vmax_lopt_s = float(VMAX_OPENSIM_LOPT_S)
        self.set_plantarflexor_tendon_eps0(plantarflexor_tendon_eps0)

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        M = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, data, M)
        dofs = np.array([int(model.jnt_dofadr[kin.info.indep_ids[i]]) for i in control], dtype=np.int64)
        I_diag = torch.as_tensor(np.diag(M)[dofs], dtype=torch.float32, device=device)
        self.dof_damping = torch.as_tensor(model.dof_damping[dofs], dtype=torch.float32, device=device)

        q0 = torch.as_tensor(model.qpos0[np.array([int(model.jnt_qposadr[j]) for j in kin.info.indep_ids])],
                             dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            L0, Ld0, J0 = geo.length_moment_arms(q0, torch.zeros_like(q0))
            if self.compliant_tendons:
                # Peak isometric capacity F_max * cos(alpha_0) avoids under-estimating knee capacity at q=0
                # where quadriceps sit on the ascending limb (l_m ~ 0.72).
                f_act0 = (self.f_max * torch.sqrt((1.0 - self.sin_alpha0 ** 2).clamp(min=0.01))).unsqueeze(0)
            else:
                f_act0, _ = geo.hill_gains(L0, Ld0)
            R0 = -J0[0][..., self.control].transpose(0, 1)
            M0 = R0 * f_act0[0].unsqueeze(0)
            tau_cap = M0.abs().sum(-1)
            # Balanced torque-nullspace co-contraction basis (nq, nm) in [0, 1]: scales the stronger side
            # of each joint by min(C+, C-) / C_side so baseline co-activation adds zero net torque at neutral.
            c_pos = M0.clamp(min=0.0).sum(dim=-1, keepdim=True)
            c_neg = (-M0).clamp(min=0.0).sum(dim=-1, keepdim=True)
            c_min = torch.minimum(c_pos, c_neg)
            side_scale = torch.where(
                M0 > 0.0,
                c_min / c_pos.clamp(min=1e-6),
                torch.where(M0 < 0.0, c_min / c_neg.clamp(min=1e-6), torch.zeros_like(M0)),
            )
            auth0 = M0.abs()
            span = auth0 / auth0.sum(dim=0, keepdim=True).clamp(min=1e-6)
            self.co_basis = (span * side_scale).contiguous()

        I_safe = I_diag.clamp(min=1e-4)
        self.I_diag = I_safe
        kp0_raw = torch.maximum((omega_n ** 2) * I_diag, tau_cap_frac * tau_cap)
        self.kp_zoh_max = 0.8 * I_safe / (self.step_dt ** 2)
        self.kd_zoh_max = 0.8 * I_safe / self.step_dt
        # Cap nominal prior gains to discrete ZOH stability at step_dt (prevents >15 Hz chatter on
        # low-inertia distal joints like ankle/subtalar once unphysical armature is removed).
        self.kp0 = torch.minimum(kp0_raw, self.kp_zoh_max)
        self.kd0 = torch.minimum(2.0 * zeta * torch.sqrt(self.kp0 * I_safe), self.kd_zoh_max)
        # Runtime damping cap stays strictly below 1.0 * I / step_dt while preserving smooth gradients at raw_kd=0.
        self.kd_runtime_max = 1.2 * self.kd_zoh_max
        self.kp_runtime_max = self.kp_zoh_max * math.exp(self.gain_log_range)
        self.base_kp0 = self.kp0.clone()
        self.base_kd0 = self.kd0.clone()
        ankle_set = set(ANKLE_JOINT_BASES)
        self.ankle_joint_indices = tuple(
            i for i, n in enumerate(self.control_joint_names) if _strip_side_suffix(n) in ankle_set
        )
        self.ankle_joint_names = tuple(self.control_joint_names[i] for i in self.ankle_joint_indices)
        self._ankle_idx_t = torch.tensor(self.ankle_joint_indices, dtype=torch.long, device=device)
        self.ankle_mask = torch.tensor(
            [1.0 if _strip_side_suffix(n) in ankle_set else 0.0 for n in self.control_joint_names],
            dtype=torch.float32,
            device=device,
        )
        self._ankle_mask_bool = self.ankle_mask > 0.5
        self.set_ankle_gain_override(
            ankle_gain_multiplier,
            kp_multiplier=ankle_kp_multiplier,
            kd_multiplier=ankle_kd_multiplier,
        )
        self._init_ankle_telemetry_buffers(device)
        self._ankle_telemetry_enabled = bool(ankle_telemetry)
        self.inv_scale = 1.0 / tau_cap.clamp(min=20.0)
        if self.metabolic_reg:
            assert params is not None
            raw_cost = params.mass * (128.0 * (1.0 - params.f_slow) + 25.0)
            mean_cost = float(np.mean(raw_cost))
            w_np = np.clip(raw_cost / max(mean_cost, 1e-6), reg_lo, reg_hi)
            w_np = w_np / max(float(np.mean(w_np)), 1e-6)
            reg_weights = torch.as_tensor(w_np, dtype=torch.float32, device=device)
        else:
            reg_weights = torch.ones(self.nm, dtype=torch.float32, device=device)
        self.reg_weights = reg_weights
        self.base_reg_vec = float(reg) * reg_weights
        bases = tuple(_strip_side_suffix(name) for name in self.muscle_names)
        knee_set = set(KNEE_RECRUITMENT_BASES)
        bi_set = set(BIARTICULAR_RECRUITMENT_BASES)
        sol_set = set(SOLEUS_RECRUITMENT_BASES)
        gas_set = set(GASTROC_RECRUITMENT_BASES)
        self.human_map, self.energy_groups = human_muscle_map(self.muscle_names, device)
        self.knee_mask = torch.tensor([1.0 if b in knee_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.bi_mask = torch.tensor([1.0 if b in bi_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.soleus_mask = torch.tensor([1.0 if b in sol_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.gastroc_mask = torch.tensor([1.0 if b in gas_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.knee_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in knee_set)
        self.bi_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in bi_set)
        self.soleus_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in sol_set)
        self.gastroc_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in gas_set)
        self.recruitment_soleus_multiplier = 1.0
        self.recruitment_gastroc_multiplier = 1.0
        self.set_recruitment_preferences(
            knee_target=recruitment_knee_target,
            bi_multiplier=recruitment_bi_multiplier,
            soleus_multiplier=recruitment_soleus_multiplier,
            gastroc_multiplier=recruitment_gastroc_multiplier,
        )

    def _init_ankle_telemetry_buffers(self, device: str | torch.device) -> None:
        n_a = len(self.ankle_joint_indices)
        self._telem_count = torch.zeros((), dtype=torch.int64, device=device)
        self._telem_kp_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kp_sq_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kp_min = torch.full((n_a,), float("inf"), dtype=torch.float32, device=device)
        self._telem_kp_max = torch.zeros(n_a, dtype=torch.float32, device=device)
        self._telem_kd_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kd_raw_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kd_max = torch.zeros(n_a, dtype=torch.float32, device=device)
        self._telem_kd_cap_hits = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kp_zoh_hits = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_kp_cap_hits = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_raw_kp_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_raw_kd_sum = torch.zeros(n_a, dtype=torch.float64, device=device)
        self._telem_tau_des_abs_sum = torch.zeros(n_a, dtype=torch.float64, device=device)

    def reset_ankle_telemetry(self) -> None:
        """Zero all accumulated ankle gain / damping-cap telemetry counters in-place."""
        self._telem_count.zero_()
        self._telem_kp_sum.zero_()
        self._telem_kp_sq_sum.zero_()
        self._telem_kp_min.fill_(float("inf"))
        self._telem_kp_max.zero_()
        self._telem_kd_sum.zero_()
        self._telem_kd_raw_sum.zero_()
        self._telem_kd_max.zero_()
        self._telem_kd_cap_hits.zero_()
        self._telem_kp_zoh_hits.zero_()
        self._telem_kp_cap_hits.zero_()
        self._telem_raw_kp_sum.zero_()
        self._telem_raw_kd_sum.zero_()
        self._telem_tau_des_abs_sum.zero_()

    def enable_ankle_telemetry(self, enabled: bool = True, *, reset: bool = True) -> None:
        """Toggle opt-in CUDA-graph-safe ankle gain & damping-cap occupancy telemetry."""
        if reset:
            self.reset_ankle_telemetry()
        self._ankle_telemetry_enabled = bool(enabled)

    def ankle_telemetry_summary(self) -> dict:
        """Return accumulated ankle gain statistics and damping-cap occupancy fractions."""
        n = int(self._telem_count.item())
        joints: dict[str, dict] = {}
        idx_list = self.ankle_joint_indices
        if n > 0 and idx_list:
            kp_sum = self._telem_kp_sum.cpu().numpy()
            kp_sq = self._telem_kp_sq_sum.cpu().numpy()
            kp_min = self._telem_kp_min.cpu().numpy()
            kp_max = self._telem_kp_max.cpu().numpy()
            kd_sum = self._telem_kd_sum.cpu().numpy()
            kd_raw_sum = self._telem_kd_raw_sum.cpu().numpy()
            kd_max = self._telem_kd_max.cpu().numpy()
            kd_cap = self._telem_kd_cap_hits.cpu().numpy()
            kp_zoh = self._telem_kp_zoh_hits.cpu().numpy()
            kp_cap = self._telem_kp_cap_hits.cpu().numpy()
            raw_kp = self._telem_raw_kp_sum.cpu().numpy()
            raw_kd = self._telem_raw_kd_sum.cpu().numpy()
            tau_abs = self._telem_tau_des_abs_sum.cpu().numpy()
            for slot, ci in enumerate(idx_list):
                name = self.control_joint_names[ci]
                kp_mean = float(kp_sum[slot] / n)
                kp_var = max(float(kp_sq[slot] / n) - kp_mean * kp_mean, 0.0)
                joints[name] = {
                    "kp0": float(self.kp0[ci].item()),
                    "kp_zoh_max": float(self.kp_zoh_max[ci].item()),
                    "kp_runtime_max": float(self.kp_runtime_max[ci].item()),
                    "kd0": float(self.kd0[ci].item()),
                    "kd_zoh_max": float(self.kd_zoh_max[ci].item()),
                    "kd_runtime_max": float(self.kd_runtime_max[ci].item()),
                    "kp_mean": kp_mean,
                    "kp_std": math.sqrt(kp_var),
                    "kp_min": float(kp_min[slot]),
                    "kp_max": float(kp_max[slot]),
                    "kd_mean": float(kd_sum[slot] / n),
                    "kd_unclipped_mean": float(kd_raw_sum[slot] / n),
                    "kd_max": float(kd_max[slot]),
                    "kd_cap_occupancy": float(kd_cap[slot] / n),
                    "kp_above_zoh_occupancy": float(kp_zoh[slot] / n),
                    "kp_runtime_cap_occupancy": float(kp_cap[slot] / n),
                    "raw_kp_mean": float(raw_kp[slot] / n),
                    "raw_kd_mean": float(raw_kd[slot] / n),
                    "tau_des_abs_mean_nm": float(tau_abs[slot] / n),
                }
        pooled = {}
        if joints:
            vals = list(joints.values())
            pooled = {
                "kp_mean": float(np.mean([v["kp_mean"] for v in vals])),
                "kd_mean": float(np.mean([v["kd_mean"] for v in vals])),
                "kd_unclipped_mean": float(np.mean([v["kd_unclipped_mean"] for v in vals])),
                "kd_cap_occupancy": float(np.mean([v["kd_cap_occupancy"] for v in vals])),
                "kp_above_zoh_occupancy": float(np.mean([v["kp_above_zoh_occupancy"] for v in vals])),
                "kp_runtime_cap_occupancy": float(np.mean([v["kp_runtime_cap_occupancy"] for v in vals])),
            }
        return {
            "enabled": self._ankle_telemetry_enabled,
            "n_samples": n,
            "ankle_gain_multiplier": self.ankle_gain_multiplier,
            "ankle_kp_multiplier": self.ankle_kp_multiplier,
            "ankle_kd_multiplier": self.ankle_kd_multiplier,
            "joints": joints,
            "pooled": pooled,
        }

    def set_ankle_gain_override(
        self,
        gain_multiplier: float = 1.0,
        *,
        kp_multiplier: float | None = None,
        kd_multiplier: float | None = None,
    ) -> dict:
        """Apply opt-in bilateral ankle gain multiplier(s) while preserving ZOH stability caps."""
        gm = float(gain_multiplier)
        kp_m = gm if kp_multiplier is None else float(kp_multiplier)
        kd_m = gm if kd_multiplier is None else float(kd_multiplier)
        for label, val in (
            ("ankle_gain_multiplier", gm),
            ("ankle_kp_multiplier", kp_m),
            ("ankle_kd_multiplier", kd_m),
        ):
            if not (np.isfinite(val) and val > 0.0):
                raise ValueError(f"{label} must be finite and > 0, got {val}")
        self.ankle_gain_multiplier = gm
        self.ankle_kp_multiplier = kp_m
        self.ankle_kd_multiplier = kd_m
        self._has_ankle_kp_override = kp_m != 1.0
        self._has_ankle_kd_override = kd_m != 1.0
        self._ankle_kp_scale = 1.0 + (kp_m - 1.0) * self.ankle_mask
        self._ankle_kd_scale = 1.0 + (kd_m - 1.0) * self.ankle_mask
        return {
            "ankle_gain_multiplier": self.ankle_gain_multiplier,
            "ankle_kp_multiplier": self.ankle_kp_multiplier,
            "ankle_kd_multiplier": self.ankle_kd_multiplier,
            "ankle_joints": list(self.ankle_joint_names),
            "kp_zoh_max_nm_rad": {
                n: float(self.kp_zoh_max[i].item()) for i, n in zip(self.ankle_joint_indices, self.ankle_joint_names, strict=True)
            },
            "kd_runtime_max_nms_rad": {
                n: float(self.kd_runtime_max[i].item())
                for i, n in zip(self.ankle_joint_indices, self.ankle_joint_names, strict=True)
            },
        }

    def set_plantarflexor_tendon_eps0(self, plantarflexor_tendon_eps0: float | None = None) -> dict:
        """Apply or clear an opt-in plantarflexor tendon strain at F_max override (non-compounding)."""
        eps0_np = resolve_tendon_strain_at_fmax(
            self.muscle_names,
            base_strain_at_fmax=self.base_tendon_eps0,
            plantarflexor_strain_at_fmax=plantarflexor_tendon_eps0,
        )
        self.plantarflexor_tendon_eps0 = (
            None if plantarflexor_tendon_eps0 is None else float(plantarflexor_tendon_eps0)
        )
        if self.compliant_tendons:
            self.tendon_eps0_vec = torch.as_tensor(eps0_np, dtype=torch.float32, device=self.l_opt.device)
            if self.plantarflexor_tendon_eps0 is None:
                self._tendon_eps0_eff: float | torch.Tensor = self.base_tendon_eps0
                self.tendon_coeff: float | torch.Tensor = self.base_tendon_eps0 / self.tendon_ln_inv_beta
                self._vel_buffer = 1.0 / (1.0 + 3.0 * (self.l_t_slack * self.base_tendon_eps0) / self.l_opt)
            else:
                self._tendon_eps0_eff = self.tendon_eps0_vec
                self.tendon_coeff = self.tendon_eps0_vec / self.tendon_ln_inv_beta
                self._vel_buffer = 1.0 / (1.0 + 3.0 * (self.l_t_slack * self.tendon_eps0_vec) / self.l_opt)
        return {
            "base_eps0": self.base_tendon_eps0,
            "plantarflexor_eps0": self.plantarflexor_tendon_eps0,
            "plantarflexor_count": len(self.plantarflexor_muscle_names),
            "plantarflexor_muscles": list(self.plantarflexor_muscle_names),
        }

    def set_recruitment_preferences(
        self,
        knee_target: float = 0.0,
        bi_multiplier: float = 1.0,
        *,
        soleus_multiplier: float | None = None,
        gastroc_multiplier: float | None = None,
    ) -> None:
        """Apply soft knee activation target and bilateral regularization multipliers from immutable base weights."""
        k, b = float(knee_target), float(bi_multiplier)
        s = self.recruitment_soleus_multiplier if soleus_multiplier is None else float(soleus_multiplier)
        g = self.recruitment_gastroc_multiplier if gastroc_multiplier is None else float(gastroc_multiplier)
        if not (np.isfinite(k) and 0.0 <= k <= 1.0):
            raise ValueError(f"recruitment_knee_target must be finite and in [0, 1], got {knee_target}")
        if not (np.isfinite(b) and b > 0.0):
            raise ValueError(f"recruitment_bi_multiplier must be finite and > 0, got {bi_multiplier}")
        if not (np.isfinite(s) and s > 0.0):
            raise ValueError(f"recruitment_soleus_multiplier must be finite and > 0, got {soleus_multiplier}")
        if not (np.isfinite(g) and g > 0.0):
            raise ValueError(f"recruitment_gastroc_multiplier must be finite and > 0, got {gastroc_multiplier}")
        self.recruitment_knee_target = k
        self.recruitment_bi_multiplier = b
        self.recruitment_soleus_multiplier = s
        self.recruitment_gastroc_multiplier = g
        if b == 1.0 and s == 1.0 and g == 1.0:
            self.reg_vec = self.base_reg_vec
        else:
            scale = torch.ones_like(self.base_reg_vec)
            if b != 1.0:
                scale = scale * (1.0 + (b - 1.0) * self.bi_mask)
            if s != 1.0:
                scale = scale * (1.0 + (s - 1.0) * self.soleus_mask)
            if g != 1.0:
                scale = scale * (1.0 + (g - 1.0) * self.gastroc_mask)
            self.reg_vec = self.base_reg_vec * scale
        self.register_eye = torch.diag(self.reg_vec)
        self.a_pref = k * self.knee_mask

    def set_soleus_gastroc_multipliers(
        self,
        soleus_multiplier: float = 1.0,
        gastroc_multiplier: float = 1.0,
    ) -> dict:
        """Apply bilateral soleus vs gastrocnemius regularization multipliers from immutable ``base_reg_vec``."""
        self.set_recruitment_preferences(
            knee_target=self.recruitment_knee_target,
            bi_multiplier=self.recruitment_bi_multiplier,
            soleus_multiplier=soleus_multiplier,
            gastroc_multiplier=gastroc_multiplier,
        )
        return {
            "recruitment_soleus_multiplier": self.recruitment_soleus_multiplier,
            "recruitment_gastroc_multiplier": self.recruitment_gastroc_multiplier,
            "soleus_mask_count": int(self.soleus_mask.sum().item()),
            "gastroc_mask_count": int(self.gastroc_mask.sum().item()),
            "soleus_muscles": list(self.soleus_muscle_names),
            "gastroc_muscles": list(self.gastroc_muscle_names),
        }

    def hill_gains(
        self, L: torch.Tensor, Ld: torch.Tensor, act: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Active tendon force capacity ``F_max * fl * fv * cos(a)`` and passive force ``F_max * fp * cos(a)``.

        When ``compliant_tendons=True``, solves quasi-static series-elastic tendon equilibrium matching
        ``CompliantTendonPhysics`` (monotonic bisection + straight-through differentiable polish).
        """
        if not self.compliant_tendons:
            return self.geo.hill_gains(L, Ld)

        lo, lts, sa0 = self.l_opt, self.l_t_slack, self.sin_alpha0
        eps0, beta, ln_inv_beta = self._tendon_eps0_eff, self.tendon_beta, self.tendon_ln_inv_beta
        dx_u = (L - lts).clamp(min=0.0) / lo
        lm_u = torch.sqrt(dx_u * dx_u + sa0 * sa0 + 1e-12).clamp(0.4, 1.6)
        cos_u = torch.sqrt((1.0 - (sa0 / lm_u).clamp(max=0.90) ** 2).clamp(min=0.01))

        v_ce = (Ld / cos_u) * self._vel_buffer
        vn = (v_ce / (self.vmax_lopt_s * lo)).clamp(-0.95, 0.4)
        fv = _fv_curve(vn)
        a_eq = torch.zeros_like(L) if act is None else act.clamp(0.0, 1.0)

        # 8-step monotonic bisection on lm in [0.4, lm_u] for series-elastic force equilibrium f_T(lm) = f_M(lm).
        with torch.no_grad():
            if L.is_cuda and L.dtype == torch.float32:
                global _WP_IMP_READY
                if not _WP_IMP_READY:
                    wp.init()
                    _WP_IMP_READY = True
                lm_star, dl_t = _hill_bisect_fwd_op(
                    L, fv, a_eq, lm_u, lo, lts, sa0, self.tendon_eps0_vec, beta, ln_inv_beta
                )
            else:
                lo_b = torch.full_like(lm_u, 0.4)
                hi_b = lm_u
                for _ in range(8):
                    mid = 0.5 * (lo_b + hi_b)
                    cos_m = torch.sqrt((1.0 - (sa0 / mid).clamp(max=0.90) ** 2).clamp(min=0.01))
                    eps = (L - mid * lo * cos_m - lts) / lts
                    ft = torch.where(
                        eps > 0.0,
                        (beta * (torch.exp(((eps / eps0) * ln_inv_beta).clamp(max=3.5)) - 1.0)).clamp(max=2.5),
                        torch.zeros_like(eps),
                    )
                    fm = (a_eq * _fl_curve(mid) * fv + _fp_curve(mid)) * cos_m
                    too_low = ft > fm
                    lo_b = torch.where(too_low, mid, lo_b)
                    hi_b = torch.where(too_low, hi_b, mid)
                lm_star = 0.5 * (lo_b + hi_b)
                cos_s = torch.sqrt((1.0 - (sa0 / lm_star).clamp(max=0.90) ** 2).clamp(min=0.01))
                fm_s = (a_eq * _fl_curve(lm_star) * fv + _fp_curve(lm_star)) * cos_s
                dl_t = lts * self.tendon_coeff * torch.log1p((fm_s / beta).clamp(min=0.0))
        # Straight-through differentiable length sensitivity through L for smooth BPTT gradients.
        dx_d = (L - lts - dl_t).clamp(min=0.0) / lo
        lm_diff = torch.sqrt(dx_d * dx_d + sa0 * sa0 + 1e-12).clamp(0.4, 1.6)
        lm = lm_star + (lm_diff - lm_diff.detach())
        cos_a = torch.sqrt((1.0 - (sa0 / lm).clamp(max=0.90) ** 2).clamp(min=0.01))
        f_act_cap = self.f_max * _fl_curve(lm) * fv * cos_a
        f_pass = self.f_max * _fp_curve(lm) * cos_a
        return f_act_cap, f_pass

    def filter_theta(self, theta: torch.Tensor, prev_theta: torch.Tensor | None = None) -> torch.Tensor:
        """Apply optional first-order lag (tau_act) to impedance commands to prevent bang-bang strike transients."""
        if self.tau_act <= 0.0 or prev_theta is None:
            return theta
        beta = self.step_dt / (self.tau_act + self.step_dt)
        return prev_theta + beta * (theta - prev_theta)

    def _activation_box(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step-mean activation bounds [a_min, a_max] reachable from ``act`` over ``step_dt``."""
        a0 = act.clamp(0.0, 1.0)
        dt = self.step_dt
        tau_up = (self.muscle.tau_act * (0.5 + 1.5 * a0)).clamp(min=1e-6)
        tau_dn = (self.muscle.tau_deact / (0.5 + 1.5 * a0)).clamp(min=1e-6)
        w_up = 1.0 - (tau_up / dt) * (-torch.expm1(-dt / tau_up))
        w_dn = 1.0 - (tau_dn / dt) * (-torch.expm1(-dt / tau_dn))
        return a0, (a0 - w_dn * a0).clamp(0.0, 1.0), (a0 + w_up * (1.0 - a0)).clamp(0.0, 1.0)

    def __call__(
        self, S, f_next: torch.Tensor, theta: torch.Tensor, *, prev_theta: torch.Tensor | None = None,
        human_code: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute bounded muscle excitations ``u in [0, 1]^nm`` from state ``S``, frame ``f_next``, and ``theta``."""
        q, qd = S[4], S[5]
        theta = self.filter_theta(theta, prev_theta)
        raw_dq, raw_kp, raw_kd = theta.split(self.nq, dim=-1)
        q_eq = self.ref_q[f_next] + self.dq_max * torch.tanh(raw_dq)
        kp_base = self.kp0 * torch.exp(self.gain_log_range * torch.tanh(raw_kp))
        if self._has_ankle_kp_override:
            kp_unclipped = kp_base * self._ankle_kp_scale
            kp = torch.where(self._ankle_mask_bool, torch.minimum(kp_unclipped, self.kp_runtime_max), kp_base)
        else:
            kp_unclipped = kp_base
            kp = kp_base
        kd_base = self.kd0 * torch.exp(self.gain_log_range * torch.tanh(raw_kd))
        kd_unclipped = torch.where(self._ankle_mask_bool, kd_base * self._ankle_kd_scale, kd_base) if self._has_ankle_kd_override else kd_base
        kd = torch.minimum(kd_unclipped, self.kd_runtime_max)
        qd_control = qd[..., self.control]
        q_mid = q[..., self.control] + (0.5 * self.step_dt) * qd_control
        qd_err = (self.ref_qd[f_next] - qd_control) if self.ref_qd is not None else -qd_control
        tau_des = kp * (q_eq - q_mid) + kd * qd_err
        if self._ankle_telemetry_enabled and len(self.ankle_joint_indices) > 0:
            with torch.no_grad():
                idx = self._ankle_idx_t
                n_a = len(self.ankle_joint_indices)
                kp_a = kp.detach()[..., idx].reshape(-1, n_a)
                if kp_a.shape[0] > 0:
                    kp_raw_a = kp_unclipped.detach()[..., idx].reshape(-1, n_a)
                    kd_a = kd.detach()[..., idx].reshape(-1, n_a)
                    kd_raw_a = kd_unclipped.detach()[..., idx].reshape(-1, n_a)
                    raw_kp_a = raw_kp.detach()[..., idx].reshape(-1, n_a)
                    raw_kd_a = raw_kd.detach()[..., idx].reshape(-1, n_a)
                    tau_a = tau_des.detach()[..., idx].reshape(-1, n_a)
                    self._telem_count.add_(kp_a.shape[0])
                    self._telem_kp_sum.add_(kp_a.to(torch.float64).sum(dim=0))
                    self._telem_kp_sq_sum.add_((kp_a.to(torch.float64) ** 2).sum(dim=0))
                    self._telem_kp_min.copy_(torch.minimum(self._telem_kp_min, kp_a.amin(dim=0)))
                    self._telem_kp_max.copy_(torch.maximum(self._telem_kp_max, kp_a.amax(dim=0)))
                    self._telem_kd_sum.add_(kd_a.to(torch.float64).sum(dim=0))
                    self._telem_kd_raw_sum.add_(kd_raw_a.to(torch.float64).sum(dim=0))
                    self._telem_kd_max.copy_(torch.maximum(self._telem_kd_max, kd_a.amax(dim=0)))
                    self._telem_kd_cap_hits.add_((kd_raw_a >= self.kd_runtime_max[idx] - 1e-6).to(torch.float64).sum(dim=0))
                    self._telem_kp_zoh_hits.add_((kp_a >= self.kp_zoh_max[idx] - 1e-6).to(torch.float64).sum(dim=0))
                    self._telem_kp_cap_hits.add_((kp_raw_a >= self.kp_runtime_max[idx] - 1e-6).to(torch.float64).sum(dim=0))
                    self._telem_raw_kp_sum.add_(raw_kp_a.to(torch.float64).sum(dim=0))
                    self._telem_raw_kd_sum.add_(raw_kd_a.to(torch.float64).sum(dim=0))
                    self._telem_tau_des_abs_sum.add_(tau_a.abs().to(torch.float64).sum(dim=0))

        L, Ld, J_L = self.geo.length_moment_arms(q, qd)
        act_cur = S[6] if (len(S) > 6 and S[6] is not None) else None
        f_act, f_pass = self.hill_gains(L, Ld, act_cur)
        R = -J_L[..., self.control].transpose(-1, -2)  # positive when pulling tension produces +tau
        tau_pass = torch.matmul(R, f_pass.unsqueeze(-1)).squeeze(-1)
        tau_tgt = tau_des - tau_pass + self.dof_damping * qd_control

        Bn = (R * self.inv_scale.unsqueeze(-1)) * f_act.unsqueeze(-2)
        tn = tau_tgt * self.inv_scale
        reg, diagonal = self.reg_vec, self.register_eye
        if human_code is not None:
            reg = self.base_reg_vec * torch.exp(math.log(4) * torch.tanh(self.human_map @ human_code))
        u_co = None
        if self.cocontract_scale > 0.0:
            excess_kp = torch.relu(torch.tanh(raw_kp))
            u_co = (self.cocontract_scale * torch.matmul(excess_kp, self.co_basis)).clamp(0.0, 1.0)
        use_act = self.muscle is not None and len(S) > 6 and S[6] is not None
        if use_act:
            a0, lo, hi = self._activation_box(S[6])
            lo_eff = torch.minimum(hi, torch.maximum(lo, u_co)) if u_co is not None else lo
            u = a0.clamp(lo_eff, hi)
        else:
            if u_co is not None:
                lo_eff = u_co
                hi = torch.ones_like(u_co)
                u = u_co.clone()
            else:
                lo_eff, hi = 0.0, 1.0
                u = None

        lead = Bn.shape[:-2]
        D, M = Bn.shape[-2], Bn.shape[-1]
        B_flat = int(math.prod(lead)) if lead else 1
        if (
            Bn.is_cuda
            and Bn.dtype == torch.float32
            and B_flat > 0
            and D <= 32
            and M <= 128
            and 0 < self.pgd_iters <= 20
        ):
            Bn_f = Bn.reshape(B_flat, D, M)
            tn_f = tn.reshape(B_flat, D)
            if self.recruitment_knee_target > 0.0 and u_co is not None:
                g_extra = reg * (self.a_pref + u_co.reshape(B_flat, M))
            elif self.recruitment_knee_target > 0.0:
                g_extra = (reg * self.a_pref).unsqueeze(0).expand(B_flat, M)
            elif u_co is not None:
                g_extra = reg * u_co.reshape(B_flat, M)
            else:
                g_extra = Bn_f.new_zeros((B_flat, M))
            if u is None:
                u0_f = Bn_f.new_zeros((B_flat, M))
                lo_f = Bn_f.new_zeros((B_flat, M))
                hi_f = Bn_f.new_ones((B_flat, M))
            else:
                u0_f = u.reshape(B_flat, M)
                lo_f = lo_eff.reshape(B_flat, M)
                hi_f = hi.reshape(B_flat, M)
            u = _fista_qp_fwd_op(Bn_f, tn_f, reg, g_extra, u0_f, lo_f, hi_f, self.pgd_iters)[0].reshape(*lead, M)
        else:
            Bt = Bn.transpose(-1, -2)
            if human_code is not None:
                diagonal = torch.diag(reg)
            H = torch.matmul(Bt, Bn) + diagonal
            g = torch.matmul(Bt, tn.unsqueeze(-1)).squeeze(-1)
            if self.recruitment_knee_target > 0.0:
                g = g + reg * self.a_pref
            if u_co is not None:
                g = g + reg * u_co
            # Per-muscle Gershgorin majorization step size matches strong plantarflexors and weaker dorsiflexors alike.
            eta = 1.0 / H.abs().sum(-1).clamp(min=1e-4)
            if u is None:
                u = torch.zeros_like(g)
            y = u
            t_f = 1.0
            for _ in range(self.pgd_iters):
                grad = torch.matmul(H, y.unsqueeze(-1)).squeeze(-1) - g
                u_next = (y - eta * grad).clamp(lo_eff, hi)
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
                y = u_next + ((t_f - 1.0) / t_next) * (u_next - u)
                u, t_f = u_next, t_next
        if not use_act:
            return u
        return torch.where(
            u >= a0,
            a0 + (1.0 - a0) * (u - a0) / (hi - a0).clamp(min=1e-4),
            a0 + a0 * (u - a0) / (a0 - lo).clamp(min=1e-4),
        ).clamp(0.0, 1.0)

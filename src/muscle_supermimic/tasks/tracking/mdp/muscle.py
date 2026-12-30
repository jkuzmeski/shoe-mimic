"""MuJoCo's muscle activation dynamics (``mjDYN_MUSCLE``) over one control step, in torch + Warp.

The activation is the only actuator state of the plant, and its dynamics are known exactly
(Millard et al. 2013 time constants, as ``mju_muscleDynamics``), so the world model does not learn
them: this module integrates them with the simulator's own explicit-Euler substeps, both to label
transitions and inside imagined rollouts. It also returns the substep-mean activation, which is what
drives the muscle forces during the control step and is the world model's action input.
"""

from __future__ import annotations

import mujoco
import torch
import warp as wp

MJ_MINVAL = 1e-15
_WP_MINVAL = wp.constant(1.0e-15)
_WP_MAX_SUBSTEPS = 32
_WP_ACT_READY = False
_vec32f = wp.types.vector(_WP_MAX_SUBSTEPS, wp.float32)


def _act_warp_stream(dev, torch_dev):
    cur = torch.cuda.current_stream(torch_dev)
    return dev.stream if dev.has_stream and dev.stream.cuda_stream == cur.cuda_stream else wp.stream_from_torch(cur)


@wp.func
def _wp_act_substep(
    act: float, c: float, t_a: float, t_d: float, sm_raw: float, hard_switch: int
) -> tuple[float, float, float]:
    """One activation substep rate ``f = act_dot`` plus ``(df/dc, df/dact)``."""
    a = wp.clamp(act, 0.0, 1.0)
    da_dact = 1.0 if (act >= 0.0 and act <= 1.0) else 0.0
    scale = 0.5 + 1.5 * a
    tau_act = t_a * scale
    tau_deact = t_d / scale
    dtau_act_da = 1.5 * t_a
    dtau_deact_da = -1.5 * t_d / (scale * scale)
    dctrl = c - act
    if hard_switch != 0:
        if dctrl > 0.0:
            tau = tau_act
            dtau_dc = float(0.0)
            dtau_dact = dtau_act_da * da_dact
        else:
            tau = tau_deact
            dtau_dc = float(0.0)
            dtau_dact = dtau_deact_da * da_dact
    else:
        sm = wp.max(sm_raw, _WP_MINVAL)
        x_raw = dctrl / sm + 0.5
        x = wp.clamp(x_raw, 0.0, 1.0)
        s = x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
        ds_ddctrl = (30.0 * x * x * (x - 1.0) * (x - 1.0) / sm) if (x_raw > 0.0 and x_raw < 1.0) else 0.0
        diff_tau = tau_act - tau_deact
        tau = tau_deact + diff_tau * s
        dtau_dc = diff_tau * ds_ddctrl
        dtau_dact = (dtau_deact_da + (dtau_act_da - dtau_deact_da) * s) * da_dact - diff_tau * ds_ddctrl
    tau_c = wp.max(tau, _WP_MINVAL)
    mask_t = 1.0 if tau >= _WP_MINVAL else 0.0
    inv_tau = 1.0 / tau_c
    f = dctrl * inv_tau
    df_dc = (1.0 - f * dtau_dc * mask_t) * inv_tau
    df_dact = (-1.0 - f * dtau_dact * mask_t) * inv_tau
    return f, df_dc, df_dact


@wp.kernel
def _muscle_act_fwd_kernel(
    act_in: wp.array[float],
    ctrl_in: wp.array[float],
    tau_act: wp.array[float],
    tau_deact: wp.array[float],
    smooth: wp.array[float],
    act_lo: wp.array[float],
    act_hi: wp.array[float],
    M: int,
    substeps: int,
    dt: float,
    hard_switch: int,
    limited: int,
    act_out: wp.array[float],
    mean_out: wp.array[float],
):
    tid = wp.tid()
    m = tid - (tid // M) * M
    act = act_in[tid]
    c = wp.clamp(ctrl_in[tid], 0.0, 1.0)
    t_a = tau_act[m]
    t_d = tau_deact[m]
    sm = smooth[m]
    lo = act_lo[m]
    hi = act_hi[m]
    total = float(0.0)
    for _k in range(substeps):
        total = total + act
        f, _dc, _da = _wp_act_substep(act, c, t_a, t_d, sm, hard_switch)
        act = act + dt * f
        if limited != 0:
            act = wp.max(wp.min(act, hi), lo)
    act_out[tid] = act
    mean_out[tid] = total / float(substeps)


@wp.kernel
def _muscle_act_bwd_kernel(
    act_in: wp.array[float],
    ctrl_in: wp.array[float],
    g_act_out: wp.array[float],
    g_mean_out: wp.array[float],
    tau_act: wp.array[float],
    tau_deact: wp.array[float],
    smooth: wp.array[float],
    act_lo: wp.array[float],
    act_hi: wp.array[float],
    M: int,
    substeps: int,
    dt: float,
    hard_switch: int,
    limited: int,
    g_act_in: wp.array[float],
    g_ctrl_in: wp.array[float],
):
    tid = wp.tid()
    m = tid - (tid // M) * M
    act = act_in[tid]
    ctrl_raw = ctrl_in[tid]
    c = wp.clamp(ctrl_raw, 0.0, 1.0)
    t_a = tau_act[m]
    t_d = tau_deact[m]
    sm = smooth[m]
    lo = act_lo[m]
    hi = act_hi[m]

    hist = _vec32f()
    for k in range(substeps):
        hist[k] = act
        f, _dc, _da = _wp_act_substep(act, c, t_a, t_d, sm, hard_switch)
        act = act + dt * f
        if limited != 0:
            act = wp.max(wp.min(act, hi), lo)

    g_act = g_act_out[tid]
    g_mean_step = g_mean_out[tid] / float(substeps)
    g_c = float(0.0)
    for r in range(substeps):
        k = substeps - 1 - r
        ak = hist[k]
        f, df_dc, df_dact = _wp_act_substep(ak, c, t_a, t_d, sm, hard_switch)
        if limited != 0:
            u = ak + dt * f
            if u > lo and u < hi:
                dclamp = float(1.0)
            elif u == lo or u == hi:
                dclamp = float(0.5)
            else:
                dclamp = float(0.0)
            g_u = g_act * dclamp
        else:
            g_u = g_act
        g_c = g_c + g_u * dt * df_dc
        g_act = g_u * (1.0 + dt * df_dact) + g_mean_step

    g_act_in[tid] = g_act
    g_ctrl_in[tid] = g_c if (ctrl_raw >= 0.0 and ctrl_raw <= 1.0) else 0.0


@torch.library.custom_op("shoemimic::muscle_act_step_fwd", mutates_args=())
def _muscle_act_step_fwd_op(
    act: torch.Tensor,
    ctrl: torch.Tensor,
    tau_act: torch.Tensor,
    tau_deact: torch.Tensor,
    smooth: torch.Tensor,
    act_lo: torch.Tensor,
    act_hi: torch.Tensor,
    substeps: int,
    dt: float,
    hard_switch: bool,
    limited: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    act_c = act.float().contiguous()
    ctrl_c = ctrl.float().contiguous()
    M = tau_act.shape[0]
    n = act_c.numel()
    act_out = torch.empty_like(act_c)
    mean_out = torch.empty_like(act_c)
    dev = wp.device_from_torch(act_c.device)
    st = _act_warp_stream(dev, act_c.device)
    wf1 = lambda t: wp.from_torch(t.reshape(-1), dtype=wp.float32, requires_grad=False)
    wp.launch(
        _muscle_act_fwd_kernel,
        dim=n,
        inputs=[
            wf1(act_c), wf1(ctrl_c), wf1(tau_act), wf1(tau_deact), wf1(smooth), wf1(act_lo), wf1(act_hi),
            M, int(substeps), float(dt), int(hard_switch), int(limited),
            wf1(act_out), wf1(mean_out),
        ],
        stream=st,
        device=dev,
    )
    return act_out, mean_out


@_muscle_act_step_fwd_op.register_fake
def _(act, ctrl, tau_act, tau_deact, smooth, act_lo, act_hi, substeps, dt, hard_switch, limited):
    return act.new_empty(act.shape, dtype=torch.float32), act.new_empty(act.shape, dtype=torch.float32)


@torch.library.custom_op("shoemimic::muscle_act_step_bwd", mutates_args=())
def _muscle_act_step_bwd_op(
    act: torch.Tensor,
    ctrl: torch.Tensor,
    g_act_out: torch.Tensor,
    g_mean_out: torch.Tensor,
    tau_act: torch.Tensor,
    tau_deact: torch.Tensor,
    smooth: torch.Tensor,
    act_lo: torch.Tensor,
    act_hi: torch.Tensor,
    substeps: int,
    dt: float,
    hard_switch: bool,
    limited: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    act_c = act.float().contiguous()
    ctrl_c = ctrl.float().contiguous()
    ga_c = g_act_out.float().contiguous()
    gm_c = g_mean_out.float().contiguous()
    M = tau_act.shape[0]
    n = act_c.numel()
    g_act_in = torch.empty_like(act_c)
    g_ctrl_in = torch.empty_like(ctrl_c)
    dev = wp.device_from_torch(act_c.device)
    st = _act_warp_stream(dev, act_c.device)
    wf1 = lambda t: wp.from_torch(t.reshape(-1), dtype=wp.float32, requires_grad=False)
    wp.launch(
        _muscle_act_bwd_kernel,
        dim=n,
        inputs=[
            wf1(act_c), wf1(ctrl_c), wf1(ga_c), wf1(gm_c),
            wf1(tau_act), wf1(tau_deact), wf1(smooth), wf1(act_lo), wf1(act_hi),
            M, int(substeps), float(dt), int(hard_switch), int(limited),
            wf1(g_act_in), wf1(g_ctrl_in),
        ],
        stream=st,
        device=dev,
    )
    return g_act_in, g_ctrl_in


@_muscle_act_step_bwd_op.register_fake
def _(act, ctrl, g_act_out, g_mean_out, tau_act, tau_deact, smooth, act_lo, act_hi, substeps, dt, hard_switch, limited):
    return act.new_empty(act.shape, dtype=torch.float32), ctrl.new_empty(ctrl.shape, dtype=torch.float32)


def _muscle_act_setup_context(ctx, inputs, output):
    act, ctrl, tau_act, tau_deact, smooth, act_lo, act_hi, substeps, dt, hard_switch, limited = inputs
    ctx.save_for_backward(act, ctrl, tau_act, tau_deact, smooth, act_lo, act_hi)
    ctx.meta = (int(substeps), float(dt), bool(hard_switch), bool(limited))


def _muscle_act_autograd(ctx, g_act_out, g_mean_out):
    act, ctrl, tau_act, tau_deact, smooth, act_lo, act_hi = ctx.saved_tensors
    substeps, dt, hard_switch, limited = ctx.meta
    ga = g_act_out if g_act_out is not None else torch.zeros_like(act)
    gm = g_mean_out if g_mean_out is not None else torch.zeros_like(act)
    g_act, g_ctrl = _muscle_act_step_bwd_op(
        act, ctrl, ga, gm, tau_act, tau_deact, smooth, act_lo, act_hi, substeps, dt, hard_switch, limited
    )
    return g_act, g_ctrl, None, None, None, None, None, None, None, None, None


_muscle_act_step_fwd_op.register_autograd(_muscle_act_autograd, setup_context=_muscle_act_setup_context)


class MuscleActivation:
    def __init__(self, m: mujoco.MjModel, substeps: int, dt: float, device: str):
        assert (m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE).all()
        assert not m.actuator_actearly.any(), "actearly muscles use the next activation for force"
        assert (m.actuator_actnum == 1).all()
        prm = torch.tensor(m.actuator_dynprm[:, :3], dtype=torch.float32, device=device)
        self.tau_act, self.tau_deact, self.smooth = prm[:, 0].contiguous(), prm[:, 1].contiguous(), prm[:, 2].contiguous()
        self.hard_switch = bool((self.smooth < MJ_MINVAL).all())
        self.limited = bool(m.actuator_actlimited.any())
        rng = torch.tensor(m.actuator_actrange, dtype=torch.float32, device=device)
        self.act_lo = torch.where(torch.tensor(m.actuator_actlimited, device=device).bool(), rng[:, 0], -torch.inf).contiguous()
        self.act_hi = torch.where(torch.tensor(m.actuator_actlimited, device=device).bool(), rng[:, 1], torch.inf).contiguous()
        self.substeps, self.dt = substeps, dt

    def act_dot(self, ctrl: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        ctrl = ctrl.clamp(0, 1)
        a = act.clamp(0, 1)
        tau_act = self.tau_act * (0.5 + 1.5 * a)
        tau_deact = self.tau_deact / (0.5 + 1.5 * a)
        dctrl = ctrl - act
        if self.hard_switch:
            tau = torch.where(dctrl > 0, tau_act, tau_deact)
        else:  # mju_muscleDynamicsTimescale with a quintic sigmoid of width `smooth`
            x = (dctrl / self.smooth.clamp(min=MJ_MINVAL) + 0.5).clamp(0, 1)
            s = x * x * x * (3 * x * (2 * x - 5) + 10)
            tau = tau_deact + (tau_act - tau_deact) * s
        return dctrl / tau.clamp(min=MJ_MINVAL)

    def _step_torch(self, act: torch.Tensor, ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total = torch.zeros_like(act)
        for _ in range(self.substeps):
            total = total + act
            act = act + self.dt * self.act_dot(ctrl, act)
            if self.limited:
                act = torch.maximum(torch.minimum(act, self.act_hi), self.act_lo)
        return act, total / self.substeps

    def step(self, act: torch.Tensor, ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Activation after one control step under constant ``ctrl``, and its mean over the substeps
        (force at substep k uses the activation before that substep's integration)."""
        if act.is_cuda and act.dtype == torch.float32 and ctrl.dtype == torch.float32 and self.substeps <= _WP_MAX_SUBSTEPS:
            global _WP_ACT_READY
            if not _WP_ACT_READY:
                wp.init()
                _WP_ACT_READY = True
            return _muscle_act_step_fwd_op(
                act, ctrl, self.tau_act, self.tau_deact, self.smooth, self.act_lo, self.act_hi,
                self.substeps, self.dt, self.hard_switch, self.limited,
            )
        return self._step_torch(act, ctrl)

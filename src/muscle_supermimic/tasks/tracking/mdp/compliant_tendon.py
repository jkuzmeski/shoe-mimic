"""Real-time series-elastic compliant tendon physics for MuJoCo-Warp (CUDA-graph safe).

Replaces MuJoCo's rigid-tendon muscle force (while preserving ``mjDYN_MUSCLE`` Millard activation
dynamics) with a per-substep Warp kernel integrating normalized muscle fiber length ``l_m_norm``
under Hill force-velocity equilibrium against a Rajagopal (2016) / De Groote-Fregly (2016)
nonlinear elastic series tendon. Tendon forces ``-F_T`` are applied through MuJoCo's exact sparse
tendon Jacobian ``ten_J`` into ``qfrc_applied``.
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp

from .metabolics import (
    PLANTARFLEXOR_BASES,
    TENDON_STRAIN_AT_FMAX,
    TENDON_TOE_BETA,
    VMAX_OPENSIM_LOPT_S,
    extract_muscle_params,
    resolve_tendon_strain_at_fmax,
    strip_side,
)


@wp.func
def _fl_curve(ln: float) -> float:
    """Smooth active force-length curve (matches MuJoCo's mju_muscleGainLength for lmin=0.5, lmax=1.6)."""
    if ln <= 0.5 or ln >= 1.9:
        return 0.0
    if ln <= 0.75:
        x = (ln - 0.5) / 0.25
        return 0.5 * x * x
    if ln <= 1.3:
        x = (1.0 - ln) / 0.25 if ln <= 1.0 else (ln - 1.0) / 0.30
        return wp.max(1.0 - 0.5 * x * x, 0.0)
    x = (1.9 - ln) / 0.6
    return 0.5 * x * x


@wp.func
def _fp_curve(ln: float) -> float:
    """Rajagopal (2016) / Thelen (2003) passive fiber force-length curve (k_PE=4, eps_0^M=0.6)."""
    if ln <= 1.0:
        return 0.0
    if ln <= 1.6:
        return (wp.exp(4.0 * (ln - 1.0) / 0.6) - 1.0) / 53.598150033144236
    return 1.0 + 6.791038 * (ln - 1.6)


@wp.func
def _fv_curve(vn: float) -> float:
    """Smooth Hill force-velocity curve (vn in [-1, 1], negative = shortening)."""
    if vn <= -1.0:
        return 0.0
    if vn <= 0.0:
        t = vn + 1.0
        return t * t
    if vn <= 0.4:
        t = 0.4 - vn
        return 1.4 - (t * t) / 0.4
    return 1.4


@wp.func
def _pennation_cos(lm: float, sin_a0: float) -> float:
    """Constant-volume pennation cosine cos(alpha(lm)) for h = l_opt * sin(alpha_0) = const."""
    sin_a = wp.min(sin_a0 / wp.max(lm, 0.4), 0.90)
    return wp.sqrt(wp.max(1.0 - sin_a * sin_a, 0.01))


@wp.kernel
def _reset_fiber_length_ids(
    env_ids: wp.array[int],
    ten_length: wp.array2d[float],
    trn_id: wp.array[int],
    l_opt: wp.array[float],
    l_t_slack: wp.array[float],
    sin_alpha0: wp.array[float],
    l_m_norm: wp.array2d[float],
):
    idx, m = wp.tid()
    w = env_ids[idx]
    t = trn_id[m]
    dx = wp.max(ten_length[w, t] - l_t_slack[m], 0.0) / wp.max(l_opt[m], 1.0e-4)
    sa0 = sin_alpha0[m]
    lm = wp.sqrt(dx * dx + sa0 * sa0)
    l_m_norm[w, m] = wp.clamp(lm, 0.5, 1.3)


@wp.kernel
def _reset_fiber_length_masked(
    mask: wp.array[wp.bool],
    ten_length: wp.array2d[float],
    trn_id: wp.array[int],
    l_opt: wp.array[float],
    l_t_slack: wp.array[float],
    sin_alpha0: wp.array[float],
    l_m_norm: wp.array2d[float],
):
    w, m = wp.tid()
    if mask[w]:
        t = trn_id[m]
        dx = wp.max(ten_length[w, t] - l_t_slack[m], 0.0) / wp.max(l_opt[m], 1.0e-4)
        sa0 = sin_alpha0[m]
        lm = wp.sqrt(dx * dx + sa0 * sa0)
        l_m_norm[w, m] = wp.clamp(lm, 0.5, 1.3)


@wp.kernel
def _step_compliant_tendons(
    ten_length: wp.array2d[float],
    ten_J: wp.array2d[float],
    ten_J_rowadr: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_colind: wp.array[int],
    trn_id: wp.array[int],
    act: wp.array2d[float],
    f_max: wp.array[float],
    l_opt: wp.array[float],
    l_t_slack: wp.array[float],
    sin_alpha0: wp.array[float],
    dt: float,
    vmax: float,
    eps0: wp.array[float],
    beta: float,
    ln_inv_beta: float,
    fiber_damping: float,
    l_m_norm: wp.array2d[float],
    qfrc_applied: wp.array2d[float],
    actuator_force: wp.array2d[float],
    step_v_fiber: wp.array2d[float],
    step_f_tendon: wp.array2d[float],
    inv_decimation: float,
):
    w, m = wp.tid()
    t = trn_id[m]
    L_mtu = ten_length[w, t]
    a = wp.clamp(act[w, m], 0.0, 1.0)
    lm = l_m_norm[w, m]
    lo = l_opt[m]
    lts = l_t_slack[m]
    cos_a = _pennation_cos(lm, sin_alpha0[m])

    # 1. Series-elastic tendon strain and force (zero when slack), with constant-volume pennation.
    l_t = L_mtu - lm * lo * cos_a
    eps = (l_t - lts) / wp.max(lts, 1.0e-4)
    f_t_norm = float(0.0)
    if eps > 0.0:
        arg = wp.min((eps / eps0[m]) * ln_inv_beta, 3.5)
        f_t_norm = wp.min(beta * (wp.exp(arg) - 1.0), 2.5)
    f_t = f_max[m] * f_t_norm

    # 2. Hill force-velocity equilibrium along fiber axis: (a * fl * fv + fp + b * v) * cos(alpha) = f_t_norm.
    afl = a * _fl_curve(lm)
    rhs = (f_t_norm / cos_a) - _fp_curve(lm)
    v_lo = float(-1.0)
    v_hi = float(1.0)
    # 7 bisection steps on [-1, 1] -> < 0.008 resolution, strictly monotonic & branch-safe.
    for _ in range(7):
        v_mid = 0.5 * (v_lo + v_hi)
        g_mid = afl * _fv_curve(v_mid) + fiber_damping * v_mid - rhs
        if g_mid < 0.0:
            v_lo = v_mid
        else:
            v_hi = v_mid
    v_n = 0.5 * (v_lo + v_hi)

    # 3. Integrate normalized fiber length.
    v_fiber = v_n * vmax * lo  # [m/s], negative = shortening
    lm_new = wp.clamp(lm + dt * vmax * v_n, 0.4, 1.6)
    l_m_norm[w, m] = lm_new

    # 4. Apply tendon pulling force (-f_t) through MuJoCo's sparse tendon Jacobian ten_J (row t = trn_id[m]).
    actuator_force[w, m] = -f_t
    step_v_fiber[w, m] = step_v_fiber[w, m] + v_fiber * inv_decimation
    step_f_tendon[w, m] = step_f_tendon[w, m] + f_t * inv_decimation
    if f_t > 0.0:
        adr = ten_J_rowadr[t]
        nnz = ten_J_rownnz[t]
        neg_ft = -f_t
        for k in range(nnz):
            idx = adr + k
            dof = ten_J_colind[idx]
            wp.atomic_add(qfrc_applied, w, dof, neg_ft * ten_J[w, idx])


class CompliantTendonPhysics:
    """Manages series-elastic tendon fiber-length state and force injection in MuJoCo-Warp."""

    def __init__(
        self,
        sim,
        model: mujoco.MjModel,
        *,
        decimation: int,
        dt: float | None = None,
        strain_at_fmax: float = TENDON_STRAIN_AT_FMAX,
        plantarflexor_strain_at_fmax: float | None = None,
        toe_beta: float = TENDON_TOE_BETA,
        vmax_lopt_s: float = VMAX_OPENSIM_LOPT_S,
        fiber_damping: float = 0.05,
    ):
        self.sim = sim
        self.nworld = int(sim.wp_data.ten_length.shape[0])
        self.nm = int(model.nu)
        sim_mj_model = getattr(sim, "mj_model", None)
        if dt is not None:
            self.dt = float(dt)
        elif sim_mj_model is not None:
            self.dt = float(sim_mj_model.opt.timestep)
        else:
            self.dt = float(model.opt.timestep)
        self.inv_decimation = 1.0 / max(int(decimation), 1)
        self.base_eps0 = float(strain_at_fmax)
        self.eps0 = float(strain_at_fmax)
        self.beta = float(toe_beta)
        self.ln_inv_beta = float(math.log1p(1.0 / self.beta))
        self.vmax = float(vmax_lopt_s)
        self.fiber_damping = float(fiber_damping)
        self.device = sim.wp_device
        torch_dev = str(sim.device)

        params = extract_muscle_params(model)
        self.muscle_names = params.names
        self.plantarflexor_muscle_names = tuple(
            n for n in params.names if strip_side(n) in set(PLANTARFLEXOR_BASES)
        )
        pen = params.pennation_angle_rad if params.pennation_angle_rad is not None else np.zeros(self.nm)
        sin_a0 = np.sin(pen)
        l_t_slack = np.maximum(params.l_t_slack, 0.02)
        eps0_vec = resolve_tendon_strain_at_fmax(
            params.names,
            base_strain_at_fmax=self.base_eps0,
            plantarflexor_strain_at_fmax=plantarflexor_strain_at_fmax,
        )
        self.plantarflexor_eps0 = (
            None if plantarflexor_strain_at_fmax is None else float(plantarflexor_strain_at_fmax)
        )

        self.trn_id_wp = wp.array(model.actuator_trnid[:, 0].astype(np.int32), dtype=wp.int32, device=self.device)
        self.f_max_wp = wp.array(params.f_max.astype(np.float32), dtype=float, device=self.device)
        self.l_opt_wp = wp.array(params.l_opt.astype(np.float32), dtype=float, device=self.device)
        self.l_t_slack_wp = wp.array(l_t_slack.astype(np.float32), dtype=float, device=self.device)
        self.sin_alpha0_wp = wp.array(sin_a0.astype(np.float32), dtype=float, device=self.device)
        self.eps0_vec_wp = wp.array(eps0_vec.astype(np.float32), dtype=float, device=self.device)
        self.l_m_norm_wp = wp.ones((self.nworld, self.nm), dtype=float, device=self.device)
        self.step_v_fiber_wp = wp.zeros((self.nworld, self.nm), dtype=float, device=self.device)
        self.step_f_tendon_wp = wp.zeros((self.nworld, self.nm), dtype=float, device=self.device)

        self.eps0_vec = wp.to_torch(self.eps0_vec_wp)
        self.l_m_norm = wp.to_torch(self.l_m_norm_wp)
        self.step_v_fiber = wp.to_torch(self.step_v_fiber_wp)
        self.step_f_tendon = wp.to_torch(self.step_f_tendon_wp)
        self._qfrc_applied = wp.to_torch(sim.wp_data.qfrc_applied)
        self._reset_mask = torch.zeros(self.nworld, dtype=torch.bool, device=torch_dev)
        self._reset_mask_wp = wp.from_torch(self._reset_mask, dtype=wp.bool)

        # Disable MuJoCo's built-in rigid-tendon force on GPU (keep mjDYN_MUSCLE activation dynamics!).
        gainprm = wp.to_torch(sim.wp_model.actuator_gainprm)
        biasprm = wp.to_torch(sim.wp_model.actuator_biasprm)
        gainprm[..., 2].zero_()
        biasprm[..., 2].zero_()

    def set_plantarflexor_strain_at_fmax(self, plantarflexor_strain_at_fmax: float | None = None) -> dict:
        """Apply or clear an opt-in plantarflexor tendon strain at F_max override in-place (CUDA-graph safe)."""
        eps0_vec = resolve_tendon_strain_at_fmax(
            self.muscle_names,
            base_strain_at_fmax=self.base_eps0,
            plantarflexor_strain_at_fmax=plantarflexor_strain_at_fmax,
        )
        self.eps0_vec.copy_(torch.as_tensor(eps0_vec, dtype=torch.float32, device=self.eps0_vec.device))
        self.plantarflexor_eps0 = (
            None if plantarflexor_strain_at_fmax is None else float(plantarflexor_strain_at_fmax)
        )
        return {
            "base_eps0": self.base_eps0,
            "plantarflexor_eps0": self.plantarflexor_eps0,
            "plantarflexor_count": len(self.plantarflexor_muscle_names),
            "plantarflexor_muscles": list(self.plantarflexor_muscle_names),
        }

    def begin_step(self) -> None:
        self.step_v_fiber.zero_()
        self.step_f_tendon.zero_()

    def reset(
        self,
        ids: torch.Tensor,
        *,
        masked: bool = False,
        scoped: bool = False,
        sync_tendons: bool = True,
    ) -> None:
        m, d = self.sim.wp_model, self.sim.wp_data
        stream = (
            nullcontext()
            if scoped
            else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.l_m_norm.device)))
        )
        with stream:
            if sync_tendons:
                mjwarp.kinematics(m, d)
                mjwarp.tendon(m, d)
            if masked:
                self._reset_mask.copy_(ids)
                wp.launch(
                    _reset_fiber_length_masked,
                    (self.nworld, self.nm),
                    inputs=[
                        self._reset_mask_wp, d.ten_length, self.trn_id_wp, self.l_opt_wp, self.l_t_slack_wp,
                        self.sin_alpha0_wp,
                    ],
                    outputs=[self.l_m_norm_wp],
                    device=self.device,
                )
            else:
                ids_i32 = ids.to(dtype=torch.int32).contiguous()
                if ids_i32.numel() == 0:
                    return
                wp.launch(
                    _reset_fiber_length_ids,
                    (int(ids_i32.numel()), self.nm),
                    inputs=[
                        wp.from_torch(ids_i32, dtype=wp.int32), d.ten_length, self.trn_id_wp, self.l_opt_wp,
                        self.l_t_slack_wp, self.sin_alpha0_wp,
                    ],
                    outputs=[self.l_m_norm_wp],
                    device=self.device,
                )

    def clear_qfrc(self) -> None:
        self._qfrc_applied.zero_()

    def apply(self, *, scoped: bool = False, sync_tendons: bool = True, clear_qfrc: bool = True) -> None:
        m, d = self.sim.wp_model, self.sim.wp_data
        stream_scope = (
            nullcontext() if scoped else wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.l_m_norm.device)))
        )
        with stream_scope:
            if clear_qfrc:
                self._qfrc_applied.zero_()
            if sync_tendons:
                mjwarp.kinematics(m, d)
                mjwarp.tendon(m, d)
            wp.launch(
                _step_compliant_tendons,
                (self.nworld, self.nm),
                inputs=[
                    d.ten_length,
                    d.ten_J,
                    m.ten_J_rowadr,
                    m.ten_J_rownnz,
                    m.ten_J_colind,
                    self.trn_id_wp,
                    d.act,
                    self.f_max_wp,
                    self.l_opt_wp,
                    self.l_t_slack_wp,
                    self.sin_alpha0_wp,
                    self.dt,
                    self.vmax,
                    self.eps0_vec_wp,
                    self.beta,
                    self.ln_inv_beta,
                    self.fiber_damping,
                    self.l_m_norm_wp,
                    d.qfrc_applied,
                    d.actuator_force,
                    self.step_v_fiber_wp,
                    self.step_f_tendon_wp,
                    self.inv_decimation,
                ],
                device=self.device,
            )

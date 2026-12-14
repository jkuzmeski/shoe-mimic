"""Differentiable per-joint impedance layer mapped onto Hill-type muscles (ImpedanceMimic)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.metabolics import (
    TENDON_STRAIN_AT_FMAX,
    TENDON_TOE_BETA,
    VMAX_OPENSIM_LOPT_S,
    extract_muscle_params,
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


def _strip_side_suffix(name: str) -> str:
    """Remove only a trailing bilateral side suffix (``_r`` or ``_l``)."""
    return name[:-2] if name.endswith(("_r", "_l")) else name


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

        params = extract_muscle_params(model) if (self.compliant_tendons or self.metabolic_reg) else None
        if self.compliant_tendons:
            assert params is not None
            pen = params.pennation_angle_rad if params.pennation_angle_rad is not None else np.zeros(self.nm)
            self.f_max = torch.as_tensor(params.f_max, dtype=torch.float32, device=device)
            self.l_opt = torch.as_tensor(params.l_opt, dtype=torch.float32, device=device).clamp(min=1e-4)
            self.l_t_slack = torch.as_tensor(np.maximum(params.l_t_slack, 0.02), dtype=torch.float32, device=device)
            self.sin_alpha0 = torch.as_tensor(np.sin(pen), dtype=torch.float32, device=device)
            self.tendon_eps0 = float(TENDON_STRAIN_AT_FMAX)
            self.tendon_beta = float(TENDON_TOE_BETA)
            self.tendon_ln_inv_beta = float(math.log1p(1.0 / self.tendon_beta))
            self.tendon_coeff = self.tendon_eps0 / self.tendon_ln_inv_beta
            self.vmax_lopt_s = float(VMAX_OPENSIM_LOPT_S)
            # Series-elastic tendon buffering factor: long tendons absorb part of MTU velocity.
            self._vel_buffer = 1.0 / (1.0 + 3.0 * (self.l_t_slack * self.tendon_eps0) / self.l_opt)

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
        self.muscle_names = tuple(kin.info.muscle_names)
        bases = tuple(_strip_side_suffix(name) for name in self.muscle_names)
        knee_set = set(KNEE_RECRUITMENT_BASES)
        bi_set = set(BIARTICULAR_RECRUITMENT_BASES)
        self.knee_mask = torch.tensor([1.0 if b in knee_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.bi_mask = torch.tensor([1.0 if b in bi_set else 0.0 for b in bases], dtype=torch.float32, device=device)
        self.knee_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in knee_set)
        self.bi_muscle_names = tuple(n for n, b in zip(self.muscle_names, bases, strict=True) if b in bi_set)
        self.set_recruitment_preferences(
            knee_target=recruitment_knee_target,
            bi_multiplier=recruitment_bi_multiplier,
        )

    def set_recruitment_preferences(self, knee_target: float = 0.0, bi_multiplier: float = 1.0) -> None:
        """Apply soft knee activation target ``k`` and two-joint weight multiplier ``b`` from immutable base weights."""
        k, b = float(knee_target), float(bi_multiplier)
        if not (np.isfinite(k) and 0.0 <= k <= 1.0):
            raise ValueError(f"recruitment_knee_target must be finite and in [0, 1], got {knee_target}")
        if not (np.isfinite(b) and b > 0.0):
            raise ValueError(f"recruitment_bi_multiplier must be finite and > 0, got {bi_multiplier}")
        self.recruitment_knee_target = k
        self.recruitment_bi_multiplier = b
        self.reg_vec = self.base_reg_vec if b == 1.0 else self.base_reg_vec * (1.0 + (b - 1.0) * self.bi_mask)
        self.register_eye = torch.diag(self.reg_vec)
        self.a_pref = k * self.knee_mask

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
        eps0, beta, ln_inv_beta = self.tendon_eps0, self.tendon_beta, self.tendon_ln_inv_beta
        dx_u = (L - lts).clamp(min=0.0) / lo
        lm_u = torch.sqrt(dx_u * dx_u + sa0 * sa0 + 1e-12).clamp(0.4, 1.6)
        cos_u = torch.sqrt((1.0 - (sa0 / lm_u).clamp(max=0.90) ** 2).clamp(min=0.01))

        v_ce = (Ld / cos_u) * self._vel_buffer
        vn = (v_ce / (self.vmax_lopt_s * lo)).clamp(-0.95, 0.4)
        fv = _fv_curve(vn)
        a_eq = torch.zeros_like(L) if act is None else act.clamp(0.0, 1.0)

        # 8-step monotonic bisection on lm in [0.4, lm_u] for series-elastic force equilibrium f_T(lm) = f_M(lm).
        lo_b = torch.full_like(lm_u, 0.4)
        hi_b = lm_u
        with torch.no_grad():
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
        # Straight-through differentiable length sensitivity through L for smooth BPTT gradients.
        cos_s = torch.sqrt((1.0 - (sa0 / lm_star).clamp(max=0.90) ** 2).clamp(min=0.01))
        fm_s = (a_eq * _fl_curve(lm_star) * fv + _fp_curve(lm_star)) * cos_s
        dl_t = lts * self.tendon_coeff * torch.log1p((fm_s / beta).clamp(min=0.0))
        dx_d = (L - lts - dl_t.detach()).clamp(min=0.0) / lo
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
        self, S, f_next: torch.Tensor, theta: torch.Tensor, *, prev_theta: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute bounded muscle excitations ``u in [0, 1]^nm`` from state ``S``, frame ``f_next``, and ``theta``."""
        q, qd = S[4], S[5]
        theta = self.filter_theta(theta, prev_theta)
        raw_dq, raw_kp, raw_kd = theta.split(self.nq, dim=-1)
        q_eq = self.ref_q[f_next] + self.dq_max * torch.tanh(raw_dq)
        kp = self.kp0 * torch.exp(self.gain_log_range * torch.tanh(raw_kp))
        kd = torch.minimum(self.kd0 * torch.exp(self.gain_log_range * torch.tanh(raw_kd)), self.kd_runtime_max)
        qd_control = qd[..., self.control]
        q_mid = q[..., self.control] + (0.5 * self.step_dt) * qd_control
        qd_err = (self.ref_qd[f_next] - qd_control) if self.ref_qd is not None else -qd_control
        tau_des = kp * (q_eq - q_mid) + kd * qd_err

        L, Ld, J_L = self.geo.length_moment_arms(q, qd)
        act_cur = S[6] if (len(S) > 6 and S[6] is not None) else None
        f_act, f_pass = self.hill_gains(L, Ld, act_cur)
        R = -J_L[..., self.control].transpose(-1, -2)  # positive when pulling tension produces +tau
        tau_pass = torch.matmul(R, f_pass.unsqueeze(-1)).squeeze(-1)
        tau_tgt = tau_des - tau_pass + self.dof_damping * qd_control

        Bn = (R * self.inv_scale.unsqueeze(-1)) * f_act.unsqueeze(-2)
        tn = tau_tgt * self.inv_scale
        Bt = Bn.transpose(-1, -2)
        H = torch.matmul(Bt, Bn) + self.register_eye
        g = torch.matmul(Bt, tn.unsqueeze(-1)).squeeze(-1)
        if self.recruitment_knee_target > 0.0:
            g = g + self.reg_vec * self.a_pref
        u_co = None
        if self.cocontract_scale > 0.0:
            excess_kp = torch.relu(torch.tanh(raw_kp))
            u_co = (self.cocontract_scale * torch.matmul(excess_kp, self.co_basis)).clamp(0.0, 1.0)
            g = g + self.reg_vec * u_co
        # Per-muscle Gershgorin majorization step size matches strong plantarflexors and weaker dorsiflexors alike.
        eta = 1.0 / H.abs().sum(-1).clamp(min=1e-4)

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

"""Hogan equilibrium-angle impedance layer with unanchoring curriculum and Hill-muscle allocation."""

from __future__ import annotations

import math
from typing import Literal

import mujoco
import numpy as np
import torch

from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

from .habitual_path import HabitualMotionPath


class GenerativeImpedanceMapper:
    """Map policy impedance parameters ``(delta_q, alpha_kp, alpha_kd)`` to muscle excitations ``u in [0, 1]^nm``.

    Implements Hogan's equilibrium-point impedance law ``tau = K_p (q_eq - q) + K_d (qd_eq - qd)`` with an
    unanchoring curriculum ``unanchor_alpha in [0, 1]``:

    * At ``alpha = 0``, ``q_eq`` is anchored to the reference clip ``ref_q[f_next]`` so the runner starts stable.
    * As ``alpha -> 1``, ``q_eq`` smoothly unanchors to either the neutral joint mid-range (pure equilibrium-angle
      control) or Nigg's phase-averaged Habitual Motion Path ``hmp``, with optional Hogan virtual trajectory
      velocity ``qd_eq = (q_eq - prev_q_eq) / dt``.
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
        tau_act: float = 0.05,
        omega_n: float = 15.0,
        zeta: float = 0.9,
        tau_cap_frac: float = 0.12,
        dq_max: float = 0.5,
        dq_max_hmp: float = 0.75,
        gain_log_range: float = 1.8,
        reg: float = 1e-2,
        pgd_iters: int = 8,
        passive_joints: tuple[str, ...] = (),
        hmp: HabitualMotionPath | None = None,
        unanchor_alpha: float = 0.0,
        unanchor_target: Literal["neutral", "hmp"] = "neutral",
        virtual_vel: bool = True,
    ):
        control = [i for i, name in enumerate(kin.info.indep_names) if name not in passive_joints]
        self.control = torch.as_tensor(control, device=device) if passive_joints else slice(None)
        self.geo, self.muscle, self.hmp = geo, muscle, hmp
        self.ref_q = ref_q[..., self.control]
        self.ref_qd = ref_qd[..., self.control] if ref_qd is not None else None
        self.nq, self.nm = len(control), geo.num_muscles
        self.step_dt = float(step_dt)
        self.tau_act = float(tau_act)
        self.dq_max = float(dq_max)
        self.dq_max_hmp = float(dq_max_hmp)
        self.gain_log_range = float(gain_log_range)
        self.pgd_iters = int(pgd_iters)
        self.unanchor_target = unanchor_target
        self.virtual_vel = bool(virtual_vel)
        self.unanchor_alpha = torch.tensor(float(unanchor_alpha), dtype=torch.float32, device=device)

        self.theta_dim = 3 * self.nq
        self.has_theta_state = self.tau_act > 0.0
        self.state_dim = (self.theta_dim if self.has_theta_state else 0) + (self.nq + 1 if self.virtual_vel else 0)

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        M = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, data, M)
        jnt_ids = np.array([int(kin.info.indep_ids[i]) for i in control], dtype=np.int64)
        dofs = np.array([int(model.jnt_dofadr[j]) for j in jnt_ids], dtype=np.int64)
        I_diag = torch.as_tensor(np.diag(M)[dofs], dtype=torch.float32, device=device)
        self.dof_damping = torch.as_tensor(model.dof_damping[dofs], dtype=torch.float32, device=device)

        q0 = torch.as_tensor(
            model.qpos0[np.array([int(model.jnt_qposadr[j]) for j in kin.info.indep_ids])],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        q_neutral = q0[0, self.control].clone()
        dq_free = np.full(self.nq, max(self.dq_max, 1.5), dtype=np.float32)
        for k, j in enumerate(jnt_ids):
            if model.jnt_limited[j]:
                lo_j, hi_j = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
                q_neutral[k] = 0.5 * (lo_j + hi_j)
                dq_free[k] = float(np.clip(0.5 * (hi_j - lo_j), self.dq_max, 2.0))
        self.q_neutral = q_neutral
        self.dq_max_free = torch.as_tensor(dq_free, dtype=torch.float32, device=device)

        with torch.no_grad():
            L0, Ld0, J0 = geo.length_moment_arms(q0, torch.zeros_like(q0))
            f_act0, _ = geo.hill_gains(L0, Ld0)
            tau_cap = ((-J0[0][..., self.control].transpose(0, 1)) * f_act0[0]).abs().sum(-1)

        self.kp0 = torch.maximum((omega_n ** 2) * I_diag, tau_cap_frac * tau_cap)
        self.kd0 = 2.0 * zeta * torch.sqrt(self.kp0 * I_diag.clamp(min=0.05))
        self.inv_scale = 1.0 / tau_cap.clamp(min=20.0)
        self.register_eye = reg * torch.eye(self.nm, dtype=torch.float32, device=device)

    def set_unanchor_alpha(self, alpha: float) -> None:
        """Update unanchoring progress in [0, 1] in-place (CUDA-graph safe)."""
        self.unanchor_alpha.fill_(float(max(0.0, min(1.0, alpha))))

    def filter_theta(self, theta: torch.Tensor, prev_theta: torch.Tensor | None = None) -> torch.Tensor:
        """Apply optional first-order lag (tau_act) to impedance commands to prevent bang-bang strike transients."""
        if self.tau_act <= 0.0 or prev_theta is None:
            return theta
        beta = self.step_dt / (self.tau_act + self.step_dt)
        return prev_theta + beta * (theta - prev_theta)

    def _unpack_state(
        self, imp_state: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if imp_state is None or self.state_dim == 0:
            return None, None, None
        off = 0
        prev_theta = None
        if self.has_theta_state:
            prev_theta = imp_state[..., : self.theta_dim]
            off = self.theta_dim
        if not self.virtual_vel:
            return prev_theta, None, None
        prev_q_eq = imp_state[..., off : off + self.nq]
        valid = imp_state[..., off + self.nq : off + self.nq + 1]
        return prev_theta, prev_q_eq, valid

    def _pack_state(self, theta: torch.Tensor, q_eq: torch.Tensor) -> torch.Tensor | None:
        if self.state_dim == 0:
            return None
        parts = []
        if self.has_theta_state:
            parts.append(theta)
        if self.virtual_vel:
            parts.append(q_eq)
            parts.append(torch.ones_like(q_eq[..., :1]))
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def equilibrium_targets(
        self,
        f_next: torch.Tensor,
        raw_dq: torch.Tensor,
        prev_q_eq: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Hogan virtual equilibrium angle ``q_eq`` and velocity ``qd_eq``."""
        alpha = self.unanchor_alpha
        if self.unanchor_target == "hmp" and self.hmp is not None:
            q_hmp, qd_hmp, _ = self.hmp.sample_at_frame(f_next)
            q_free = q_hmp[..., self.control]
            qd_free_base = qd_hmp[..., self.control]
            dq_free = self.dq_max_hmp
        else:
            q_free = self.q_neutral
            qd_free_base = None
            dq_free = self.dq_max_free

        q_anchor = (1.0 - alpha) * self.ref_q[f_next] + alpha * q_free
        dq_amp = (1.0 - alpha) * self.dq_max + alpha * dq_free
        q_eq = q_anchor + dq_amp * torch.tanh(raw_dq)

        if self.virtual_vel and prev_q_eq is not None and valid is not None:
            qd_free = ((q_eq - prev_q_eq) / self.step_dt).clamp(-15.0, 15.0) * valid
        elif qd_free_base is not None:
            qd_free = qd_free_base
        else:
            qd_free = torch.zeros_like(q_eq)

        qd_ref = self.ref_qd[f_next] if self.ref_qd is not None else torch.zeros_like(q_eq)
        qd_eq = (1.0 - alpha) * qd_ref + alpha * qd_free
        return q_eq, qd_eq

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
        self,
        S,
        f_next: torch.Tensor,
        theta: torch.Tensor,
        *,
        prev_theta: torch.Tensor | None = None,
        imp_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Compute bounded muscle excitations ``u in [0, 1]^nm`` from state ``S``, frame ``f_next``, and ``theta``."""
        q, qd = S[4], S[5]
        if imp_state is not None:
            st_theta, prev_q_eq, valid = self._unpack_state(imp_state)
            if prev_theta is None:
                prev_theta = st_theta
        else:
            prev_q_eq, valid = None, None
        theta = self.filter_theta(theta, prev_theta)
        raw_dq, raw_kp, raw_kd = theta.split(self.nq, dim=-1)
        q_eq, qd_eq = self.equilibrium_targets(f_next, raw_dq, prev_q_eq, valid)
        kp = self.kp0 * torch.exp(self.gain_log_range * torch.tanh(raw_kp))
        kd = self.kd0 * torch.exp(self.gain_log_range * torch.tanh(raw_kd))
        qd_control = qd[..., self.control]
        q_mid = q[..., self.control] + (0.5 * self.step_dt) * qd_control
        tau_des = kp * (q_eq - q_mid) + kd * (qd_eq - qd_control)

        L, Ld, J_L = self.geo.length_moment_arms(q, qd)
        f_act, f_pass = self.geo.hill_gains(L, Ld)
        R = -J_L[..., self.control].transpose(-1, -2)  # positive when pulling tension produces +tau
        tau_pass = torch.matmul(R, f_pass.unsqueeze(-1)).squeeze(-1)
        tau_tgt = tau_des - tau_pass + self.dof_damping * qd_control

        Bn = (R * self.inv_scale.unsqueeze(-1)) * f_act.unsqueeze(-2)
        tn = tau_tgt * self.inv_scale
        Bt = Bn.transpose(-1, -2)
        H = torch.matmul(Bt, Bn) + self.register_eye
        g = torch.matmul(Bt, tn.unsqueeze(-1)).squeeze(-1)
        eta = 1.0 / H.abs().sum(-1).clamp(min=1e-4)

        use_act = self.muscle is not None and len(S) > 6 and S[6] is not None
        if use_act:
            a0, lo, hi = self._activation_box(S[6])
            u = a0.clamp(lo, hi)
        else:
            lo, hi = 0.0, 1.0
            u = torch.zeros_like(g)
        y = u
        t_f = 1.0
        for _ in range(self.pgd_iters):
            grad = torch.matmul(H, y.unsqueeze(-1)).squeeze(-1) - g
            u_next = (y - eta * grad).clamp(lo, hi)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            y = u_next + ((t_f - 1.0) / t_next) * (u_next - u)
            u, t_f = u_next, t_next
        if use_act:
            u = torch.where(
                u >= a0,
                a0 + (1.0 - a0) * (u - a0) / (hi - a0).clamp(min=1e-4),
                a0 + a0 * (u - a0) / (a0 - lo).clamp(min=1e-4),
            ).clamp(0.0, 1.0)
        if return_state:
            return u, self._pack_state(theta, q_eq)
        return u

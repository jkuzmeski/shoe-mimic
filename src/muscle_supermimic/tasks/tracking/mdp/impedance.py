"""Differentiable per-joint impedance layer mapped onto Hill-type muscles (ImpedanceMimic)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry


class ImpedanceMuscleMapper:
    """Map policy impedance parameters ``(delta_q, alpha_kp, alpha_kd)`` to muscle excitations ``u in [0, 1]^nm``.

    At neutral output ``theta = 0``, the mapper tracks the next reference frame ``q_ref(f1)`` with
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
        omega_n: float = 15.0,
        zeta: float = 0.7,
        tau_cap_frac: float = 0.35,
        dq_max: float = 0.5,
        gain_log_range: float = 1.8,
        reg: float = 1e-2,
        pgd_iters: int = 8,
    ):
        self.geo, self.ref_q = geo, ref_q
        self.nq, self.nm = kin.num_q, geo.num_muscles
        self.step_dt = float(step_dt)
        self.dq_max = float(dq_max)
        self.gain_log_range = float(gain_log_range)
        self.pgd_iters = int(pgd_iters)

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        M = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, data, M)
        dofs = np.array([int(model.jnt_dofadr[j]) for j in kin.info.indep_ids], dtype=np.int64)
        I_diag = torch.as_tensor(np.diag(M)[dofs], dtype=torch.float32, device=device)
        self.dof_damping = torch.as_tensor(model.dof_damping[dofs], dtype=torch.float32, device=device)

        q0 = torch.as_tensor(model.qpos0[np.array([int(model.jnt_qposadr[j]) for j in kin.info.indep_ids])],
                             dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            L0, Ld0, J0 = geo.length_moment_arms(q0, torch.zeros_like(q0))
            f_act0, _ = geo.hill_gains(L0, Ld0)
            tau_cap = ((-J0[0].transpose(0, 1)) * f_act0[0]).abs().sum(-1)

        self.kp0 = torch.maximum((omega_n ** 2) * I_diag, tau_cap_frac * tau_cap)
        self.kd0 = 2.0 * zeta * torch.sqrt(self.kp0 * I_diag.clamp(min=0.05))
        self.inv_scale = 1.0 / tau_cap.clamp(min=20.0)
        self.register_eye = reg * torch.eye(self.nm, dtype=torch.float32, device=device)

    def __call__(self, S, f_next: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Compute bounded muscle excitations ``u in [0, 1]^nm`` from state ``S``, frame ``f_next``, and ``theta``."""
        q, qd = S[4], S[5]
        raw_dq, raw_kp, raw_kd = theta.split(self.nq, dim=-1)
        q_eq = self.ref_q[f_next] + self.dq_max * torch.tanh(raw_dq)
        kp = self.kp0 * torch.exp(self.gain_log_range * torch.tanh(raw_kp))
        kd = self.kd0 * torch.exp(self.gain_log_range * torch.tanh(raw_kd))
        q_mid = q + (0.5 * self.step_dt) * qd
        tau_des = kp * (q_eq - q_mid) - kd * qd

        L, Ld, J_L = self.geo.length_moment_arms(q, qd)
        f_act, f_pass = self.geo.hill_gains(L, Ld)
        R = -J_L.transpose(-1, -2)  # (..., nq, nm): positive when pulling tension produces +tau
        tau_pass = torch.matmul(R, f_pass.unsqueeze(-1)).squeeze(-1)
        tau_tgt = tau_des - tau_pass + self.dof_damping * qd

        Bn = (R * self.inv_scale.unsqueeze(-1)) * f_act.unsqueeze(-2)
        tn = tau_tgt * self.inv_scale
        Bt = Bn.transpose(-1, -2)
        H = torch.matmul(Bt, Bn) + self.register_eye
        g = torch.matmul(Bt, tn.unsqueeze(-1)).squeeze(-1)
        # Per-muscle Gershgorin majorization step size matches strong plantarflexors and weaker dorsiflexors alike.
        eta = 1.0 / H.abs().sum(-1).clamp(min=1e-4)

        u = torch.zeros_like(g)
        y = u
        t_f = 1.0
        for _ in range(self.pgd_iters):
            grad = torch.matmul(H, y.unsqueeze(-1)).squeeze(-1) - g
            u_next = (y - eta * grad).clamp(0.0, 1.0)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
            y = u_next + ((t_f - 1.0) / t_next) * (u_next - u)
            u, t_f = u_next, t_next
        return u

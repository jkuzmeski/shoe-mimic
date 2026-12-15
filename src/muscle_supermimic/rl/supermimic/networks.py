"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4).

Port of supermimic_vibed's ``networks.py`` (github.com/zita-ch/supermimic_vibed, MIT). The world model
predicts the body state; the muscle activations, the plant's actuator state, are integrated
analytically (``mdp.muscle``), and the world model's action input is their substep-mean over the step.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from muscle_supermimic.tasks.tracking.mdp.heads import invariant_features
from muscle_supermimic.utils.rotations import mm3, mv3, so3_exp, so3_log, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``.

    ``no_sync`` (InstantTrack; the runner sets it from its cfg): the freeze test runs on the device (torch.where)
    instead of a host-side ``if``, so an update never synchronizes."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps
        self.no_sync = False

    @torch.no_grad()
    def update(self, x: torch.Tensor, valid: torch.Tensor | None = None):
        x = x.reshape(-1, x.shape[-1]).float()
        if not self.no_sync and self.count >= self.max_count:
            return
        if valid is None:
            n = x.shape[0]
            m, v = x.mean(0), x.var(0, unbiased=False)
        else:
            mask = valid.reshape(-1, 1)
            n = mask.sum()
            m = torch.where(mask, x, 0.0).sum(0) / n.clamp_min(1)
            centered = torch.where(mask, x - m, 0.0)
            v = centered.square().sum(0) / n.clamp_min(1)
        fin = torch.isfinite(m).all() & torch.isfinite(v).all() & (n > 0)
        tot = (self.count + n).clamp_min(1)
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if self.no_sync:
            live = (self.count < self.max_count) & fin
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        elif bool(fin):
            self.mean.copy_(mean)
            self.var = var
            self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def explore(a: torch.Tensor, sigma: float, dist: str = "gaussian") -> torch.Tensor:
    """Exploration noise on excitations ``a`` in [0, 1] (the runner's ``action_noise`` / ``action_noise_dist``).

    gaussian: ``a + N(0, sigma^2)`` clipped to [0, 1]. Clipping is not mean-preserving: at a policy's typical
    near-silent excitations (a ~ 0.02) about 40 % of the draws fall below 0, and the executed excitation averages
    about 2.7x the intended one.
    beta: ``Beta(k a, k (1 - a))`` with ``k = 1 / (4 sigma^2) - 1``: mean exactly ``a``, variance ``a (1 - a) / (k + 1)``,
    so the standard deviation is ``sigma`` at ``a = 0.5`` and shrinks towards the bounds, which it never leaves. Drawn
    as ``X / (X + Y)`` from two Gamma variates; where both underflow (concentrations of ~1e-3 at a near 0 or 1) the
    excitation stays ``a``, as it does at 0 and 1 exactly.
    reflect: ``a + N(0, sigma^2)`` folded back into [0, 1] at both bounds (a triangle wave of period 2, so any number of
    folds): the Gaussian's step sizes, never outside the box and no mass piled on 0 or 1. Not mean-preserving either:
    at a = 0.02 the executed excitation averages 0.081 (clipping: 0.051), and 24 % of the draws exceed a + 0.1
    (clipping: 16 %, Beta: 1.4 %)."""
    if dist == "gaussian":
        return (a + sigma * torch.randn_like(a)).clamp(0.0, 1.0)
    if dist == "reflect":
        x = torch.remainder(a.float() + sigma * torch.randn_like(a, dtype=torch.float32), 2.0)
        return (1.0 - (1.0 - x).abs()).clamp(0.0, 1.0)
    assert dist == "beta", dist
    k = 1.0 / (4.0 * sigma * sigma) - 1.0
    assert k > 0, "beta noise needs action_noise < 0.5"
    a = a.float().clamp(0.0, 1.0)
    x = torch._standard_gamma((k * a).clamp(min=1e-6))
    y = torch._standard_gamma((k * (1.0 - a)).clamp(min=1e-6))
    s = x + y
    return torch.where((s > 0) & (a > 0) & (a < 1), x / s.clamp(min=1e-30), a).clamp(0.0, 1.0)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


def _ogden_term(stretch: torch.Tensor, J: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
    small = alpha.abs() < 1.0e-3
    safe_alpha = torch.where(small, torch.ones_like(alpha), alpha)
    log_term = 2.0 * mu / stretch * (-beta * torch.log(J) - torch.log(stretch))
    pow_term = 2.0 * mu / (safe_alpha * stretch) * (J ** (-alpha * beta) - stretch**alpha)
    return torch.where(small, log_term, pow_term)


def _add_human_inputs(net: nn.Sequential):
    # Separate stream so enabling conditioning leaves the base networks' initialization intact.
    first = net[0]
    generator = torch.Generator(device=first.weight.device).manual_seed(45)
    extra = first.weight.new_empty(first.out_features, 7).normal_(std=0.001, generator=generator)
    first.weight = nn.Parameter(torch.cat((first.weight, extra), dim=1))
    first.in_features += 7


class WorldModel(nn.Module):
    """Deterministic body dynamics S_{t+1} = f(S_t, act_t, act_{t+1}) predicting frame-local state increments,
    with an auxiliary head for the foot touch of S_{t+1}. The activations before and after the step are inputs;
    contacts are the only observation the analytic heads cannot compute.

    ``structured`` (BlinkMimic's semi-implicit world model): the network predicts the velocity increments, and the
    positions follow the old and new velocities as the simulator's semi-implicit Euler substeps make them, plus
    small corrections the network predicts on top of that drift. ``dt`` is the control step and ``substeps`` its
    physics substeps."""

    def __init__(self, nq: int, num_muscles: int, num_touch: int, hidden=(2048, 2048, 2048), structured: bool = False,
                 dt: float = 0.01, substeps: int = 5, *, shoe_contact: bool = False,
                 contact_head: bool = False, contact_hidden=(256, 256), foot_kin: tuple | None = None,
                 shoe_prior: tuple | None = None, contact_residual: bool = False, contact_dyn=None,
                 mtp_idx: tuple[int, ...] = (), human: bool = False):  # fmt: skip
        super().__init__()
        assert not (shoe_contact and contact_head), "Choose either differentiable shoe_contact or learned contact_head"
        self.nq, self.num_touch = nq, num_touch
        self.structured, self.dt = structured, dt
        # weight of the new velocity in the position drift: n semi-implicit substeps with a linearly changing velocity
        # give sum_{k=1..n} (k / n) / n = (n + 1) / (2 n): 0.6 for 5 substeps (BlinkMimic: 0.625 for its 4)
        self.drift_w = (substeps + 1) / (2 * substeps)
        self.in_dim = 1 + 6 + 3 + 3 + 2 * nq + 2 * num_muscles
        self.out_dim = 3 + 3 + 3 + 3 + 2 * nq
        self.net = mlp(self.in_dim, list(hidden), self.out_dim + num_touch, act=nn.SiLU, layer_norm=True)
        self.has_shoe_prior = bool(contact_head and shoe_prior is not None)
        self.contact_dim = (16 if self.has_shoe_prior else 10) if contact_head else 0
        self.contact_residual = bool(contact_head and self.has_shoe_prior and contact_residual)
        self._contact_dyn = contact_dyn
        self.has_contact_drift = bool(contact_head and contact_dyn is not None and self.contact_dim == 16)
        extra_in = 12 if shoe_contact else self.contact_dim
        if extra_in:
            first = self.net[0]
            first.weight = nn.Parameter(nn.functional.pad(first.weight.detach(), (0, extra_in)))
            first.in_features += extra_in
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if human:
            _add_human_inputs(self.net)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)  # of the network's targets
        # of the plain frame-local increments, the loss normalization (equal to out_norm unless structured)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.touch_norm = RunningNorm(num_touch)
        self.register_buffer("_drift_cap", torch.tensor((120.0, 120.0, 120.0, 15.0, 15.0, 15.0) * 2), persistent=False)
        self.contact_head = contact_head
        if contact_head:
            assert foot_kin is not None, "contact_head requires foot_kin=(kin, foot_idx, sole_probes, all_bodies)"
            kin, foot_idx, sole_probes, all_bodies = foot_kin
            self._foot_kin, self._foot_idx, self._foot_all = kin, tuple(int(i) for i in foot_idx), all_bodies
            probes = sole_probes if sole_probes.ndim == 5 else sole_probes.unsqueeze(0)
            self.register_buffer("sole_probes", probes.clone())
            self._mtp_idx = tuple(int(i) for i in mtp_idx)
            mat_dim = 0
            if self.has_shoe_prior:
                from digital_shoe.column_bed import PLANTAR_RAY_MAX_GAP_M
                from digital_shoe.material import SOLID_MODULUS_PA

                n_prior = len(shoe_prior)
                if n_prior == 12:
                    *head_p, gap0, arm_mtp, p_axis, tilted, mat_props = shoe_prior
                    anchors, rest, area, fore, com, ground_h, params = head_p
                elif n_prior == 11:
                    anchors, rest, area, fore, com, ground_h, params, gap0, arm_mtp, p_axis, tilted = shoe_prior
                    mat_props = None
                else:
                    anchors, rest, area, fore, com, ground_h, params = shoe_prior
                    gap0 = torch.zeros_like(rest)
                    arm_mtp = torch.zeros_like(rest)
                    p_axis = anchors.new_zeros(anchors.shape[:-2] + (3,))
                    p_axis[..., 2] = 1.0
                    tilted = anchors.new_zeros(anchors.shape[:-2])
                    mat_props = None
                promo = lambda t, nd: t.unsqueeze(0) if t.ndim == nd - 1 else t  # noqa: E731
                anchors = promo(anchors, 4)
                rest, area, fore, gap0, arm_mtp = (promo(t, 3) for t in (rest, area, fore, gap0, arm_mtp))
                com, p_axis, params = (promo(t, 3) for t in (com, p_axis, params))
                ground_h, tilted = (promo(t, 2) for t in (ground_h, tilted))
                # Explicit 10 ms prior rollouts cannot integrate the 0.5 ms substep 100 MPa hard-stop stably; cap to 2 MPa.
                self._solid_modulus_pa = min(float(SOLID_MODULUS_PA), 2.0e6)
                self._mtp_cutoff = float(PLANTAR_RAY_MAX_GAP_M)
                self.register_buffer("shoe_anchors", anchors.clone())
                self.register_buffer("shoe_rest", rest.clone().clamp(min=1e-4))
                self.register_buffer("shoe_area", area.clone())
                self.register_buffer("shoe_fore", fore.clone())
                self.register_buffer("shoe_com", com.clone())
                self.register_buffer("shoe_ground_h", ground_h.clone())
                self.register_buffer("shoe_params", params.clone())
                self.register_buffer("shoe_total_area", area.sum(-1).clamp(min=1e-8))
                self.register_buffer("shoe_gap", gap0.clone(), persistent=False)
                self.register_buffer("shoe_arm_mtp", arm_mtp.clone(), persistent=False)
                self.register_buffer("shoe_axis", p_axis.clone(), persistent=False)
                self.register_buffer("shoe_tilted", tilted.clone(), persistent=False)
                from muscle_supermimic.tasks.tracking.mdp.shoe_contact import compute_shoe_prior_bounds

                self.register_buffer(
                    "shoe_bounds", compute_shoe_prior_bounds(anchors, area, gap0, arm_mtp), persistent=False
                )
                if mat_props is not None:
                    mat_props = promo(mat_props, 3)
                    self.register_buffer("shoe_mat_props", mat_props.clone())
                    mat_dim = 2 * int(mat_props.shape[-1])
                else:
                    self.register_buffer("shoe_mat_props", None)
            else:
                self.register_buffer("shoe_mat_props", None)
            self.has_shoe_material = mat_dim > 0
            c_in_dim = 18 + 2 + 2 * num_muscles + (28 if self.has_shoe_prior else 0) + mat_dim
            self.contact_in_norm = RunningNorm(c_in_dim)
            self.contact_norm = RunningNorm(self.contact_dim)
            if self.contact_residual:
                self.contact_res_norm = RunningNorm(self.contact_dim)
            self.contact_net = mlp(c_in_dim, list(contact_hidden), self.contact_dim, act=nn.SiLU, layer_norm=True)
            nn.init.zeros_(self.contact_net[-1].weight)
            nn.init.zeros_(self.contact_net[-1].bias)
        else:
            self.has_shoe_material = False

    _LEGACY_SHOE_BUFS = (
        "sole_probes", "shoe_anchors", "shoe_rest", "shoe_area", "shoe_fore",
        "shoe_com", "shoe_ground_h", "shoe_params", "shoe_total_area",
    )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for name in self._LEGACY_SHOE_BUFS:
            buf = getattr(self, name, None)
            k = prefix + name
            if buf is not None and k in state_dict and state_dict[k].ndim + 1 == buf.ndim:
                state_dict[k] = state_dict[k].unsqueeze(0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if hasattr(self, "shoe_bounds") and self.shoe_bounds is not None:
            from muscle_supermimic.tasks.tracking.mdp.shoe_contact import compute_shoe_prior_bounds

            self.shoe_bounds.copy_(
                compute_shoe_prior_bounds(self.shoe_anchors, self.shoe_area, self.shoe_gap, self.shoe_arm_mtp)
            )

    @staticmethod
    def _resolve_shoe_id(B: int, device, shoe_id: torch.Tensor | None) -> torch.Tensor:
        return torch.zeros((B,), dtype=torch.long, device=device) if shoe_id is None else shoe_id.long()

    def _shoe_prior_grid(self, Pf, Rf, Vf, Wf, H_t, q_mtp: torch.Tensor | None = None,
                         shoe_id: torch.Tensor | None = None) -> torch.Tensor:
        """Quasi-static two-term Hyperfoam footprint features at t and t + dt/2, shape (2, B, 2, 7)."""
        if q_mtp is None:
            q_mtp = Pf.new_zeros((Pf.shape[0], 2), dtype=torch.float32)
        sid = self._resolve_shoe_id(Pf.shape[0], Pf.device, shoe_id)
        if Pf.is_cuda:
            from muscle_supermimic.tasks.tracking.mdp.shoe_contact import shoe_prior_warp

            return shoe_prior_warp(
                Pf, Rf, Vf, Wf, H_t, self.shoe_anchors, self.shoe_rest, self.shoe_area, self.shoe_fore,
                self.shoe_com, self.shoe_ground_h, self.shoe_params, self.shoe_total_area,
                0.5 * self.dt, self._solid_modulus_pa, q_mtp, self.shoe_gap, self.shoe_arm_mtp,
                self.shoe_axis, self.shoe_tilted, self._mtp_cutoff, shoe_id=sid, bounds=self.shoe_bounds,
            )
        off_w = torch.einsum("bfik,bfck->bfci", Rf, self.shoe_anchors[sid])
        com_w = mv3(Rf, self.shoe_com[sid])
        arm_h = mv3(H_t[:, None, None], off_w - com_w[:, :, None])
        z_0 = Pf[..., 2:3] + off_w[..., 2]
        vz = Vf[..., 2:3] + Wf[..., None, 0] * off_w[..., 1] - Wf[..., None, 1] * off_w[..., 0]
        z_all = torch.stack((z_0, z_0 + (0.5 * self.dt) * vz), dim=0)

        up_z = mv3(Rf, self.shoe_axis[sid])[..., 2:3]
        tilted = self.shoe_tilted[sid][..., None] != 0.0
        up_alive = (~tilted) | (up_z > 0.10)
        t_up = ((up_z - 0.10) / 0.35).clamp(0.0, 1.0)
        w_up = torch.where(tilted, t_up * t_up * (3.0 - 2.0 * t_up), 1.0)
        arm_mtp = self.shoe_arm_mtp[sid]
        gap_eff = self.shoe_gap[sid] + arm_mtp * torch.sin(q_mtp)[..., None]
        in_range = (arm_mtp == 0.0) | (gap_eff <= self._mtp_cutoff)

        g_eq, alpha, g_eq2, alpha2, beta, om2nu, s_floor, onset_s, onset_p = (
            x[None, ..., None] for x in self.shoe_params[sid].unbind(-1)
        )
        pen = (self.shoe_ground_h[sid][None, ..., None] - z_all - gap_eff[None]).clamp(min=0.0)
        strain = pen / self.shoe_rest[sid][None]
        stretch = (1.0 - strain).clamp(min=s_floor)
        J = stretch**om2nu
        p = _ogden_term(stretch, J, g_eq, alpha, beta) + _ogden_term(stretch, J, g_eq2, alpha2, beta)
        floor_cap = (onset_s > 0.0) & (onset_s < s_floor)
        above_onset = (1.0 - strain) < onset_s
        p = torch.where(
            floor_cap,
            p + self._solid_modulus_pa * (strain - (1.0 - s_floor)).clamp(min=0.0),
            torch.where(above_onset, onset_p + self._solid_modulus_pa * (strain - (1.0 - onset_s)), p),
        )
        area = self.shoe_area[sid][None]
        active = (pen > 0.0) & up_alive[None] & in_range[None] & (area > 0.0)
        fn = torch.where(active, p * area * w_up[None], 0.0)
        fz = fn.sum(-1) / 1000.0
        f_fore = (fn * self.shoe_fore[sid][None]).sum(-1) / 1000.0
        f_heel = fz - f_fore
        mx_h = (fn * arm_h[None, ..., 1]).sum(-1) / 100.0
        my_h = (-fn * arm_h[None, ..., 0]).sum(-1) / 100.0
        area_frac = (area * torch.where(active, w_up[None], 0.0)).sum(-1) / self.shoe_total_area[sid][None]
        max_strain = (strain * active.to(fn.dtype)).amax(-1).clamp(max=1.5)
        return torch.stack((fz, f_heel, f_fore, mx_h, my_h, area_frac, max_strain), dim=-1)

    def _shoe_prior_features(self, Pf, Rf, Vf, Wf, H_t, q_mtp: torch.Tensor | None = None,
                             shoe_id: torch.Tensor | None = None) -> torch.Tensor:
        return self._shoe_prior_grid(Pf, Rf, Vf, Wf, H_t, q_mtp=q_mtp, shoe_id=shoe_id).permute(1, 0, 2, 3).flatten(1)

    def _prior_to_16(self, prior_grid: torch.Tensor) -> torch.Tensor:
        """Convert mid-step Hyperfoam prior ``(2, B, 2, 7)`` to 16D physical contact impulse/load targets."""
        m = prior_grid[1]
        z = m.new_zeros(m.shape[0])
        r_imp = torch.stack((z, z, self.dt * 1000.0 * m[:, 0, 0], self.dt * 100.0 * m[:, 0, 3], self.dt * 100.0 * m[:, 0, 4], z), -1)
        l_imp = torch.stack((z, z, self.dt * 1000.0 * m[:, 1, 0], self.dt * 100.0 * m[:, 1, 3], self.dt * 100.0 * m[:, 1, 4], z), -1)
        hf = torch.stack((1000.0 * m[:, 0, 1], 1000.0 * m[:, 0, 2], 1000.0 * m[:, 1, 1], 1000.0 * m[:, 1, 2]), -1)
        return torch.cat((r_imp, l_imp, hf), -1)

    def contact_inputs_and_prior(self, S, act, act1, fk=None, shoe_id: torch.Tensor | None = None):
        """Contact-head input features and, when ``contact_residual``, the analytical 16D prior targets."""
        P_b, R_b, V_b, W_b = self._foot_kin.forward(*S[:6], all_bodies=self._foot_all) if fk is None else fk
        r, l = self._foot_idx
        Pf, Rf, Vf, Wf = (torch.stack((X[:, r], X[:, l]), 1) for X in (P_b, R_b, V_b, W_b))
        H_t = yaw_mat(S[1]).transpose(-1, -2)
        sid = self._resolve_shoe_id(Pf.shape[0], Pf.device, shoe_id)
        off_w = mv3(Rf[:, :, None, None], self.sole_probes[sid])
        z_min, idx_min = (Pf[:, :, None, None, 2] + off_w[..., 2]).min(dim=-1)
        off_min = off_w.gather(-2, idx_min[..., None, None].expand(*idx_min.shape, 1, 3)).squeeze(-2)
        vel_w = Vf[:, :, None] + torch.cross(Wf[:, :, None], off_min, dim=-1)
        vel_h = mv3(H_t[:, None, None], vel_w)
        pitch = mm3(H_t[:, None], Rf)[..., 2, 0]
        recent = S[7][..., ::2]
        parts = [z_min.flatten(1), vel_h.flatten(1), pitch, recent]
        prior_16 = None
        if self.has_shoe_prior:
            q_mtp = (
                torch.stack((S[4][:, self._mtp_idx[0]], S[4][:, self._mtp_idx[1]]), dim=-1)
                if len(self._mtp_idx) == 2
                else None
            )
            grid = self._shoe_prior_grid(Pf, Rf, Vf, Wf, H_t, q_mtp=q_mtp, shoe_id=sid)
            parts.append(grid.permute(1, 0, 2, 3).flatten(1))
            if self.has_shoe_material:
                parts.append(self.shoe_mat_props[sid].flatten(1))
            if self.contact_residual:
                prior_16 = self._prior_to_16(grid)
        parts.extend((act, act1))
        return torch.cat(parts, dim=-1), prior_16

    def contact_inputs(self, S, act, act1, fk=None, shoe_id: torch.Tensor | None = None):
        """Current heel/forefoot clearances and heading velocities, foot pitch, recent loading, shoe prior, and activations."""
        return self.contact_inputs_and_prior(S, act, act1, fk=fk, shoe_id=shoe_id)[0]

    @torch.no_grad()
    def update_norms(self, S, S1, contact: torch.Tensor | None = None, norms: dict | None = None, fk=None,
                     valid: torch.Tensor | None = None, shoe_id: torch.Tensor | None = None):
        """Update transition normalizers (``norms`` dict for overlapped collector, or this model's own buffers)."""
        g = (lambda k: norms[k]) if norms is not None else (lambda k: getattr(self, k))
        imp_h = None
        if self.contact_head and contact is not None:
            ci, prior_16 = self.contact_inputs_and_prior(S, S[6], S1[6], fk=fk, shoe_id=shoe_id)
            g("contact_in_norm").update(ci, valid)
            g("contact_norm").update(contact, valid)
            if self.contact_residual:
                g("contact_res_norm").update(contact - prior_16, valid)
            if self.has_contact_drift:
                imp_h = contact[..., :12]
        g("in_norm").update(self.inputs(S, S[6], S1[6]), valid)
        g("out_norm").update(self.targets(S, S1, contact_impulse_h=imp_h), valid)
        g("inc_norm").update(WorldModel.increments(S, S1), valid)
        g("touch_norm").update(S1[7], valid)

    def contact(self, contact_c: torch.Tensor) -> torch.Tensor:
        """Contact-head output -> physical heading-frame [R_J..., L_J..., R_heel, R_fore, L_heel, L_fore]."""
        return contact_c if self.contact_residual else contact_c * self.contact_norm.std() + self.contact_norm.mean

    def contact_force_xyz(self, S, contact_c: torch.Tensor) -> torch.Tensor:
        """Predicted per-foot 3D ground reaction force [N], shape (..., 2, 3) in world (Fx, Fy, Fz)."""
        raw = self.contact(contact_c)
        imp_h = raw[..., :12].unflatten(-1, (2, 2, 3))[..., 0, :] if self.contact_dim == 16 else raw[..., :6].unflatten(-1, (2, 3))
        return mv3(yaw_mat(S[1])[..., None, :, :], imp_h) / self.dt

    def contact_drift(self, S, impulse_h: torch.Tensor):
        """Articulated-body velocity delta ``(gv_root, gw_root, gqd)`` implied by heading-frame foot impulses ``(B, 12)``."""
        _, R, _, _, q, _ = S[:6]
        # Smooth saturation above ~12 kN / 1.5 kN*m bounds out-of-distribution 10 ms imagination steps while staying invertible.
        cap = self._drift_cap
        Rt_H = mm3(R.transpose(-1, -2), yaw_mat(R))
        imp_r = mv3(Rt_H[:, None], (cap * torch.tanh(impulse_h / cap)).unflatten(-1, (4, 3))).flatten(1)
        with torch.no_grad():
            mob = self._contact_dyn.mobility_root(q)
        du = (mob @ imp_r.unsqueeze(-1)).squeeze(-1)
        return du.split((3, 3, self.nq), dim=-1)

    def inputs(self, S, act, act1):
        return torch.cat((invariant_features(S), act, act1), -1)

    @staticmethod
    def increments(S, S1):
        """Frame-local increments from S to S1: root position in the yaw frame, rotation vector, linear and angular
        velocity in the root frame, joint positions and velocities."""
        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = S1[:6]
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), p1 - p),
                so3_log(mm3(Rt, R1)),
                mv3(Rt, v1 - v),
                mv3(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def _drift(self, S, v1, w1, qd1):
        """Semi-implicit position update implied by the old and new velocities, in the frames of the increments:
        the yaw frame for the root position, the root frame for the rotation vector."""
        _, R, v, w, _, qd = S[:6]
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.drift_w), self.dt * self.drift_w
        return mv3(H.transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1

    def targets(self, S, S1, contact_impulse_h: torch.Tensor | None = None):
        """The regression targets: increments minus contact-impulse velocity drift and/or semi-implicit position drift."""
        inc = self.increments(S, S1)
        if not self.structured and not (self.has_contact_drift and contact_impulse_h is not None):
            return inc
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, self.nq, self.nq), -1)
        if self.has_contact_drift and contact_impulse_h is not None:
            gv_c, gw_c, gqd_c = self.contact_drift(S, contact_impulse_h)
            dv, dw, dqd = dv - gv_c, dw - gw_c, dqd - gqd_c
        if self.structured:
            gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
            dp, dth, dq = dp - gp, dth - gth, dq - gq
        return torch.cat((dp, dth, dv, dw, dq, dqd), -1)

    def integrate(self, S, d, contact_impulse_h: torch.Tensor | None = None):
        """Next body state from the denormalized network output ``d`` (the layout of ``targets``)."""
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.nq, self.nq), -1)
        if self.has_contact_drift and contact_impulse_h is not None:
            gv_c, gw_c, gqd_c = self.contact_drift(S, contact_impulse_h)
            dv, dw, dqd = dv + gv_c, dw + gw_c, dqd + gqd_c
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        if self.structured:
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            dp, dth, dq = dp + gp, dth + gth, dq + gq
        return (p + mv3(H, dp), mm3(R, so3_exp(dth)), v1, w1, q + dq, qd1)

    def step(self, S, act, act1, wrench=None, *, residual=False, return_contact=False, fk=None,
             shoe_id: torch.Tensor | None = None, context=None):
        """-> (body state of S_{t+1}, its normalized touch prediction[, contact prediction])."""
        x = self.in_norm(self.inputs(S, act, act1))
        contact_out = imp_drift = None
        if wrench is not None:
            x = torch.cat((x, wrench), dim=-1)
        elif self.contact_head:
            if self.contact_residual:
                ci, prior_16 = self.contact_inputs_and_prior(S, act, act1, fk=fk, shoe_id=shoe_id)
                res_n = run_mlp(self.contact_net, self.contact_in_norm(ci))
                contact_out = prior_16 + res_n * self.contact_res_norm.std() + self.contact_res_norm.mean
                x = torch.cat((x, self.contact_norm(contact_out)), dim=-1)
                if self.has_contact_drift:
                    imp_drift = contact_out[..., :12]
            else:
                contact_out = run_mlp(
                    self.contact_net, self.contact_in_norm(self.contact_inputs(S, act, act1, fk=fk, shoe_id=shoe_id))
                )
                x = torch.cat((x, contact_out), dim=-1)
                if self.has_contact_drift:
                    imp_drift = self.contact(contact_out)[..., :12]
        if context is not None:
            x = torch.cat((x, context.detach().expand(x.shape[0], -1)), -1)
        y = run_mlp(self.net, x)
        d = y[..., : self.out_dim] * self.out_norm.std()
        if not residual:
            d = d + self.out_norm.mean
        body = self.integrate(S, d, contact_impulse_h=imp_drift)
        touch_n = y[..., self.out_dim :]
        return (body, touch_n, contact_out) if return_contact else (body, touch_n)

    def touch(self, touch_n: torch.Tensor) -> torch.Tensor:
        """Normalized touch prediction -> touch (non-negative)."""
        return torch.relu(touch_n * self.touch_norm.std() + self.touch_norm.mean)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local body-state error components (the layout of ``increments``)."""
        return WorldModel.increments(S, S_hat)


class Policy(nn.Module):
    """e = sigmoid(dec(enc(g), o_t)); deterministic, latent z in R^32 bounded by tanh.

    The decoder outputs excitation logits; the env action is the excitation in [0, 1].
    """

    def __init__(self, obs_dim: int, goal_dim: int, num_actions: int, enc_hidden=(2048, 1024, 512, 256),
                 dec_hidden=(2048, 1024, 512, 256), z_dim: int = 32, init_excitation: float = 0.1,
                 raw_output: bool = False, human_target=None):
        super().__init__()
        self.raw_output = raw_output
        self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim, list(dec_hidden), num_actions)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.fill_(0.0 if raw_output else math.log(init_excitation / (1 - init_excitation)))
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

        self.human_code = None
        if human_target is not None:
            _add_human_inputs(self.dec)
            self.human_code = nn.Parameter(torch.zeros(4))
            self.register_buffer("human_target", torch.tensor(human_target, dtype=torch.float32))
            self.register_buffer("human_input", (self.human_target - torch.tensor([15., 15., 0.])) / 5)

    def context(self):
        if self.human_code is None:
            return None
        return torch.cat((self.human_input, self.human_code.tanh()))

    def logits(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs: (B, obs_dim) the decoder observation; goal: (B, goal_dim) the encoder's reference-only goal."""
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        inputs = (z, self.obs_norm(obs))
        if self.human_code is not None:
            inputs += (self.context().expand(obs.shape[0], -1),)
        return run_mlp(self.dec, torch.cat(inputs, -1))

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        raw = self.logits(obs, goal)
        return raw if self.raw_output else torch.sigmoid(raw)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 128), human=False):
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim)

        if human:
            _add_human_inputs(self.net)

    def forward(self, x, context=None):
        normalized = self.norm(x)
        if context is not None:
            normalized = torch.cat((normalized, context.detach().expand(x.shape[0], -1)), -1)
        return run_mlp(self.net, normalized).squeeze(-1)

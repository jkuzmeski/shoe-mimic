"""SuperMimic runner (paper Algorithm A.1): collect -> fit world model -> BPTT policy + critic update.

Port of supermimic_vibed's ``train.py`` onto an mjlab ``ManagerBasedRlEnv``, with mjlab's runner
interface (``learn`` / ``save`` / ``load`` / ``get_inference_policy``) so mjlab's ``train`` and ``play``
CLIs drive it. The env's reward, termination and observation terms are reproduced on imagined
states through their analytic implementations (``term.func.analytic``), with the term weights and
params of the env cfg, so simulator and world model share one MDP definition.

Imagined rollouts evolve the muscle activations with the exact activation dynamics and the body
state with the learned world model, whose action input is the substep-mean activation.
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, fields

import torch
import torch.nn as nn
import torch.utils.checkpoint
from tensordict import TensorDict
from torch.utils._pytree import tree_flatten, tree_unflatten

from muscle_supermimic.assets.robots.mshuman700 import resolve_subject_scale
from muscle_supermimic.rl.supermimic import human, networks
from muscle_supermimic.tasks.tracking.mdp.metabolics import BASAL_COEFF_W_KG
from muscle_supermimic.rl.supermimic.buffer import ReplayBuffer
from muscle_supermimic.rl.supermimic.collector import SHOE_STATS, STATS, Collector
from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
from muscle_supermimic.rl.supermimic.networks import Critic, Policy, RunningNorm, WorldModel
from muscle_supermimic.rl.supermimic.optim import MuonAdam, gated_step
from muscle_supermimic.tasks.tracking.mdp.heads import NUM_TOUCH, StepCtx, flatten_body, unflatten_body
from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
from muscle_supermimic.tasks.tracking.mdp.kinematics import ShoeImpulseDynamics
from muscle_supermimic.tasks.tracking.mdp.mirror import Mirror
from muscle_supermimic.tasks.tracking.mdp.shoe_contact import WorldModelShoeContact


class AnalyticObsGroup:
    """An observation group of the env, evaluated from states: same terms, order, history and scale."""

    def __init__(self, env, group: str, heads):
        om = env.observation_manager
        self.heads, self.terms = heads, []
        for name, cfg in zip(om._group_obs_term_names[group], om._group_obs_term_cfgs[group], strict=True):
            fn = getattr(cfg.func, "analytic", None)
            if fn is None:
                raise ValueError(f"observation term {group}/{name} has no analytic implementation")
            if (cfg.noise is not None and om.cfg[group].enable_corruption) or cfg.clip or cfg.delay_max_lag > 0:
                raise NotImplementedError(f"observation term {group}/{name}: noise/clip/delay are not reproduced in imagination")
            params = {k: v for k, v in cfg.params.items() if k != "command_name"}
            self.terms.append((fn, params, cfg.history_length, cfg.scale))
        self.dim = om.group_obs_dim[group][0]

    def _value(self, fn, params, scale, ctx):
        x = fn(self.heads, ctx, **params)
        return x * scale if scale is not None else x

    def init_history(self, ctx_hist: StepCtx) -> list:
        """Histories from states with leading dims (B, H), oldest first."""
        return [self._value(fn, p, s, ctx_hist)[:, -h:] if h > 0 else None for fn, p, h, s in self.terms]

    def push(self, hist: list, ctx: StepCtx) -> list:
        return [None if x is None else torch.cat((x[:, 1:], self._value(fn, p, s, ctx).unsqueeze(1)), 1)
                for x, (fn, p, h, s) in zip(hist, self.terms)]  # fmt: skip

    def assemble(self, hist: list | None, ctx: StepCtx) -> torch.Tensor:
        out = []
        for i, (fn, p, h, s) in enumerate(self.terms):
            out.append(hist[i].flatten(1) if h > 0 else self._value(fn, p, s, ctx))
        return torch.cat(out, -1)


class ClipRowGrad(torch.autograd.Function):
    """Identity on a group of (B, ...) tensors. Backward rescales each row's gradient, taken over the whole group and
    multiplied by ``scale``, to norm <= ``max_norm``, and appends the fraction of clipped rows to ``stats``."""

    @staticmethod
    def forward(ctx, max_norm: float, scale: float, stats: list, *xs):
        ctx.max_norm, ctx.scale, ctx.stats = max_norm, scale, stats
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        norm = ctx.scale * sum(g.flatten(1).square().sum(-1) for g in gs).sqrt()
        k = (ctx.max_norm / norm.clamp(min=1e-30)).clamp(max=1.0)
        ctx.stats.append((k < 1).float().mean())
        return (None, None, None) + tuple(g * k.view(-1, *(1,) * (g.dim() - 1)) for g in gs)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on (BlinkMimic). Each call is one update; the outputs are cloned
    out of the graph's pool. ``own``: captured on its own stream (its own cuBLAS workspace) with its own random state,
    so that it can replay concurrently with other graphs (overlap_wm)."""

    def __init__(self, fn, ready, warmup: int = 3, own: bool = False):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
        # one warm-up stream for all warm-up calls: the allocator caches freed blocks per stream, so a new stream per
        # call would keep a copy of every call's activations (without remat_imagination, GBs each) until the capture
        self.side = None
        self.own, self.capture_stream, self.rng = own, None, None
        if own:
            self.capture_stream = torch.cuda.Stream()
            self.rng = torch.cuda.default_generators[torch.cuda.current_device()].clone_state()
            self.rng.manual_seed(int(torch.randint(0, 2**62, ())))

    def __call__(self, record=None):
        """``record``: a stream the outputs are also used on (when called on another one)."""
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            if self.side is None:
                self.side = torch.cuda.Stream()
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(self.side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            gc.collect()  # finalize any dead CUDAGraph / Warp cycles before entering stream capture
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            # autograd nodes of the eager calls (the first ones run on the default stream) keep a reference to the
            # stream they ran on, which the capture refuses for the default stream (seen with remat_imagination=False
            # and compile): the device is synchronized here, so redirecting them to the capturing stream is safe
            override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
            if override is not None:
                override(True)
            gen = orig = None
            if self.rng is not None:
                gen = torch.cuda.default_generators[torch.cuda.current_device()]
                orig = gen.graphsafe_get_state()
                gen.graphsafe_set_state(self.rng)
            gc_was_enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(self.graph, stream=self.capture_stream):
                    self.out = self.fn()
            finally:
                if gc_was_enabled:
                    gc.enable()
                if override is not None:
                    override(False)
                if gen is not None:
                    gen.graphsafe_set_state(orig)
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        out = tuple(x.clone() for x in self.out)
        if record is not None:
            for x in out:
                x.record_stream(record)
        return out


def set_lr(opt, value: float):
    """The learning rate of every parameter group: filled in place where it is a device tensor (cuda_graph)."""
    for g in opt.param_groups:
        if g.get("human_code"):
            continue
        if torch.is_tensor(g["lr"]):
            g["lr"].fill_(value)
        else:
            g["lr"] = value


class SuperMimicRunner:
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs):
        names = {f.name for f in fields(SuperMimicRunnerCfg)}
        self.cfg = cfg = SuperMimicRunnerCfg(**{k: v for k, v in train_cfg.items() if k in names})
        self.env, self.device, self.log_dir = env, device, log_dir
        self.uenv = u = env.unwrapped
        self.cmd = u.command_manager.get_term(cfg.command_name)
        self.guard_passive = bool(self.cmd.passive_joints)
        self.stats_keys = STATS + SHOE_STATS if self.guard_passive else STATS
        self.wm_shoe = None
        if sum(bool(x) for x in (cfg.wm_shoe_contact, cfg.wm_shoe_impulse, cfg.wm_contact_head)) > 1:
            raise ValueError("Choose at most one of wm_shoe_contact, wm_shoe_impulse, wm_contact_head")
        if cfg.wm_shoe_contact or cfg.wm_shoe_impulse or cfg.wm_contact_head:
            if self.cmd.shoe_contact is None:
                raise ValueError("Digital Shoe world-model modes require a Digital Shoe task")
            if self.cmd.shoe_contact.uses_plantar_mesh and (cfg.wm_shoe_contact or cfg.wm_shoe_impulse):
                raise ValueError("Plantar ray contact requires a learned contact head (not differentiable rollout)")
        if cfg.wm_shoe_contact or cfg.wm_shoe_impulse:
            if cfg.wm_mirror or cfg.cuda_graph:
                raise ValueError("Differentiable shoe modes require wm_mirror=0 and cuda_graph=False")
            if cfg.wm_shoe_cpu and cfg.collect_graph:
                raise ValueError("wm_shoe_cpu=True offloads shoe_state to host RAM and requires collect_graph=False")
            substeps = (cfg.wm_shoe_substeps or u.cfg.decimation) if cfg.wm_shoe_impulse else 0
            self.wm_shoe = WorldModelShoeContact(
                self.cmd.shoe_contact, self.cmd.kin, u.step_dt,
                impulse_substeps=substeps, ckpt_chunk=cfg.wm_shoe_ckpt_chunk if cfg.wm_shoe_impulse else 0,
                diff_sweeps=cfg.wm_shoe_diff_sweeps,
                ckpt_contact=cfg.wm_shoe_contact and not cfg.remat_imagination,
            )
        self.heads, self.muscle, self.motion = self.cmd.heads, self.cmd.muscle, self.cmd.motion
        self.nq, self.nm = self.heads.nq, self.cmd.info.num_muscles
        self.subject_scale = resolve_subject_scale()
        self.impedance = None
        self._imp_call = None
        self.obs_policy = AnalyticObsGroup(u, cfg.obs_groups["policy"][0], self.heads)
        self.obs_goal = AnalyticObsGroup(u, cfg.obs_groups["goal"][0], self.heads)
        self.hist = max(h for _, _, h, _ in self.obs_policy.terms)
        assert all(h in (0, self.hist) for _, _, h, _ in self.obs_policy.terms), "mixed history lengths"
        rm, scale = u.reward_manager, (u.step_dt if u.reward_manager._scale_by_dt else 1.0)
        self.reward_terms = []
        for name, rc in zip(rm._term_names, rm._term_cfgs, strict=True):
            fn = getattr(rc.func, "analytic", None)
            if fn is None:
                raise ValueError(f"reward term {name} has no analytic implementation")
            self.reward_terms.append((fn, rc.weight * scale, {k: v for k, v in rc.params.items() if k != "command_name"}))
        if ("mimic_grf_xy" in rm._term_names or any(rc.params.get("step_avg") for rc in rm._term_cfgs)) and not (
            cfg.wm_contact_head or cfg.wm_shoe_contact or cfg.wm_shoe_impulse
        ):
            raise ValueError(
                "mimic_grf_xy and step-averaged mimic_grf require wm_contact_head, wm_shoe_contact, or wm_shoe_impulse"
            )
        tm = u.termination_manager
        self.fail_terms = []
        for name, tc in zip(tm._term_names, tm._term_cfgs, strict=True):
            if tc.time_out:
                continue
            fn = getattr(tc.func, "analytic", None)
            if fn is None:
                raise ValueError(f"termination term {name} has no analytic implementation")
            self.fail_terms.append((fn, {k: v for k, v in tc.params.items() if k != "command_name"}))
        self.max_step_reward = self.cmd.max_step_reward
        self.reward_scale, self.reward_names = scale, list(rm._term_names)
        self.reward_w0 = torch.tensor([w for _, w, _ in self.reward_terms], dtype=torch.float32, device=device)
        self.reward_w = self.reward_w0.clone()
        self._grf_mask = torch.tensor([n.startswith("mimic_grf") for n in self.reward_names], dtype=torch.bool, device=device)

        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" and str(device).startswith("cuda") else None
        self._build_networks()
        self.it, self.wall_offset, self.sim_steps = 0, 0.0, 0
        self._decay_at = None  # lr_decay_ret: the iteration the policy learning-rate decay was triggered at
        self._resume_start_it: int | None = None
        self._resume_wm_warmup_until: int | None = None
        self.resume_provenance: dict | None = None
        self.graphs = None
        self._compiled = False
        self.mirror = None  # wm_mirror: the model's left-right maps (validated on the model here)
        if cfg.wm_mirror > 0:
            self.mirror = Mirror(self.cmd.kin, self.cmd.geo, tuple(self.cmd.touch_sensor.cfg.primary.pattern), device)
            print("wm_mirror: " + ", ".join(f"{k} {v:.1e}" for k, v in self.mirror.residuals.items()), flush=True)
        # eprobe_share: the probe env (built at the first sweep), the decayed per-bin counts of the deployed policy's
        # failures, and the last sweep's failure fraction (logged as probe_fail)
        self.probe, self.probe_fail = None, float("nan")
        self.collector = None  # collect_graph: the thin simulator wrapper (collector.py), built by learn()
        self.ep_fail = torch.zeros(self.motion.num_bins, device=device) if cfg.eprobe_share > 0 else None
        # per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
        f = lambda n, v: torch.full((n,), v)  # noqa: E731
        self.err_floor = torch.cat((f(3, 3e-3), f(3, 5e-3), f(3, 2e-2), f(3, 5e-2), f(self.nq, 3e-3), f(self.nq, 5e-2))).to(device)
        # Defer torch.compile when resuming so load() + explicit overrides apply before compilation or graph capture.
        self._setup_compiled(compile_enabled=False if cfg.resume else None)

    NET_FIELDS = ("human_mode", "human_target", "wm_hidden", "enc_hidden", "dec_hidden", "latent_dim", "critic_hidden", "critic_shoe_info",
                  "wm_structured", "wm_contact_head", "contact_head_hidden", "wm_shoe_prior", "wm_shoe_material",
                  "wm_contact_residual", "wm_contact_drift", "impedance_action", "impedance_tau_act",
                  "impedance_zeta", "impedance_omega_n", "impedance_tau_cap_frac", "impedance_act_aware",
                  "impedance_metabolic_reg", "impedance_metabolic_reg_clip", "impedance_pgd_iters",
                  "impedance_reg", "impedance_cocontract_scale", "recruitment_knee_target",
                  "recruitment_bi_multiplier")  # fmt: skip
    ARCH_NET_FIELDS = ("human_mode", "human_target", "wm_hidden", "enc_hidden", "dec_hidden", "latent_dim", "critic_hidden", "critic_shoe_info",
                       "wm_structured", "wm_contact_head", "contact_head_hidden", "wm_shoe_prior", "wm_shoe_material",
                       "wm_contact_residual", "wm_contact_drift", "impedance_action")  # fmt: skip
    IMPEDANCE_NET_FIELDS = ("impedance_tau_act", "impedance_zeta", "impedance_omega_n", "impedance_tau_cap_frac",
                            "impedance_act_aware", "impedance_metabolic_reg", "impedance_metabolic_reg_clip",
                            "impedance_pgd_iters", "impedance_reg", "impedance_cocontract_scale",
                            "recruitment_knee_target", "recruitment_bi_multiplier")  # fmt: skip
    LEGACY_NET_DEFAULTS = {
        "human_mode": "off", "human_target": None,
        "impedance_action": False,  # checkpoints before impedance used direct muscle excitation
        "impedance_tau_act": 0.0,
        "impedance_zeta": 0.7,
        "impedance_omega_n": 15.0,
        "impedance_tau_cap_frac": 0.35,
        "impedance_act_aware": False,
        "impedance_metabolic_reg": False,
        "impedance_metabolic_reg_clip": (0.2, 6.0),
        "impedance_pgd_iters": 8,
        "impedance_reg": 1e-2,
        "impedance_cocontract_scale": 0.0,
        "recruitment_knee_target": 0.0,
        "recruitment_bi_multiplier": 1.0,
        "wm_shoe_prior": False,
        "wm_contact_residual": False,
        "wm_contact_drift": False,
        "critic_shoe_info": False,
    }

    def _setup_compiled(self, compile_enabled: bool | None = None) -> None:
        """Bind compiled or eager rollout/imagination callables (always called after resume overrides)."""
        comp = (self.cfg.compile and str(self.device).startswith("cuda")) if compile_enabled is None else bool(compile_enabled)
        self._compiled = comp
        self._imp_call = None
        if not comp:
            self.wm_rollout = self._wm_rollout
            self.imag_step = self._imag_step
            self.wm_err, self.reward_term, self.critic_input = self._wm_err, self._reward_term, self._critic_input
            self.power_fn, self.power_feat_fn = self._power_only, self._power_with_features
            self._geo_lv_fn = self.heads.geo.length_velocity
            self._tendon_step_fn = self.heads.metabolics.step_compliant_tendon
            self._fiber_power_fn, self._fiber_power_feat_fn = self._fiber_power_only, self._fiber_power_with_features
            return
        if self.wm_shoe is not None:
            self.wm_shoe.contact_step = torch.compiler.disable(self.wm_shoe.contact_step)
            self.wm_shoe.advance_impulse = torch.compiler.disable(self.wm_shoe.advance_impulse)
            self.heads.kin.forward = torch.compiler.disable(self.heads.kin.forward)
            self.wm_rollout = torch.compile(self._wm_rollout)
            self.imag_step = self._imag_step
            self.wm.step = torch.compile(self.wm.step)
            self.wm_imag.step = self.wm.step if self.wm_imag is self.wm else torch.compile(self.wm_imag.step)
            self.muscle.step = torch.compile(self.muscle.step)
            self.heads.critic_extras = torch.compile(self.heads.critic_extras)
            self.obs_policy.assemble = torch.compile(self.obs_policy.assemble)
            self.obs_goal.assemble = torch.compile(self.obs_goal.assemble)
            if self.impedance is not None:
                self.impedance.geo.kin.forward = torch.compiler.disable(self.impedance.geo.kin.forward)
                self.impedance.geo.kin.forward_jacobian = torch.compiler.disable(self.impedance.geo.kin.forward_jacobian)
                self._imp_call = torch.compile(self.impedance.__call__)
        else:
            self.wm_rollout = torch.compile(self._wm_rollout)
            self.imag_step = torch.compile(self._imag_step)
        self.wm_err = torch.compile(self._wm_err)
        self.reward_term = torch.compile(self._reward_term)
        self.critic_input = torch.compile(self._critic_input)
        self.power_fn = torch.compile(self._power_only)
        self.power_feat_fn = torch.compile(self._power_with_features)
        self._geo_lv_fn = torch.compile(self.heads.geo.length_velocity)
        self._tendon_step_fn = torch.compile(self.heads.metabolics.step_compliant_tendon)
        self._fiber_power_fn = torch.compile(self._fiber_power_only)
        self._fiber_power_feat_fn = torch.compile(self._fiber_power_with_features)

    def _sync_noise_schedule(self) -> None:
        tau_n = float(self.cfg.action_noise_tau)
        if tau_n < 0.0:
            raise ValueError(f"action_noise_tau must be >= 0, got {tau_n}")
        self._noise_rho = math.exp(-self.uenv.step_dt / tau_n) if tau_n > 0.0 else 0.0
        self._noise_innov = math.sqrt(max(0.0, 1.0 - self._noise_rho * self._noise_rho))
        self._env_noise_scale = self._build_env_noise_scale()

    def _make_adam(self, params, *, lr: float | None = None, **kw):
        c, dev = self.cfg, self.device
        lr_val = c.lr if lr is None else float(lr)
        if c.cuda_graph:  # the learning rate a device tensor (filled every iteration), the step count on the GPU
            return torch.optim.Adam(params, lr=torch.tensor(lr_val, device=dev), fused=True, capturable=True, **kw)
        return torch.optim.Adam(params, lr=lr_val, **({"fused": True} if c.fused_adam else {}), **kw)

    def _build_pi_optimizer(self):
        c, dev = self.cfg, self.device
        if c.pi_opt == "muon":
            opt = MuonAdam(
                self.pi, [self.pi.enc, self.pi.dec], lr=c.lr, betas=(c.pi_beta1, 0.95),
                fused=c.fused_adam, capturable=c.cuda_graph, momentum=c.muon_momentum,
            )
        else:
            opt = self._make_adam(self.pi.parameters(), betas=(c.pi_beta1, 0.95))
        if self.pi.human_code is not None:
            adam = opt.adam if isinstance(opt, MuonAdam) else opt
            group = adam.param_groups[0]
            group["params"] = [p for p in group["params"] if p is not self.pi.human_code]
            hc_lr = torch.tensor(0.001, device=dev) if c.cuda_graph else 0.001
            adam.add_param_group({"params": [self.pi.human_code], "lr": hc_lr, "human_code": True})
        return opt

    def _policy_update_enabled(self, it: int) -> bool:
        if it < self.cfg.wm_only_iters:
            return False
        return self._resume_wm_warmup_until is None or it >= self._resume_wm_warmup_until

    def _current_pi_lr_mult(self, it: int) -> float:
        c = self.cfg
        if self._decay_at is None:
            return float(c.pi_lr_mult)
        frac = min(1.0, max(0.0, (it - self._decay_at) / max(c.lr_decay_len, 1)))
        return float(c.pi_lr_mult + (1.0 - c.pi_lr_mult) * frac)

    def _shoe_id(self, f: torch.Tensor) -> torch.Tensor:
        return self._clip_shoe_id[self.motion.clip_id[f]]

    def _build_env_noise_scale(self) -> torch.Tensor:
        N, dev = self.uenv.num_envs, self.device
        lo = float(self.cfg.action_noise_min_frac)
        if not (0.0 <= lo <= 1.0):
            raise ValueError(f"action_noise_min_frac must be in [0, 1], got {lo}")
        if lo >= 1.0 or N <= 1:
            return torch.ones((N, 1), dtype=torch.float32, device=dev)
        scale = torch.ones(N, dtype=torch.float32, device=dev)
        for sid in torch.unique(self._env_shoe_id).tolist():
            idx = (self._env_shoe_id == int(sid)).nonzero(as_tuple=False).squeeze(-1)
            scale[idx] = 1.0 if idx.numel() <= 1 else torch.linspace(lo, 1.0, idx.numel(), device=dev)
        return scale.unsqueeze(-1)

    def _build_networks(self):
        c, dev = self.cfg, self.device
        self._clip_shoe_id = getattr(
            self.cmd, "clip_shoe_id", torch.zeros(len(self.motion.names), dtype=torch.long, device=dev)
        ).to(dev)
        self._env_shoe_id = getattr(
            self.cmd, "env_shoe_id", torch.zeros(self.uenv.num_envs, dtype=torch.long, device=dev)
        ).to(dev)
        conditioned = c.human_mode != "off"
        if conditioned != (c.human_target is not None) or (conditioned and not c.impedance_action):
            raise ValueError("2b requires PRE targets and impedance control")
        self.stateful_tendon_power = bool(conditioned and self.cmd.compliant_tendons is not None)
        action_dim = self.nm
        if c.impedance_action:
            self.impedance = ImpedanceMuscleMapper(
                self.cmd.info.m, self.cmd.kin, self.cmd.geo, self.motion.q, self.uenv.step_dt, dev,
                ref_qd=self.motion.qd, muscle=self.muscle if c.impedance_act_aware else None,
                tau_act=c.impedance_tau_act, omega_n=c.impedance_omega_n, zeta=c.impedance_zeta,
                tau_cap_frac=c.impedance_tau_cap_frac, reg=c.impedance_reg, pgd_iters=c.impedance_pgd_iters,
                metabolic_reg=c.impedance_metabolic_reg, metabolic_reg_clip=c.impedance_metabolic_reg_clip,
                cocontract_scale=c.impedance_cocontract_scale,
                recruitment_knee_target=c.recruitment_knee_target,
                recruitment_bi_multiplier=c.recruitment_bi_multiplier,
                passive_joints=self.cmd.passive_joints,
            )
            action_dim = 3 * self.impedance.nq
        self.action_dim = action_dim
        self._sync_noise_schedule()
        self.imp_state_dim = action_dim if c.impedance_action and c.impedance_tau_act > 0 else 0
        foot_kin, shoe_prior, contact_dyn = None, None, None
        if c.wm_contact_head:
            kin = self.cmd.kin
            tracked = [kin.body_names[i] for i in kin.tracked_idx]
            all_b = not all(n in tracked for n in ("calcn_r", "calcn_l"))
            names = kin.body_names if all_b else tracked
            foot_idx = tuple(names.index(n) for n in ("calcn_r", "calcn_l"))
            foot_kin = (kin, foot_idx, self.cmd.shoe_contact.sole_probes_by_shoe, all_b)
            if c.wm_shoe_prior:
                shoe_prior = self.cmd.shoe_contact.shoe_prior_data(include_material=bool(c.wm_shoe_material))
                if c.wm_contact_drift:
                    contact_dyn = ShoeImpulseDynamics(
                        self.cmd.info.m,
                        str(dev),
                        body_inertia_updates=self.cmd.shoe_contact._groups[0].body_inertia_updates,
                    )
        mtp_idx = tuple(self.cmd.info.indep_names.index(n) for n in self.cmd.passive_joints) if self.cmd.passive_joints else ()
        self.wm = WorldModel(self.nq, self.nm, NUM_TOUCH, c.wm_hidden, structured=c.wm_structured, dt=self.uenv.step_dt,
                             substeps=self.uenv.cfg.decimation, shoe_contact=c.wm_shoe_contact,
                             contact_head=c.wm_contact_head, contact_hidden=c.contact_head_hidden, foot_kin=foot_kin,
                             shoe_prior=shoe_prior, contact_residual=bool(c.wm_shoe_prior and c.wm_contact_residual),
                             contact_dyn=contact_dyn, mtp_idx=mtp_idx, human=conditioned).to(dev)  # fmt: skip
        self.pi = Policy(self.obs_policy.dim, self.obs_goal.dim, action_dim,
                         c.enc_hidden, c.dec_hidden, c.latent_dim, c.init_excitation, raw_output=c.impedance_action, human_target=c.human_target).to(dev)  # fmt: skip
        # overlap_wm: imagination steps a copy of the world model taken at the start of each iteration (sync_wm_imag),
        # so that the world-model updates can run concurrently with the policy update
        self.wm_imag = copy.deepcopy(self.wm).requires_grad_(False) if c.overlap_wm else self.wm
        self._wm_sync = None
        self._wm_context = self.pi.context().detach().clone() if (conditioned and c.overlap_wm) else None
        sc = getattr(self.cmd, "shoe_contact", None)
        self._critic_shoe_feats = (
            sc.critic_shoe_features.to(dev) if (c.critic_shoe_info and sc is not None) else None
        )
        self._critic_use_imp = bool(c.critic_shoe_info and self.imp_state_dim > 0)
        critic_extra_dim = (
            (int(self._critic_shoe_feats.shape[-1]) if self._critic_shoe_feats is not None else 0)
            + (self.imp_state_dim if self._critic_use_imp else 0)
        )
        self.critic = Critic(
            self.obs_policy.dim + self.obs_goal.dim + self.heads.critic_extras_dim() + critic_extra_dim,
            c.critic_hidden, human=conditioned,
        ).to(dev)
        self.critic_targ = self.critic
        if c.critic_target_alpha > 0:
            self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
            self.critic_targ.norm = self.critic.norm  # one input normalizer, updated with the online critic
        assert not c.no_sync or c.fused_adam, "no_sync gates the policy step on the device: needs fused_adam"
        graph = c.cuda_graph
        assert not graph or (c.no_sync and c.fused_adam and not c.empty_cache and str(dev).startswith("cuda")), \
            "cuda_graph needs no_sync, fused_adam, empty_cache off and a CUDA device"
        for net in (self.wm, self.pi, self.critic):
            for m in net.modules():
                if isinstance(m, RunningNorm):
                    m.no_sync = c.no_sync

        if c.wm_opt == "muon":
            self.opt_wm = MuonAdam(self.wm, [self.wm.net], lr=c.lr, betas=(0.9, 0.999), fused=c.fused_adam, capturable=graph,
                                   momentum=c.muon_momentum)  # fmt: skip
        else:
            self.opt_wm = self._make_adam(self.wm.parameters())
        self.energy_head = None
        self.human_stats = {}
        if c.human_mode in ("joint", "head"):
            self.energy_head = human.EnergyResidual().to(dev)
            self.opt_energy = self._make_adam(self.energy_head.parameters(), lr=0.001)
        self.opt_pi = self._build_pi_optimizer()
        self.opt_v = self._make_adam(self.critic.parameters())
        # pi_ema: Polyak average of the policy (parameters and normalizer buffers), the deployed policy
        self.pi_avg, self._ema_n = None, 0
        if c.pi_ema > 0:  # device=dev: the update counter on the GPU too, so a captured EMA step advances it on replay
            self.pi_avg = torch.optim.swa_utils.AveragedModel(
                self.pi, device=dev, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(c.pi_ema), use_buffers=True)
        self.nonfinite = torch.zeros((), dtype=torch.long, device=dev)  # no_sync: skipped non-finite policy updates

    @property
    def deployed(self) -> Policy:
        """The policy that is evaluated, played and checkpointed as "pi": the EMA average with pi_ema, else the live one."""
        return self.pi_avg.module if self.pi_avg is not None else self.pi

    @torch.no_grad()
    def ema_update(self):
        """One EMA step of the deployed policy after a policy update: the first call copies the live policy (as
        AveragedModel does), later ones take AveragedModel's lerp without its host-side first-call test."""
        if self.pi_avg is None:
            return
        if self._ema_n == 0:
            self.pi_avg.update_parameters(self.pi)
        else:
            avg = list(self.pi_avg.module.parameters()) + list(self.pi_avg.module.buffers())
            live = [t.detach() for t in list(self.pi.parameters()) + list(self.pi.buffers())]
            torch._foreach_lerp_(avg, live, 1 - self.cfg.pi_ema)
            self.pi_avg.n_averaged += 1
        self._ema_n += 1

    # ------------------------------------------------------------------ analytic pieces
    def update_reward_curriculum(self, it: int) -> None:
        """Linearly anneal ``mimic_grf*`` weights from ``grf_init_scale`` to ``1.0`` across training."""
        c = self.cfg
        if c.grf_curriculum_iters <= 0 or not bool(self._grf_mask.any()):
            return
        progress = min(1.0, max(0.0, (it - c.grf_warmup_iters) / c.grf_curriculum_iters))
        scale = c.grf_init_scale + (1.0 - c.grf_init_scale) * progress
        self.reward_w.copy_(torch.where(self._grf_mask, self.reward_w0 * scale, self.reward_w0))
        if self.collector is None:
            for i, rc in enumerate(self.uenv.reward_manager._term_cfgs):
                if self._grf_mask[i]:
                    rc.weight = float(self.reward_w[i].item() / self.reward_scale)

    def step_explore_noise(self, noise_state: torch.Tensor | None) -> torch.Tensor | None:
        """Next per-env impedance exploration noise (correlated AR(1) and/or shoe-balanced stratified)."""
        c = self.cfg
        if not c.impedance_action or c.action_noise <= 0.0:
            return None
        if noise_state is not None:
            sigma = c.action_noise * self._env_noise_scale
            return self._noise_rho * noise_state + (self._noise_innov * sigma) * torch.randn_like(noise_state)
        if c.action_noise_min_frac < 1.0:
            sigma = c.action_noise * self._env_noise_scale
            return sigma * torch.randn((self.uenv.num_envs, self.action_dim), device=self.device)
        return None

    def map_action(self, pi_mod: Policy, obs: torch.Tensor, goal: torch.Tensor, S, f: torch.Tensor, *,
                   noise: float = 0.0, imp_state: torch.Tensor | None = None, return_imp_state: bool = False,
                   raw_noise: torch.Tensor | None = None):
        """Evaluate ``pi_mod`` and map impedance parameters (when enabled) to bounded muscle excitations ``[0, 1]^nm``."""
        raw = pi_mod(obs, goal)
        if not pi_mod.raw_output:
            u = networks.explore(raw, noise, self.cfg.action_noise_dist).to(raw.dtype) if noise > 0 else raw
            return (u, None) if return_imp_state else u
        assert self.impedance is not None
        if raw_noise is not None:
            raw = raw + raw_noise
        elif noise > 0:
            raw = raw + noise * torch.randn_like(raw)
        next_imp = self.impedance.filter_theta(raw, imp_state) if self.imp_state_dim else raw
        m = self.motion
        f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])
        imp = self._imp_call if (self._imp_call is not None and torch.is_grad_enabled()) else self.impedance
        if self.cfg.human_mode in ("control", "joint"):
            u = imp(S, f1, next_imp, human_code=pi_mod.human_code.tanh()).to(raw.dtype)
        else:
            u = imp(S, f1, next_imp).to(raw.dtype)
        return (u, next_imp) if return_imp_state else u

    def _wm_ctx(self):
        return self._wm_context if self._wm_context is not None else self.pi.context()

    def _body_step(self, wm, S, act, act1, shoe_state, fk=None, *, return_grf: bool = False):
        ctx = self._wm_ctx() if wm is self.wm else self.pi.context()
        if self.cfg.wm_shoe_impulse:
            free, touch_n = wm.step(S, act, act1, residual=True, context=ctx)
            out = self.wm_shoe.advance_impulse(S, free, shoe_state, return_grf=return_grf)
            return (out[0], touch_n, out[1], out[2]) if return_grf else (out[0], touch_n, out[1])
        wrench, w0 = None, None
        if self.wm_shoe is not None:
            w0, next_shoe_state = self.wm_shoe.contact_step(S, shoe_state, fk=fk)
            wrench = self.wm_shoe.features(S, w0)
        else:
            next_shoe_state = shoe_state
        body, touch_n = wm.step(S, act, act1, wrench, fk=fk, context=ctx)
        if not return_grf:
            return body, touch_n, next_shoe_state
        # Return start-of-step force; policy_update averages f_t and f_{t+1} (evaluated once on S_{t+1}).
        return body, touch_n, next_shoe_state, w0[..., :3]

    def _wm_rollout(self, s, act, a, shoe_state=None, touch0=None, shoe_id=None):
        S, act = unflatten_body(s[:, 0], self.nq), act[:, 0]
        if self.cfg.wm_contact_head:
            t0 = touch0 if touch0 is not None else s.new_zeros(s.shape[0], NUM_TOUCH)
            S = S + (act, t0)
        preds, touch, contacts, activations = [], [], [], []
        for j in range(self.cfg.wm_window):
            act1, _ = self.muscle.step(act, a[:, j])
            if self.cfg.wm_contact_head:
                body1, touch_n, contact_n = self.wm.step(S, act, act1, return_contact=True, shoe_id=shoe_id, context=self._wm_ctx())
                S = body1 + (act1, self.wm.touch(touch_n))
                contacts.append(contact_n)
            else:
                S, touch_n, shoe_state = self._body_step(self.wm, S, act, act1, shoe_state)
            act = act1
            if self.cfg.human_target is not None:
                activations.append(act)
            preds.append(S), touch.append(touch_n)
        out = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6)) + (torch.stack(touch, 1),)
        if contacts:
            out += (torch.stack(contacts, 1),)
        return out + (torch.stack(activations, 1),) if activations else out

    def _wm_err(self, S_hat, s1, touch1, mask, contact=None):
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        e = (self.wm.state_error(S_hat[:6], unflatten_body(s1, self.nq)) / std) ** 2  # (B, k, D)
        e = e.mean(-1)
        e_touch = ((S_hat[6] - self.wm.touch_norm(touch1)) ** 2).mean(-1)
        loss = (e * mask).sum() / s1.shape[0] + self.cfg.touch_loss_weight * (e_touch * mask).sum() / s1.shape[0]
        if contact is not None:
            if self.wm.contact_residual:
                e_contact = (((S_hat[7] - contact) / self.wm.contact_res_norm.std()) ** 2).mean(-1)
            else:
                e_contact = ((S_hat[7] - self.wm.contact_norm(contact)) ** 2).mean(-1)
            loss = loss + self.cfg.contact_loss_weight * (e_contact * mask).sum() / s1.shape[0]
        return loss, e[:, -1], (e_touch * mask).sum() / mask.sum().clamp(min=1)

    def _critic_extra_feats(self, f: torch.Tensor, imp_state: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        feats = []
        if self._critic_shoe_feats is not None:
            feats.append(self._critic_shoe_feats[self._shoe_id(f)])
        if self._critic_use_imp:
            feats.append(
                torch.tanh(imp_state).detach()
                if imp_state is not None
                else torch.zeros((f.shape[0], self.imp_state_dim), dtype=torch.float32, device=f.device)
            )
        return tuple(feats)

    def _imag_step(self, S, hist, f, a_last, imp_state=None):
        """One imagined step from S. Also returns the critic input of S (detached), for the critic's targets: it is
        made of the observation the policy reads here (the observation has no history), so every imagined state's
        muscle geometry is evaluated once."""
        ctx = StepCtx(S, f, a_last)
        obs, goal = self.obs_policy.assemble(hist, ctx), self.obs_goal.assemble(None, ctx)
        a, next_imp = self.map_action(self.pi, obs, goal, S, f, imp_state=imp_state, return_imp_state=True)
        x = torch.cat((obs, goal, self.heads.critic_extras(ctx), *self._critic_extra_feats(f, imp_state)), -1).detach()
        act1, _ = self.muscle.step(S[6], a)
        grf_xyz = None
        if self.wm_imag.contact_head:
            body1, touch_n, contact_n = self.wm_imag.step(
                S, S[6], act1, fk=None if self.wm_imag._foot_all else ctx.cache.get("fk"),
                return_contact=True, shoe_id=self._shoe_id(f), context=self.pi.context(),
            )
            next_shoe_state, grf_xyz = None, self.wm_imag.contact_force_xyz(S, contact_n)
        elif self.wm_shoe is not None:
            body1, touch_n, next_shoe_state, grf_xyz = self._body_step(
                self.wm_imag, S, S[6], act1, S[8], fk=ctx.cache.get("fk"), return_grf=True
            )
        else:
            body1, touch_n, next_shoe_state = self._body_step(
                self.wm_imag, S, S[6], act1, None, fk=ctx.cache.get("fk")
            )
        S1 = body1 + (act1, self.wm_imag.touch(touch_n))
        if next_shoe_state is not None:
            S1 += (next_shoe_state,)
        f1 = f + 1
        return S1, a, self.obs_policy.push(hist, StepCtx(S1, f1, a)), f1, grf_xyz, x, next_imp

    def _reward_term(self, S, f, a, a_prev, grf_xyz=None):
        ctx = StepCtx(S, f, a, a_prev)
        if grf_xyz is not None:
            ctx.cache["grf_xyz"] = grf_xyz
        r = sum(self.reward_w[i] * fn(self.heads, ctx, **p) for i, (fn, _, p) in enumerate(self.reward_terms))
        alive = torch.ones_like(r)
        for fn, p in self.fail_terms:
            alive = alive * (1 - fn(self.heads, ctx, **p))
        return r, 1 - alive

    def _critic_input(self, S, f, a, imp_state=None):
        """The critic's input: decoder observation, goal, privileged reference errors, and optional shoe/impedance state."""
        ctx = StepCtx(S, f, a)
        return torch.cat(
            (
                self.obs_policy.assemble(None, ctx),
                self.obs_goal.assemble(None, ctx),
                self.heads.critic_extras(ctx),
                *self._critic_extra_feats(f, imp_state),
            ),
            -1,
        )

    def value(self, x, context=None):
        """Bootstrap value: the target critic, optionally clamped to the attainable maximum."""
        v = self.critic_targ(x, context)
        return v.clamp(max=self.max_step_reward / (1 - self.cfg.gamma)) if self.cfg.value_clip else v

    @torch.no_grad()
    def update_critic_targ(self):
        if self.critic_targ is not self.critic:
            for pt, p in zip(self.critic_targ.parameters(), self.critic.parameters(), strict=True):
                pt.lerp_(p, 1 - self.cfg.critic_target_alpha)

    def lr_at(self, it: int) -> float:
        c = self.cfg
        if it >= c.lr_decay_iters:
            return c.lr * 0.03
        return c.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / c.lr_decay_iters)))

    # ------------------------------------------------------------------ updates
    def _mirror_windows(self, w: dict, n: int) -> dict:
        """The first n windows replaced by their left-right mirror images (body states, activations, excitations,
        touch); the episode-end mask is the same for a window and its image."""
        out = dict(w)
        mb = lambda x: flatten_body(self.mirror.body(unflatten_body(x, self.nq)))  # noqa: E731
        for k, fn in (("s", mb), ("s1", mb), ("act", self.mirror.muscles), ("a", self.mirror.muscles), ("touch1", self.mirror.touch)):
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        if "touch" in out:
            out["touch"] = torch.cat((self.mirror.touch(w["touch"][:n]), w["touch"][n:]))
        if "lm0" in out:
            out["lm0"] = torch.cat((self.mirror.muscles(w["lm0"][:n]), w["lm0"][n:]))
        if "contact" in out:
            c = w["contact"][:n]
            wlen = c.shape[-1] - 4
            w_sign = c.new_tensor(([1.0, -1.0, 1.0, -1.0, 1.0, -1.0] if wlen == 12 else [1.0, -1.0, 1.0]))
            imp = c[..., :wlen].view(*c.shape[:-1], 2, wlen // 2).flip(-2) * w_sign
            hf = c[..., wlen:].view(*c.shape[:-1], 2, 2).flip(-2).flatten(-2)
            out["contact"] = torch.cat((torch.cat((imp.flatten(-2), hf), -1), w["contact"][n:]))
        return out

    @staticmethod
    def _safe_step(opt, params, gn: torch.Tensor, no_sync: bool, ok: torch.Tensor | None = None) -> torch.Tensor:
        finite = torch.isfinite(gn) if ok is None else (torch.isfinite(gn) & ok)
        if no_sync:
            for p in params:
                if p.grad is not None:
                    p.grad.copy_(torch.where(finite, p.grad, 0.0))
            gated_step(opt, finite)
        elif bool(finite):
            opt.step()
        return finite

    def _set_human_stat(self, key: str, value: torch.Tensor | float) -> None:
        if not torch.is_tensor(value):
            self.human_stats[key] = value
            return
        val = value.detach()
        buf = self.human_stats.get(key)
        if torch.is_tensor(buf) and buf.shape == val.shape and buf.dtype == val.dtype and buf.device == val.device:
            buf.copy_(val)
        else:
            self.human_stats[key] = val.clone()

    def _prepare_human_graph_state(self) -> None:
        """Initialize reference phase and persistent device stat buffers before CUDA graph capture."""
        if self.cfg.human_target is None:
            return
        if not hasattr(self, "human_phase"):
            self.human_phase, self.dev_clip = human.reference_phase(self.motion, self.cfg.human_phase_bins)
        dev = self.device
        f0 = lambda: torch.zeros((), dtype=torch.float32, device=dev)  # noqa: E731
        b0 = lambda: torch.zeros((), dtype=torch.bool, device=dev)  # noqa: E731
        self.human_stats.setdefault("wm_I_vs_R", f0())
        labels = ("C_R", "I", "C_I") if self.energy_head is not None else ("I",)
        for label in labels:
            self.human_stats.setdefault(f"{label}_valid", b0())
            self.human_stats.setdefault(f"{label}_min_count", f0())
            for suffix in ("Dev3", "FR3", "delta_pct", "power_loss", "delta_loss"):
                self.human_stats.setdefault(f"{label}_{suffix}", f0())
        self.human_stats.setdefault("paired_valid", b0())
        self.human_stats.setdefault("code_grad", f0())
        for i in range(4):
            self.human_stats.setdefault(f"z_{i}", f0())

    def _power_only(self, q, qd, activation, excitation):
        length, velocity = self.heads.geo.length_velocity(q, qd)
        cap, _ = self.heads.geo.hill_gains(length, velocity)
        return self.heads.metabolics.net_power_w_kg(length, velocity, cap, activation, excitation) + BASAL_COEFF_W_KG

    def _power_with_features(self, q, qd, activation, excitation):
        length, velocity = self.heads.geo.length_velocity(q, qd)
        cap, _ = self.heads.geo.hill_gains(length, velocity)
        net, x = self.heads.metabolics.net_power_w_kg(
            length, velocity, cap, activation, excitation, energy_groups=self.impedance.energy_groups
        )
        return net + BASAL_COEFF_W_KG, x

    def _power(self, state, activation, excitation, features=False):
        if features:
            fn = self.power_feat_fn if torch.is_grad_enabled() else self._power_with_features
            return fn(state[4], state[5], activation, excitation)
        fn = self.power_fn if torch.is_grad_enabled() else self._power_only
        return fn(state[4], state[5], activation, excitation)

    def _fiber_power_only(self, a_curr, u_curr, lm, vf, fce, fl):
        return self.heads.metabolics._power_from_fiber_state(a_curr, u_curr, lm, vf, fce, fl) + BASAL_COEFF_W_KG

    def _fiber_power_with_features(self, a_curr, u_curr, lm, vf, fce, fl):
        net, x = self.heads.metabolics._power_from_fiber_state(
            a_curr, u_curr, lm, vf, fce, fl, energy_groups=self.impedance.energy_groups
        )
        return net + BASAL_COEFF_W_KG, x

    def _rollout_tendon_power(self, q_seq, qd_seq, a_seq, exc_seq, lm0, *, time_dim: int, features: bool = False):
        use_comp = torch.is_grad_enabled()
        lv_fn = self._geo_lv_fn if use_comp else self.heads.geo.length_velocity
        step_fn = self._tendon_step_fn if use_comp else self.heads.metabolics.step_compliant_tendon
        L_seq, _ = lv_fn(q_seq, qd_seq)
        H = exc_seq.shape[time_dim]
        L_steps = L_seq.unbind(time_dim)
        a_steps = a_seq.unbind(time_dim)
        dt = float(self.uenv.step_dt)
        lm = lm0
        lms, vfs, fces, fls = [], [], [], []
        for t in range(H):
            lm, vf, fce, fl = step_fn(L_steps[t], L_steps[t + 1], a_steps[t], a_steps[t + 1], lm, dt=dt)
            lms.append(lm), vfs.append(vf), fces.append(fce), fls.append(fl)
        a_curr = torch.stack(a_steps[1:], dim=time_dim).to(L_seq.dtype).clamp(0.0, 1.0)
        u_curr = exc_seq.to(L_seq.dtype).clamp(0.0, 1.0)
        args = (a_curr, u_curr, torch.stack(lms, dim=time_dim), torch.stack(vfs, dim=time_dim),
                torch.stack(fces, dim=time_dim), torch.stack(fls, dim=time_dim))
        if features:
            return (self._fiber_power_feat_fn if use_comp else self._fiber_power_with_features)(*args)
        return (self._fiber_power_fn if use_comp else self._fiber_power_only)(*args)

    def wm_update(self):
        c = self.cfg
        w = self.buffer.sample_windows(c.wm_batch, c.wm_window)
        if self.mirror is not None:
            w = self._mirror_windows(w, int(c.wm_batch * c.wm_mirror))
        S_hat = self.wm_rollout(
            w["s"], w["act"], w["a"], w.get("shoe_state"), w.get("touch"),
            self._shoe_id(w["f0"]) if c.wm_contact_head else None,
        )
        loss, e_last, e_touch = self.wm_err(S_hat, w["s1"], w["touch1"], w["mask"], w.get("contact"))
        if c.human_target is not None:
            mask = w["mask"].bool() & ~w["done"].bool()
            if self.stateful_tendon_power and "lm0" in w:
                s0 = unflatten_body(w["s"][:, 0], self.nq)
                q_seq = torch.cat((s0[4].unsqueeze(1), S_hat[4]), dim=1)
                qd_seq = torch.cat((s0[5].unsqueeze(1), S_hat[5]), dim=1)
                a_seq = torch.cat((w["act"][:, :1], S_hat[-1]), dim=1)
                pred = self._rollout_tendon_power(q_seq, qd_seq, a_seq, w["a"], w["lm0"], time_dim=1)
                if "power" in w and self.mirror is None:
                    replay = w["power"]
                else:
                    with torch.no_grad():
                        s1_b = unflatten_body(w["s1"], self.nq)
                        q_r = torch.cat((s0[4].unsqueeze(1), s1_b[4]), dim=1)
                        qd_r = torch.cat((s0[5].unsqueeze(1), s1_b[5]), dim=1)
                        act_last, _ = self.muscle.step(w["act"][:, -1], w["a"][:, -1])
                        a_r = torch.cat((w["act"], act_last.unsqueeze(1)), dim=1)
                        replay = self._rollout_tendon_power(q_r, qd_r, a_r, w["a"], w["lm0"], time_dim=1)
            else:
                act = S_hat[-1].flatten(0, 1)
                action = w["a"].flatten(0, 1)
                pred = self._power(tuple(x.flatten(0, 1) for x in S_hat[:6]), act, action).view_as(mask)
                if "power" in w and self.mirror is None:
                    replay = w["power"]
                else:
                    with torch.no_grad():
                        actual, _ = self.muscle.step(w["act"].flatten(0, 1), action)
                        replay = self._power(unflatten_body(w["s1"].flatten(0, 1), self.nq), actual, action).view_as(mask)
            aux = human.power_consistency(pred, replay, mask)
            self._set_human_stat("wm_I_vs_R", aux)
            loss = loss + c.wm_window * c.human_wm_weight * aux
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        wm_gn = nn.utils.clip_grad_norm_(self.wm.parameters(), c.grad_clip)
        self._safe_step(self.opt_wm, self.wm.parameters(), wm_gn, c.no_sync)
        m = w["mask"][:, -1]
        return loss.detach() / c.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1), e_touch.detach()

    def sample_valid_starts(self, B: int):
        starts, hists, n = [], [], 0
        m, H = self.motion, self.cfg.horizon
        include_tr = self.cfg.human_target is not None
        if self.cfg.no_sync:
            # fixed-size selection without reading the valid count on the host: stable-sort the valid candidates first
            # (only starts within H frames of a clip end are invalid: a few % of the KIT clips' frames)
            s, h = self.buffer.sample_starts(2 * B, self.hist, include_transition=include_tr)
            f = s["f"]
            ok = f + H <= m.clip_end[m.clip_id[f]]
            if self.guard_passive:
                ok = ok & s["valid"]
            idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
            if self.guard_passive or include_tr:
                idx = torch.where(ok[idx], idx, idx[0])
            return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
        while n < B:
            s, h = self.buffer.sample_starts(2 * B, self.hist, include_transition=include_tr)
            f = s["f"]
            ok = f + H <= m.clip_end[m.clip_id[f]]
            if self.guard_passive:
                ok = ok & s["valid"]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    def _paired_starts(self, batch):
        if not hasattr(self, "human_phase"):
            self.human_phase, self.dev_clip = human.reference_phase(self.motion, self.cfg.human_phase_bins)
        starts, history = self.sample_valid_starts(4 * batch)
        f = starts["f"]
        bins = self.cfg.human_phase_bins
        f_max = self.human_phase.shape[0] - 1
        phase = self.human_phase[(f + 1).clamp(max=f_max)]
        end_phase = self.human_phase[(f + self.cfg.horizon).clamp(max=f_max)]
        group = self.motion.clip_id[f] * bins + phase
        cells = self.dev_clip.numel() * bins
        # Random candidates within each cell. Interleave their ranks to balance sparse cells.
        valid = (phase >= 0) & (end_phase >= 0) & ~starts["done"].bool()
        key = torch.where(valid, group, cells)
        order = key.argsort(stable=True)
        sorted_key = key[order]
        rank = torch.arange(len(order), device=f.device) - torch.searchsorted(sorted_key, sorted_key)
        priority = torch.where(sorted_key == cells, len(order), rank)
        idx = order[priority.argsort(stable=True)[:batch]]
        return {k: v[idx] for k, v in starts.items()}, {k: v[idx] for k, v in history.items()}

    def _paired_error(self, power, frames, valid, label):
        pair, ok, counts = human.paired_means(
            power, self.motion.clip_id[frames], self.human_phase[frames], valid,
            self.dev_clip, self.cfg.human_phase_bins,
        )
        absolute, delta = human.pair_errors(pair, self.pi.human_target, ok)
        for key, value in (
            (label + "_valid", ok),
            (label + "_min_count", counts.min()),
            (label + "_Dev3", pair[0]),
            (label + "_FR3", pair[1]),
            (label + "_delta_pct", 100 * (pair[0] - pair[1]) / pair[1].clamp_min(1e-6)),
            (label + "_power_loss", absolute),
            (label + "_delta_loss", delta),
        ):
            self._set_human_stat(key, value)
        return absolute, delta, ok

    def _fit_energy(self, starts):
        with torch.no_grad():
            act, _ = self.muscle.step(starts["act"], starts["a"])
            s1_body = unflatten_body(starts["s1"], self.nq)
            if self.stateful_tendon_power and "lm" in starts:
                s0_body = unflatten_body(starts["s"], self.nq)
                L_prev, _ = self.heads.geo.length_velocity(s0_body[4], s0_body[5])
                L_curr, _ = self.heads.geo.length_velocity(s1_body[4], s1_body[5])
                net, x, _ = self.heads.metabolics.net_power_from_tendon_step(
                    L_prev, L_curr, starts["act"], act, starts["a"], starts["lm"],
                    dt=float(self.uenv.step_dt), energy_groups=self.impedance.energy_groups,
                )
                power = net + BASAL_COEFF_W_KG
            else:
                power, x = self._power(s1_body, act, starts["a"], True)
        residual = self.energy_head(x, self.pi.human_code.tanh())
        frames = (starts["f"] + 1).clamp(max=self.human_phase.shape[0] - 1)
        valid = ~starts["done"].bool() & (self.human_phase[frames] >= 0)
        absolute, delta, ok = self._paired_error(power + residual, frames, valid, "C_R")
        self.opt_energy.zero_grad(set_to_none=True)
        if self.cfg.no_sync:
            reg = torch.where(valid, residual.square(), 0.0).sum() / valid.sum().clamp_min(1)
            loss = torch.where(ok, absolute + delta + 0.001 * reg, 0.0)
            loss.backward()
            e_gn = nn.utils.clip_grad_norm_(self.energy_head.parameters(), 1.0)
            self._safe_step(self.opt_energy, self.energy_head.parameters(), e_gn, True, ok=ok)
        elif bool(ok):
            loss = absolute + delta + 0.001 * residual[valid].square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(self.energy_head.parameters(), 1.0, error_if_nonfinite=True)
            self.opt_energy.step()

    def policy_update(self):
        c, dev, HZ, B = self.cfg, self.device, self.cfg.horizon, self.cfg.pi_batch
        context = self.pi.context()
        if context is not None:
            context = context.detach()
        if context is None:
            s, h = self.sample_valid_starts(B)
        else:
            s, h = self._paired_starts(B)
            if self.energy_head is not None:
                self._fit_energy(s)
                self.energy_head.requires_grad_(False)
        S = unflatten_body(s["s"], self.nq) + (s["act"], s["touch"])
        f, a_last = s["f"], s["last_a"]
        with torch.no_grad():
            S_h = unflatten_body(h["s"], self.nq) + (h["act"], h["touch"])
            hist = self.obs_policy.init_history(StepCtx(S_h, h["f"], h["last_a"]))
        if self.wm_imag is self.wm:  # (overlap_wm: the copy never needs gradients, and the original trains concurrently)
            set_requires_grad(self.wm, False)
        set_requires_grad(self.critic, False)
        S0 = S
        if self.wm_shoe is not None:
            S += (s["shoe_state"],)
        Ss, As, Aps, Fs, Gs = [], [], [], [], []
        if c.use_critic:  # critic inputs of S_0 .. S_H, written in place (MS-Human-700: ~2 GB at 4096 x 33 states)
            X = torch.empty(HZ + 1, B, self.critic.norm.mean.shape[0], device=dev)
        step = self.imag_step
        if c.remat_imagination and self.wm_shoe is not None:
            # use_reentrant=False retains custom ctx attributes (Warp's wp.Tape) across all steps;
            # flatten pytrees so use_reentrant=True skips saving tapes on pass 1 while tracking every tensor.
            dummy = torch.zeros((), device=dev, requires_grad=True)

            def step(*args):
                flat_in, in_spec = tree_flatten(args)
                t_idx = [i for i, v in enumerate(flat_in) if torch.is_tensor(v)]
                out_spec = []

                def _inner(_d, *t_vals):
                    buf = list(flat_in)
                    for i, v in zip(t_idx, t_vals, strict=True):
                        buf[i] = v
                    flat_out, spec = tree_flatten(self.imag_step(*tree_unflatten(buf, in_spec)))
                    out_spec.append(spec)
                    return tuple(flat_out)

                flat_out = torch.utils.checkpoint.checkpoint(
                    _inner, dummy, *(flat_in[i] for i in t_idx), use_reentrant=True
                )
                return tree_unflatten(list(flat_out), out_spec[0])
        elif c.remat_imagination:  # recompute each step in the backward pass instead of keeping its activations
            step = lambda *x: torch.utils.checkpoint.checkpoint(self.imag_step, *x, use_reentrant=False)  # noqa: E731
        clipped = []  # per imagined step (filled by the backward pass): fraction of trajectories clipped
        use_grf = c.wm_contact_head or self.wm_shoe is not None
        imp_state = s["imp_state"] if self.imp_state_dim else None
        for t in range(HZ):
            Aps.append(a_last)
            S, a_last, hist, f, grf_xyz, x, next_imp = step(S, hist, f, a_last, imp_state)
            if self.imp_state_dim:
                imp_state = next_imp
            if c.state_grad_clip > 0:
                live = [i for i, xh in enumerate(hist) if xh is not None]
                tail = (imp_state,) if self.imp_state_dim else ()
                out = ClipRowGrad.apply(c.state_grad_clip, B, clipped, *S, a_last, *(hist[i] for i in live), *tail)
                S, a_last = out[: len(S)], out[len(S)]
                hist = list(hist)
                for i, xh in zip(live, out[len(S) + 1 : len(S) + 1 + len(live)], strict=True):
                    hist[i] = xh
                if self.imp_state_dim:
                    imp_state = out[-1]
            Ss.append(S[: len(S0)]), As.append(a_last), Fs.append(f)
            if use_grf:
                Gs.append(grf_xyz)
            if c.use_critic:
                X[t] = x.detach()
        if use_grf and c.wm_shoe_contact:
            w_end, _ = self.wm_shoe.contact_step(S, S[8])
            f_seq = [*Gs, w_end[..., :3]]
            Gs = [0.5 * (f_seq[t] + f_seq[t + 1]) for t in range(HZ)]
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(len(S0)))
        r, d = self.reward_term(S_all, flat(Fs), flat(As), flat(Aps), flat(Gs) if use_grf else None)
        r, d = r.view(HZ, B), d.view(HZ, B)
        if c.cuda_graph:  # the survival products as a loop: cumprod's backward tests for zeros on the host
            acc, cs = torch.ones_like(d[0]), []
            for t in range(HZ):
                acc = acc * (1 - d[t])
                cs.append(acc)
            alive = torch.stack(cs)
        else:
            alive = torch.cumprod(1 - d, 0)  # c_{t+1}
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
        disc = c.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
        J = (disc * c_t * r).sum(0)
        surv = alive[-1]
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        if c.use_critic:
            x_last = self.critic_input(S, f, a_last, imp_state)
            X[HZ] = x_last.detach()
            J = J + (c.gamma**HZ) * surv * self.value(x_last, context)
        loss = -J.mean()
        if context is not None:
            valid = (alive.detach() > 0.5).flatten()
            if self.stateful_tendon_power and "lm" in s:
                q_seq = torch.stack([S0[4]] + [St[4] for St in Ss], dim=0)
                qd_seq = torch.stack([S0[5]] + [St[5] for St in Ss], dim=0)
                a_seq = torch.stack([S0[6]] + [St[6] for St in Ss], dim=0)
                power_seq, feat_seq = self._rollout_tendon_power(
                    q_seq, qd_seq, a_seq, torch.stack(As, dim=0), s["lm"], time_dim=0, features=True,
                )
                power, features = power_seq.flatten(0, 1), feat_seq.flatten(0, 1)
            else:
                power, features = self._power(S_all, S_all[6], flat(As), True)
            absolute, delta, ok = self._paired_error(power, flat(Fs), valid, "I")
            raw = absolute + delta
            raw_aux = 0.0
            if self.energy_head is not None:
                corrected = power + self.energy_head(features, context[3:])
                absolute, delta, ok_head = self._paired_error(corrected, flat(Fs), valid, "C_I")
                ok = ok & ok_head
                if c.human_mode == "joint":
                    raw_aux = c.human_raw_weight * raw
            paired = absolute + delta + raw_aux
            if c.human_audit and not (c.cuda_graph and torch.cuda.is_current_stream_capturing()):
                weights = self.pi.dec[-1].weight
                probe = self.it in (0, 24, 99, 249) and bool(ok)
                tracking = torch.autograd.grad(loss, weights, retain_graph=True)[0] if probe else None
                for name, term in (("power", absolute), ("delta", delta), ("paired", paired)):
                    ratio = cosine = float("nan")
                    if probe:
                        grad = torch.autograd.grad(c.human_alpha * term, weights, retain_graph=True)[0]
                        ratio = grad.norm() / tracking.norm().clamp_min(1e-10)
                        cosine = nn.functional.cosine_similarity(grad.flatten(), tracking.flatten(), dim=0)
                    self.human_stats[name + "_decoder_grad_ratio"] = ratio
                    self.human_stats[name + "_decoder_grad_cos"] = cosine
                # Backward hooks on diagnostic probes also record row clipping.
                clipped.clear()
            code = self.pi.human_code.tanh()
            loss = loss + torch.where(ok, c.human_alpha * paired + 0.001 * code.square().mean(), 0)
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        hc_saved = None
        if context is not None:
            hc = self.pi.human_code
            if c.no_sync:
                if hc.grad is not None:
                    hc.grad.copy_(torch.where(ok, hc.grad, 0.0))
                code_grad = hc.grad.norm() if hc.grad is not None else torch.zeros((), device=dev)
                adam = self.opt_pi.adam if isinstance(self.opt_pi, MuonAdam) else self.opt_pi
                st = adam.state.get(hc)
                hc_saved = (
                    hc.detach().clone(),
                    {k: v.clone() for k, v in st.items() if torch.is_tensor(v)} if st else {},
                )
            else:
                if not bool(ok):
                    hc.grad = None
                code_grad = hc.grad.norm() if hc.grad is not None else torch.zeros((), device=dev)
            self._set_human_stat("paired_valid", ok)
            self._set_human_stat("code_grad", code_grad)
            for i, z in enumerate(context[3:]):
                self._set_human_stat(f"z_{i}", z)
        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), c.grad_clip)
        nn.utils.clip_grad_value_(self.pi.parameters(), c.policy_grad_clip_value)
        if c.no_sync:
            # skip a non-finite update without a host read: zero the gradients on the device and gate the optimizer step
            # (parameters and optimizer state unchanged); counted in the log column nonfinite
            self.nonfinite.add_((~torch.isfinite(gn)).long())
        self._safe_step(self.opt_pi, self.pi.parameters(), gn, c.no_sync)
        if hc_saved is not None:
            hc = self.pi.human_code
            hc_prev, st_prev = hc_saved
            adam = self.opt_pi.adam if isinstance(self.opt_pi, MuonAdam) else self.opt_pi
            with torch.no_grad():
                hc.copy_(torch.where(ok, hc, hc_prev))
                st = adam.state.get(hc)
                if st:
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            prev = st_prev.get(k)
                            v.copy_(torch.where(ok, v, prev if prev is not None else torch.zeros_like(v)))
        self.ema_update()
        if self.energy_head is not None:
            self.energy_head.requires_grad_(True)
        clip_frac = torch.stack(clipped).mean() if clipped else torch.zeros((), device=dev)
        if self.wm_imag is self.wm:
            set_requires_grad(self.wm, True)
        set_requires_grad(self.critic, True)
        # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
        v_loss = torch.zeros((), device=dev)
        if c.use_critic:
            # one imagined step at a time: a normalized copy of all (H+1) x B inputs is as large as X itself
            for x in X:
                self.critic.norm.update(x)
            with torch.no_grad():
                V = torch.stack([self.value(x, context) for x in X])
                R = V[-1]
                targets = []
                for t in range(HZ - 1, -1, -1):
                    R = rews[t] + c.gamma * (1 - dones[t]) * ((1 - c.lam) * V[t + 1] + c.lam * R)
                    targets.append(R)
                targets = torch.stack(targets[::-1])  # (H, B)
            Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
            n = Xf.shape[0]
            mb = n // c.critic_minibatches
            for _ in range(c.critic_epochs):
                perm = torch.randperm(n, device=dev)
                for i in range(c.critic_minibatches):
                    idx = perm[i * mb : (i + 1) * mb]
                    v_loss = ((self.critic(Xf[idx], context) - Yf[idx]) ** 2).mean()
                    self.opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    v_gn = nn.utils.clip_grad_norm_(self.critic.parameters(), c.grad_clip)
                    self._safe_step(self.opt_v, self.critic.parameters(), v_gn, c.no_sync)
            self.update_critic_targ()
        return (loss.detach(), v_loss.detach(), (r_sum / HZ / self.max_step_reward).mean(), gn.detach(), surv.mean().detach(),
                clip_frac)  # fmt: skip

    # ------------------------------------------------------------------ simulator
    @torch.no_grad()
    def init_collection(self):
        """A new replay buffer and episode returns, the env's observation, and with collect_graph the collector (it
        writes at the buffer's device-side write head)."""
        c, u = self.cfg, self.uenv
        self.buffer = ReplayBuffer(c.buffer_steps, u.num_envs, self.heads.body_state_dim, self.nm, NUM_TOUCH, self.device,
                                   shoe_state_dim=self.wm_shoe.state_dim if self.wm_shoe is not None else 0,
                                   contact_target_dim=self.wm.contact_dim if c.wm_contact_head else 0,
                                   imp_state_dim=self.imp_state_dim,
                                   validate_transitions=self.guard_passive,
                                   store_power=c.human_target is not None,
                                   store_lm=self.stateful_tendon_power,
                                   cpu_fields=("shoe_state",) if (self.wm_shoe is not None and c.wm_shoe_cpu) else ())  # fmt: skip
        self.ep_ret = torch.zeros(u.num_envs, device=self.device)
        self._collect_imp = torch.zeros(u.num_envs, self.imp_state_dim, device=self.device) if self.imp_state_dim else None
        use_corr = bool(c.impedance_action and c.action_noise > 0.0 and c.action_noise_tau > 0.0)
        self._collect_noise = torch.zeros(u.num_envs, self.action_dim, device=self.device) if use_corr else None
        self._collect_L = self._collect_lm = None
        if self.stateful_tendon_power:
            S0 = self.cmd.read_state()
            self._collect_L = self.heads.geo.length_velocity(S0[4], S0[5])[0].clone()
            self._collect_lm = self.heads.metabolics.init_fiber_length(self._collect_L).clone()
        self.obs = self.env.get_observations()
        self.collector = None
        assert not c.dep or c.collect_graph, "dep runs in the graphed collector: needs collect_graph"
        if c.collect_graph:
            self.buffer.use_device_ptr()
            self.collector = Collector(self, overlap=c.overlap_collect)
        if c.overlap_collect:
            assert c.collect_graph and c.cuda_graph, "overlap_collect overlaps the collection graph with the update graphs"
            self.buffer.use_sample_snapshot(reserve=math.ceil(1.0 / c.utd))  # the most steps one iteration collects
            self.collect_stream = torch.cuda.Stream(device=self.device)

    @torch.no_grad()
    def collect(self, n_steps: int, stats: dict, record=None):
        """n_steps simulator steps into the buffer; their statistics appended to ``stats`` (``record``: a stream the
        statistics are also used on, when collecting on another one)."""
        u, cmd, N = self.uenv, self.cmd, self.uenv.num_envs
        if self.collector is not None:  # collect_graph: the thin simulator wrapper, one CUDA graph per step
            c = self.cfg
            for _ in range(n_steps):
                if self.collector.dep is not None:  # DEP alone until the policy's first update (or dep_init_steps)
                    init = (not self._policy_update_enabled(self.it)) if c.dep_init_steps < 0 else self.sim_steps < c.dep_init_steps * N
                    self.collector.dep_init.fill_(bool(init))
                out = self.collector.step()
                self.sim_steps += N
                for k in self.stats_keys:
                    v = out[k].clone()
                    if record is not None:
                        v.record_stream(record)
                    stats[k].append(v)
            return
        for _ in range(n_steps):
            S = cmd.read_state()
            f = cmd.f.clone()
            ep_step = u.episode_length_buf.clone()
            obs = self.obs
            self.pi.obs_norm.update(obs["policy"])
            self.pi.goal_norm.update(obs["goal"])
            extra = {"shoe_state": self.wm_shoe.snapshot()} if self.wm_shoe is not None else {}
            raw_noise = self.step_explore_noise(self._collect_noise)
            if self._collect_imp is not None:
                extra["imp_state"] = self._collect_imp.clone()
                a, next_imp = self.map_action(
                    self.pi, obs["policy"], obs["goal"], S, f,
                    noise=self.cfg.action_noise, imp_state=self._collect_imp, return_imp_state=True,
                    raw_noise=raw_noise,
                )
            else:
                a = self.map_action(
                    self.pi, obs["policy"], obs["goal"], S, f, noise=self.cfg.action_noise, raw_noise=raw_noise,
                )
            if cmd.shoe_contact is not None:
                cmd.shoe_contact.begin_step()
            obs, rew, dones, _ = self.env.step(a)
            S1 = cmd.read_state()
            done = dones.bool()
            valid = None
            if self.guard_passive:
                S1, valid = cmd.shoe_contact.clean_transition(S, S1)
                done = done | ~valid
                rew = torch.where(valid, rew, 0.0)
                a = torch.where(valid[:, None], a, 0.0)
                extra["valid"] = valid
                stats["invalid_transitions"].append((~valid).sum())
                stats["force_limited_steps"].append(cmd.shoe_contact.force_limited.sum())
                stats["mtp_stop_steps"].append(cmd.shoe_contact.stop_hit.sum())
            contact = None
            if self.cfg.wm_contact_head:
                contact = cmd.shoe_contact.heading_contact_targets(S[1], include_moments=self.wm.contact_dim == 16)
                if valid is not None:
                    contact = torch.where(valid[:, None], contact, 0.0)
                extra["contact"] = contact
            if self.stateful_tendon_power:
                L_curr, _ = self.heads.geo.length_velocity(S1[4], S1[5])
                actual_act, _ = self.muscle.step(S[6], a)
                net, lm_new = self.heads.metabolics.net_power_from_tendon_step(
                    self._collect_L, L_curr, S[6], actual_act, a, self._collect_lm, dt=float(u.step_dt)
                )
                extra["lm"] = self._collect_lm.clone()
                extra["power"] = net + BASAL_COEFF_W_KG
            elif self.cfg.human_target is not None:
                actual_act, _ = self.muscle.step(S[6], a)
                extra["power"] = self._power_only(S1[4], S1[5], actual_act, a)
            self.buffer.add({"s": flatten_body(S), "act": S[6], "touch": S[7], "a": a, "s1": flatten_body(S1), "touch1": S1[7],
                             "r": rew, "f": f, "ep_step": ep_step, "done": done, **extra})  # fmt: skip
            self.wm.update_norms(S, S1, contact, valid=valid, shoe_id=self._env_shoe_id)
            self.sim_steps += N
            self.ep_ret += rew
            stats["r"].append(rew.mean() / self.max_step_reward)
            # per-term share of the normalized step reward (reward manager stores weight * value per term)
            stats["r_terms"].append(u.reward_manager._step_reward.mean(0) * self.reward_scale / self.max_step_reward)
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                T = (ep_step[ids] + 1).float()
                stats["ep_len"].append(T.mean())
                stats["ep_ret"].append((self.ep_ret[ids] / (T * self.max_step_reward)).mean())
                stats["term"].append(u.reset_terminated[ids].float().sum())
                stats["done"].append(float(len(ids)))
                self.ep_ret[ids] = 0.0
                if self._collect_imp is not None:
                    self._collect_imp.copy_(next_imp)
                    self._collect_imp[ids] = 0.0
                if self._collect_noise is not None:
                    self._collect_noise.copy_(raw_noise)
                    self._collect_noise[ids] = 0.0
                obs_dict, _ = u.reset(env_ids=ids)
                obs = TensorDict(obs_dict, batch_size=[N])
                if self._collect_lm is not None:
                    self._collect_lm.copy_(lm_new)
                    self._collect_L.copy_(L_curr)
                    S_rst = cmd.read_state()
                    L_rst, _ = self.heads.geo.length_velocity(S_rst[4][ids], S_rst[5][ids])
                    self._collect_L[ids] = L_rst
                    self._collect_lm[ids] = self.heads.metabolics.init_fiber_length(L_rst)
            else:
                if self._collect_imp is not None:
                    self._collect_imp.copy_(next_imp)
                if self._collect_noise is not None:
                    self._collect_noise.copy_(raw_noise)
                if self._collect_lm is not None:
                    self._collect_lm.copy_(lm_new)
                    self._collect_L.copy_(L_curr)
            self.obs = obs

    # ------------------------------------------------------------------ evaluation-guided resets (BlinkMimic --eprobe_*)
    def _build_probe(self):
        """A second, evaluation-only env of probe worlds, one per tile of eprobe_tile_s of every clip, on the training
        env's own cfg (no noise or randomization exist; no resets). Built at the first sweep, so play and evaluation
        runners never pay for it."""
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper

        c, m, dev = self.cfg, self.motion, self.device
        tile = max(1, round(c.eprobe_tile_s / self.uenv.step_dt))
        tiles = torch.cat([torch.arange(int(m.clip_start[i]), int(m.clip_end[i]) - 1, tile) for i in range(len(m.names))]).to(dev)
        cfg = copy.deepcopy(self.uenv.cfg)
        cfg.scene.num_envs = P = len(tiles)
        cfg.commands[c.command_name].sampling_mode = "fixed"
        cfg.auto_reset = False
        t0 = time.time()
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev))
        pcmd = env.unwrapped.command_manager.get_term(c.command_name)
        assert pcmd.motion.names == m.names and pcmd.motion.num_frames == m.num_frames, "the probe env loaded another motion library"
        self.probe = {"env": env, "cmd": pcmd, "tiles": tiles, "tile": tile, "P": P}
        print(f"eprobe: {P} probe worlds (tiles of {tile} frames over {len(m.names)} clips) built in {time.time() - t0:.0f} s", flush=True)

    @torch.no_grad()
    def eprobe_burst(self, it: int):
        """One sweep of the deployed policy over all clips under evaluation conditions: each probe starts a random lead
        before its tile, exactly on the reference, and runs to its tile's end or the clip's last frame; a finished probe
        keeps stepping on its frozen last frame (ignored). The first failures update ep_fail and the training env's
        focus distribution (eprobe_finish)."""
        if self.probe is None:
            self._build_probe()
        c, m, dev = self.cfg, self.motion, self.device
        env, pcmd, tiles, tile, P = (self.probe[k] for k in ("env", "cmd", "tiles", "tile", "P"))
        u = env.unwrapped
        t0 = time.time()
        lo, hi = (max(0, round(s / u.step_dt)) for s in c.eprobe_lead_s)
        lead = int(torch.randint(lo, hi + 1, (1,)))
        cid = m.clip_id[tiles]
        f0 = torch.maximum(tiles - lead, m.clip_start[cid])
        stop = torch.minimum(tiles + tile, m.clip_end[cid])
        pcmd.fixed_frames, pcmd.f_cap = f0, stop
        obs = TensorDict(u.reset(env_ids=torch.arange(P, device=dev))[0], batch_size=[P])
        pi = self.deployed
        fail_f = torch.full((P,), -1, dtype=torch.long, device=dev)
        failed = torch.zeros(P, dtype=torch.bool, device=dev)
        done = torch.zeros_like(failed)
        imp_state = torch.zeros(P, self.imp_state_dim, device=dev) if (self.imp_state_dim and pi.raw_output) else None
        steps = 0
        for _ in range(lead + tile):
            f_now = pcmd.f.clone()
            S = pcmd.read_state() if pi.raw_output else None
            a, next_imp = self.map_action(
                pi, obs["policy"], obs["goal"], S, f_now, imp_state=imp_state, return_imp_state=True
            )
            if imp_state is not None:
                imp_state = next_imp
            obs, _, dones, _ = env.step(a)
            steps += 1
            first = ~failed & ~done & (u.reset_terminated | ~torch.isfinite(a).all(-1))  # a non-finite world counts as failed
            fail_f = torch.where(first, f_now, fail_f)
            failed |= first
            done |= (pcmd.f >= stop) | dones.bool()  # its tile's end, the clip's last frame or a failure
            if bool(done.all()):
                break
            ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:  # mjlab asks for a reset of ended envs before the next step; they restart, ignored
                if imp_state is not None:
                    imp_state[ids] = 0.0
                obs = TensorDict(u.reset(env_ids=ids)[0], batch_size=[P])
        self.eprobe_finish(it, lead, steps, time.time() - t0, fail_f)

    def focus_from_failures(self, fail: torch.Tensor) -> torch.Tensor | None:
        """The focus reset distribution over bins: the failure weights of each bin spread over the eprobe_win_s before
        it in the same clip (the failure's bin included). None without any failure."""
        if fail.sum() <= 0:
            return None
        m, dev = self.motion, self.device
        nb = m.num_bins
        ar = torch.arange(nb, device=dev)
        nxt = ar + 1  # the next bin of the same clip, or the bin itself at a clip end
        nxt = torch.where((nxt < nb) & (m.bin_clip[nxt.clamp(max=nb - 1)] == m.bin_clip), nxt, ar)
        win = max(1, round(self.cfg.eprobe_win_s / self.cmd.cfg.bin_seconds))
        w = q = fail.clone()
        for _ in range(win):  # w[b] <- w[b + 1] within the clip: after k steps, fail[b + k]
            w = w[nxt] * (nxt != ar).float()
            q = q + w
        return q / q.sum()

    def eprobe_finish(self, it: int, lead: int, steps: int, secs: float, fail_f: torch.Tensor):
        c, m = self.cfg, self.motion
        self.ep_fail.mul_(c.eprobe_decay)
        hit = fail_f[fail_f >= 0]
        self.ep_fail.index_add_(0, m.frame_bin[hit], torch.ones_like(hit, dtype=self.ep_fail.dtype))
        self.cmd.set_focus(self.focus_from_failures(self.ep_fail), c.eprobe_share)
        P = len(fail_f)
        self.probe_fail = len(hit) / P
        clips = sorted({m.names[int(m.clip_id[f])] for f in hit.tolist()})
        print(f"eprobe it {it}: lead {lead} frames, {steps} steps in {secs:.0f} s | {len(hit)}/{P} probes failed in "
              f"{len(clips)} clips {clips[:6]}{' ...' if len(clips) > 6 else ''}", flush=True)  # fmt: skip

    # ------------------------------------------------------------------ one training iteration
    def make_graphs(self):
        """cuda_graph: the world-model and policy updates as Graphed (captured after their warm-up calls); with
        overlap_wm the world model's on its own stream and random state. Returns them."""
        c = self.cfg
        self._prepare_human_graph_state()
        self.graphs = {"wm": Graphed(self.wm_update, lambda: True, own=c.overlap_wm),
                       "policy": Graphed(self.policy_update, lambda: self.pi_avg is None or self._ema_n > 0)}  # fmt: skip
        if c.overlap_wm:
            self.wm_stream = torch.cuda.Stream(device=self.device)
        return self.graphs["wm"], self.graphs["policy"]

    @torch.no_grad()
    def sync_wm_imag(self):
        """overlap_wm: the world model's parameters and normalizers into imagination's copy (on the current stream)."""
        if self._wm_context is not None:
            self._wm_context.copy_(self.pi.context().detach())
        if self.wm_imag is self.wm:
            return
        if self._wm_sync is None:
            self._wm_sync = (list(self.wm_imag.parameters()) + list(self.wm_imag.buffers()),
                             [t.detach() for t in list(self.wm.parameters()) + list(self.wm.buffers())])  # fmt: skip
        torch._foreach_copy_(*self._wm_sync)

    def can_overlap_wm(self, it: int) -> bool:
        """overlap_wm: both update graphs are captured and the policy updates this iteration."""
        g = self.graphs
        return (self.cfg.overlap_wm and self._policy_update_enabled(it) and g is not None and g["wm"].graph is not None
                and g["policy"].graph is not None
                and not (self.cfg.human_audit and it in (0, 24, 99, 249)))  # fmt: skip

    def _updates(self, it: int, agg: dict, wm_update, policy_update):
        """The world-model updates, then the policy update; with overlap_wm (once both are captured) the world-model
        updates run on their own stream concurrently with the policy update, whose imagination steps the copy of the
        world model taken here (one update round older)."""
        c = self.cfg
        if c.overlap_wm:
            self.sync_wm_imag()
        overlap = self.can_overlap_wm(it)
        if overlap:
            main, side = torch.cuda.current_stream(), self.wm_stream
            side.wait_stream(main)
            with torch.cuda.stream(side):
                for _ in range(c.wm_batches):
                    l, e8, et = wm_update(record=main)
        else:
            for _ in range(c.wm_batches):
                l, e8, et = wm_update()
        agg["wm"].append(l), agg["wm8"].append(e8), agg["wmt"].append(et)
        if self._policy_update_enabled(it):
            if c.human_audit and it in (0, 24, 99, 249) and policy_update is not self.policy_update:
                pl, vl, ir, gn, surv, clip = self.policy_update()
            else:
                pl, vl, ir, gn, surv, clip = policy_update()
                if c.human_audit and it not in (0, 24, 99, 249):
                    for name in ("power", "delta", "paired"):
                        self.human_stats[name + "_decoder_grad_ratio"] = float("nan")
                        self.human_stats[name + "_decoder_grad_cos"] = float("nan")
            if c.empty_cache and str(self.device).startswith("cuda"):
                # hand the update's cached blocks back: MuJoCo-Warp allocates outside torch's pool when it steps
                torch.cuda.empty_cache()
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
            agg["clip"].append(clip)
        if overlap:
            main.wait_stream(side)

    def can_overlap(self, it: int) -> bool:
        """overlap_collect: every graph this iteration replays is captured (warm-ups and captures run serially)."""
        col, g = self.collector, self.graphs
        if col is None or not col.overlap or col.graph is None or g is None or g["wm"].graph is None:
            return False
        return (not self._policy_update_enabled(it)) or g["policy"].graph is not None

    def iterate(self, it: int, n: int, stats: dict, agg: dict, wm_update, policy_update):
        """Collect n simulator steps, then the world-model and policy updates; with overlap_collect (once every graph
        is captured) the collection runs on its own stream concurrently with the updates, which sample the buffer as it
        stood before it (see SuperMimicRunnerCfg.overlap_collect)."""
        col = self.collector
        overlap = col is not None and col.overlap
        if overlap and self.can_overlap(it):
            main, side = torch.cuda.current_stream(), self.collect_stream
            col.pull_policy()
            col.push_norms()
            self.buffer.snapshot()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                self.collect(n, stats, record=main)
            self._updates(it, agg, wm_update, policy_update)
            main.wait_stream(side)
            return
        if overlap:
            col.pull_policy()
        self.collect(n, stats)
        if overlap:
            col.push_norms()
            self.buffer.snapshot()
        self._updates(it, agg, wm_update, policy_update)

    # ------------------------------------------------------------------ mjlab runner interface
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        del init_at_random_ep_len  # episodes already start at sampled reference frames
        c, u = self.cfg, self.uenv
        assert not u.cfg.auto_reset, "SuperMimic records terminal states: the training env needs auto_reset=False"
        if c.compile and str(self.device).startswith("cuda") and not self._compiled:
            self._setup_compiled(True)
        self.init_collection()
        self.update_reward_curriculum(self.it)
        logger = self._make_logger()
        stats = {k: [] for k in self.stats_keys}
        self.collect(max(c.warmup_steps, c.wm_window + self.hist + 1), stats)
        if c.cuda_graph:
            # captured sampling reads the buffer's write head and fill level on the device, so the updates are captured
            # at once (after three eager warm-up calls each) instead of once the buffer is full; the policy update's
            # capture waits for the first (eager) EMA copy of the policy
            if self.buffer.ptr_t is None:
                self.buffer.use_device_ptr()
            wm_update, policy_update = self.make_graphs()
        else:
            assert not c.overlap_wm, "overlap_wm overlaps the world-model and policy update graphs: needs cuda_graph"
            self.graphs = None
            wm_update, policy_update = self.wm_update, self.policy_update
        t_start, t_log, step_acc = time.time() - self.wall_offset, time.time(), 0.0
        agg = {"wm": [], "wm8": [], "wmt": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": [], "clip": []}
        start_it = self.it
        for it in range(start_it, start_it + num_learning_iterations):
            self.update_reward_curriculum(it)
            lr = self.lr_at(it)
            pi_mult = self._current_pi_lr_mult(it)
            for o, k in ((self.opt_wm, 1.0), (self.opt_pi, pi_mult), (self.opt_v, 1.0)):
                set_lr(o, lr * k)
            step_acc += 1.0 / c.utd
            n = int(step_acc)
            step_acc -= n
            if c.eprobe_share > 0 and it >= c.eprobe_start and it % c.eprobe_every == 0:
                self.eprobe_burst(it)
            self.iterate(it, n, stats, agg, wm_update, policy_update)
            self.it = it + 1
            if self.it % c.log_interval == 0:
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                mean = lambda x: _nanmean([float(v) for v in x])  # noqa: E731  (collect_graph: NaN = no episode ended)
                ips = c.log_interval / (time.time() - t_log)
                t_log = time.time()
                wall_h = (time.time() - t_start) / 3600
                term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
                row = {"iteration": self.it, "wall_h": wall_h, "sim_steps": self.sim_steps, "wm_loss": mean(agg["wm"]),
                       "wm_err8": mean(agg["wm8"]), "wm_touch": mean(agg["wmt"]), "pi_loss": mean(agg["pi"]), "v_loss": mean(agg["v"]), "imag_rew": mean(agg["ir"]),
                       "pi_gradnorm": mean(agg["gn"]), "imag_survival": mean(agg["surv"]), "sim_rew": mean(stats["r"]),
                       "ep_len": mean(stats["ep_len"]), "ep_ret_norm": mean(stats["ep_ret"]), "term_frac": term_frac,
                       "it_per_s": ips, "lr": lr,
                       "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0}  # fmt: skip
                row.update({key: float(value) for key, value in self.human_stats.items()})
                row.update({"pi_lr": lr * pi_mult, "pi_mult": float(pi_mult), "nonfinite": int(self.nonfinite)})
                if self.guard_passive:
                    row.update({key: sum(int(value) for value in stats[key]) for key in SHOE_STATS})
                if c.eprobe_share > 0:
                    row["probe_fail"] = self.probe_fail
                if c.dep:
                    row["dep_frac"] = mean(stats["dep"])
                if c.lr_decay_ret > 0 and self._decay_at is None:
                    deadline = c.lr_decay_by > 0 and self.it >= c.lr_decay_by
                    if row["ep_ret_norm"] >= c.lr_decay_ret or deadline:
                        self._decay_at = self.it
                        why = (f"training return {row['ep_ret_norm']:.3f} >= {c.lr_decay_ret}" if row["ep_ret_norm"] >= c.lr_decay_ret
                               else f"deadline lr_decay_by {c.lr_decay_by}")  # fmt: skip
                        print(f"lr_decay_ret: {why} at it {self.it}: policy LR x{c.pi_lr_mult} -> x1 over {c.lr_decay_len} its", flush=True)
                if c.state_grad_clip > 0:
                    row["pi_state_clip"] = mean(agg["clip"])
                if stats["r_terms"]:
                    terms = torch.stack(stats["r_terms"]).mean(0).tolist()
                    row.update({f"rew_{n}": float(v) for n, v in zip(self.reward_names, terms, strict=True)})
                logger(row)
                clip_s = f" clip {row['pi_state_clip']:.3f}" if "pi_state_clip" in row else ""
                clip_s += f" dep {row['dep_frac']:.4f}" if "dep_frac" in row else ""
                print(f"it {self.it} | {wall_h:.3f} h | wm {row['wm_loss']:.4f} e8 {row['wm_err8']:.4f} | pi {row['pi_loss']:.3f} "
                      f"v {row['v_loss']:.4f} imag_r {row['imag_rew']:.3f} surv {row['imag_survival']:.3f}{clip_s} | sim_r {row['sim_rew']:.3f} "
                      f"ep_len {row['ep_len']:.1f} ep_ret {row['ep_ret_norm']:.3f} term {term_frac:.2f} | {ips:.2f} it/s {row['gpu_mem_gb']:.1f} GB", flush=True)  # fmt: skip
                stats = {k: [] for k in stats}
                agg = {k: [] for k in agg}
            stop = c.max_hours > 0 and time.time() - t_start >= c.max_hours * 3600
            if self.log_dir and (self.it % c.save_interval == 0 or it + 1 == start_it + num_learning_iterations or stop):
                if self.collector is not None:
                    self.collector.push_norms()  # overlap: the latest statistics into the saved networks
                self.wall_offset = time.time() - t_start
                self.save(os.path.join(self.log_dir, f"model_{self.it:06d}.pt"))
            if stop:
                print(f"max_hours: {(time.time() - t_start) / 3600:.3f} h of training reached at it {self.it} "
                      f"(budget {c.max_hours} h): stopping", flush=True)  # fmt: skip
                break

    def save(self, path: str, infos=None):
        # "pi" is the deployed policy (the EMA average with pi_ema: what ms-eval and play read), "pi_live" the live one
        ck = {"wm": self.wm.state_dict(), "pi": self.deployed.state_dict(), "pi_live": self.pi.state_dict(),
              "pi_avg": self.pi_avg.state_dict() if self.pi_avg is not None else None, "critic": self.critic.state_dict(),
              "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(), "opt_v": self.opt_v.state_dict(),
              "iteration": self.it, "wall_time": self.wall_offset, "sim_steps": self.sim_steps, "cfg": asdict(self.cfg),
              "subject_scale": self.subject_scale.to_dict() if self.subject_scale is not None else None,
              "ctrl": {"decay_at": self._decay_at, "nonfinite": int(self.nonfinite),
                       "ep_fail": self.ep_fail.cpu() if self.ep_fail is not None else None,
                       "focus_q": self.cmd.focus_q.cpu() if self.cmd.focus_q is not None else None,
                       "focus_share": self.cmd.focus_share, "probe_fail": self.probe_fail},
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if self.critic_targ is not self.critic:
            ck["critic_targ"] = self.critic_targ.state_dict()
        if self.energy_head is not None:
            ck["energy_head"] = self.energy_head.state_dict()
            ck["opt_energy"] = self.opt_energy.state_dict()
        if self.resume_provenance is not None:
            ck["resume_provenance"] = self.resume_provenance
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _recruitment_summary(self) -> dict | None:
        if self.impedance is None:
            return None
        imp = self.impedance
        return {
            "recruitment_knee_target": imp.recruitment_knee_target,
            "recruitment_bi_multiplier": imp.recruitment_bi_multiplier,
            "knee_mask_count": int(imp.knee_mask.sum().item()),
            "bi_mask_count": int(imp.bi_mask.sum().item()),
            "knee_muscles": list(imp.knee_muscle_names),
            "bi_muscles": list(imp.bi_muscle_names),
        }

    def _record_resume_provenance(
        self,
        ckpt_path: str,
        ckpt_sha256: str,
        ck: dict,
        eff_overrides: dict[str, object],
    ) -> dict:
        saved_cfg = dict(ck.get("cfg") or {})
        effective_cfg = asdict(self.cfg)
        defaults_cfg = asdict(SuperMimicRunnerCfg())
        diff = _compute_config_diff(saved_cfg, effective_cfg, defaults_cfg, self.LEGACY_NET_DEFAULTS)
        provenance = {
            "source_checkpoint": ckpt_path,
            "source_checkpoint_sha256": ckpt_sha256,
            "source_iteration": int(ck["iteration"]),
            "source_sim_steps": int(ck["sim_steps"]),
            "source_wall_time": float(ck["wall_time"]),
            "resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resume_overrides": {k: _norm_cfg_value(v) for k, v in sorted(eff_overrides.items())},
            "stage2_controls": {
                "resume_wm_warmup_iters": int(self.cfg.resume_wm_warmup_iters),
                "resume_wm_warmup_until": self._resume_wm_warmup_until,
                "resume_pi_lr_mult": None if self.cfg.resume_pi_lr_mult is None else float(self.cfg.resume_pi_lr_mult),
                "resume_reset_pi_opt": bool(self.cfg.resume_reset_pi_opt),
            },
            "config_diff": diff,
            "effective_recruitment": self._recruitment_summary(),
            "effective_lr": {
                "base_lr": float(self.lr_at(self.it)),
                "opt_wm_lr": float(self.opt_wm.param_groups[0]["lr"]),
                "opt_pi_lr": float(self.opt_pi.param_groups[0]["lr"]),
                "opt_v_lr": float(self.opt_v.param_groups[0]["lr"]),
                "pi_lr_mult": float(self._current_pi_lr_mult(self.it)),
            },
        }
        self.resume_provenance = provenance
        print(
            f"[Resume] source={ckpt_path} sha256={ckpt_sha256} "
            f"it={provenance['source_iteration']} sim_steps={provenance['source_sim_steps']}",
            flush=True,
        )
        if eff_overrides:
            print(f"[Resume] overrides={json.dumps(provenance['resume_overrides'], sort_keys=True)}", flush=True)
        diff_items = ", ".join(f"{k}: {v['saved']!r} -> {v['effective']!r}" for k, v in diff.items())
        print(f"[Resume] config_diff ({len(diff)} keys): {diff_items or 'none'}", flush=True)
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            prov_path = os.path.join(self.log_dir, "resume-provenance.json")
            with open(prov_path, "w", encoding="utf-8") as fh:
                json.dump(provenance, fh, indent=2)
                fh.write("\n")
        return provenance

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location=None,
        overrides: dict[str, object] | None = None,
    ):
        ckpt_path = os.path.abspath(str(path))
        ckpt_sha256 = sha256_file(ckpt_path)
        ck = torch.load(path, map_location=map_location or self.device, weights_only=False)
        saved = {k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items() if k in self.NET_FIELDS}
        for k, v in self.LEGACY_NET_DEFAULTS.items():
            saved.setdefault(k, v)
        actor_only = load_cfg is not None and set(load_cfg) <= {"actor"}
        if actor_only:  # ms-eval, play: the deployed policy only
            if any(saved[k] != getattr(self.cfg, k) for k in saved):
                for k, v in saved.items():
                    setattr(self.cfg, k, v)
                self._build_networks()
            self.deployed.load_state_dict(ck["pi"], strict=strict)
            if self.energy_head is not None:
                self.energy_head.load_state_dict(ck["energy_head"])
            if overrides:
                k_ov = overrides.get("recruitment_knee_target")
                b_ov = overrides.get("recruitment_bi_multiplier")
                if k_ov is not None or b_ov is not None:
                    self.apply_recruitment_overrides(knee_target=k_ov, bi_multiplier=b_ov)
            return ck

        if any(bool(ck["cfg"].get(key)) != getattr(self.cfg, key) for key in ("wm_shoe_contact", "wm_shoe_impulse", "wm_contact_head")):
            raise ValueError("Resuming training requires matching the checkpoint's shoe contact mode")

        cfg_names = {f.name for f in fields(SuperMimicRunnerCfg)}
        raw_overrides = {**dict(self.cfg.resume_overrides or {}), **dict(overrides or {})}
        eff_overrides: dict[str, object] = {}
        for k, v in raw_overrides.items():
            if k not in cfg_names:
                raise ValueError(f"Unknown resume override field: {k!r}")
            eff_overrides[k] = tuple(v) if isinstance(v, list) else v

        target_net = dict(saved)
        for k, v in eff_overrides.items():
            if k in self.ARCH_NET_FIELDS and _norm_cfg_value(v) != _norm_cfg_value(saved[k]):
                raise ValueError(
                    f"Cannot override architectural checkpoint field {k!r} on resume: saved={saved[k]!r}, override={v!r}"
                )
            if k == "impedance_tau_act" and saved["critic_shoe_info"] and (float(v) > 0.0) != (float(saved["impedance_tau_act"]) > 0.0):
                raise ValueError(
                    f"Cannot toggle impedance_tau_act across 0 with critic_shoe_info=True: saved={saved[k]!r}, override={v!r}"
                )
            if k in self.IMPEDANCE_NET_FIELDS and not saved["impedance_action"]:
                raise ValueError(f"Resume override {k!r} requires an impedance-action checkpoint")
            if k in target_net:
                target_net[k] = v

        diff_net = [k for k in target_net if target_net[k] != getattr(self.cfg, k)]
        rec_keys = {"recruitment_knee_target", "recruitment_bi_multiplier"}
        if diff_net and set(diff_net) <= rec_keys and self.impedance is not None:
            self.impedance.set_recruitment_preferences(
                knee_target=float(target_net["recruitment_knee_target"]),
                bi_multiplier=float(target_net["recruitment_bi_multiplier"]),
            )
            self.cfg.recruitment_knee_target = self.impedance.recruitment_knee_target
            self.cfg.recruitment_bi_multiplier = self.impedance.recruitment_bi_multiplier
        elif diff_net:
            for k, v in target_net.items():
                setattr(self.cfg, k, v)
            self._build_networks()
        elif self.impedance is not None and (
            self.impedance.recruitment_knee_target != float(target_net["recruitment_knee_target"])
            or self.impedance.recruitment_bi_multiplier != float(target_net["recruitment_bi_multiplier"])
        ):
            self.impedance.set_recruitment_preferences(
                knee_target=float(target_net["recruitment_knee_target"]),
                bi_multiplier=float(target_net["recruitment_bi_multiplier"]),
            )

        for k, v in eff_overrides.items():
            if k not in self.NET_FIELDS:
                setattr(self.cfg, k, v)
        self.cfg.resume_overrides = dict(eff_overrides)
        self._sync_noise_schedule()

        if self.energy_head is not None:
            self.energy_head.load_state_dict(ck["energy_head"])
            lr_t = [g["lr"] for g in self.opt_energy.param_groups]
            self.opt_energy.load_state_dict(ck["opt_energy"])
            for g, lr0 in zip(self.opt_energy.param_groups, lr_t):
                if torch.is_tensor(lr0) and g["lr"] is not lr0:
                    lr0.fill_(float(g["lr"]))
                    g["lr"] = lr0
        self.pi.load_state_dict(ck.get("pi_live", ck["pi"]), strict=strict)
        if self.pi_avg is not None:
            if ck.get("pi_avg") is not None:
                self.pi_avg.load_state_dict(ck["pi_avg"])
            else:  # a checkpoint without an average: continue the EMA from its deployed policy
                self.pi_avg.module.load_state_dict(ck["pi"], strict=strict)
                self.pi_avg.n_averaged.fill_(1)
            self._ema_n = int(self.pi_avg.n_averaged)
        wm_sd = ck["wm"]
        if "inc_norm.mean" not in wm_sd:  # a checkpoint of the code before inc_norm: its out_norm is the increments' normalizer
            wm_sd = {**wm_sd, **{f"inc_norm.{k}": wm_sd[f"out_norm.{k}"] for k in ("mean", "var", "count")}}
        self.wm.load_state_dict(wm_sd, strict=strict)
        self._wm_sync = None
        self.sync_wm_imag()
        self.critic.load_state_dict(ck["critic"], strict=strict)
        if self.critic_targ is not self.critic:
            self.critic_targ.load_state_dict(ck.get("critic_targ", ck["critic"]), strict=strict)
        self.graphs = None  # cuda_graph: the optimizer states below are new tensors, so a captured update would be stale
        self.collector = None
        opt_keys = ("opt_wm", "opt_v") if self.cfg.resume_reset_pi_opt else ("opt_wm", "opt_pi", "opt_v")
        for k in opt_keys:
            o = getattr(self, k)
            lr_t = [g["lr"] for g in o.param_groups]
            o.load_state_dict(ck[k])
            for g, lr0 in zip(o.param_groups, lr_t):  # cuda_graph: keep the device learning-rate tensors (filled)
                if torch.is_tensor(lr0) and g["lr"] is not lr0:
                    lr0.fill_(float(g["lr"]))
                    g["lr"] = lr0
        if self.cfg.resume_reset_pi_opt:
            self.opt_pi = self._build_pi_optimizer()

        self.it, self.wall_offset, self.sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
        ctrl = ck.get("ctrl") or {}
        self._decay_at = ctrl.get("decay_at")
        self.nonfinite.fill_(int(ctrl.get("nonfinite", 0)))
        if self.ep_fail is not None and ctrl.get("ep_fail") is not None:
            self.ep_fail.copy_(ctrl["ep_fail"].to(self.device))
        if ctrl.get("focus_q") is not None:
            self.cmd.set_focus(ctrl["focus_q"].to(self.device), ctrl["focus_share"])
        self.probe_fail = ctrl.get("probe_fail", float("nan"))

        # Optional Stage-2 resume controls (all default off -> exact v43 continuation behavior).
        self._resume_start_it = int(self.it)
        warmup_iters = int(self.cfg.resume_wm_warmup_iters)
        if warmup_iters < 0:
            raise ValueError(f"resume_wm_warmup_iters must be >= 0, got {warmup_iters}")
        self._resume_wm_warmup_until = (self._resume_start_it + warmup_iters) if warmup_iters > 0 else None
        if self.cfg.resume_pi_lr_mult is not None:
            pi_mult_ov = float(self.cfg.resume_pi_lr_mult)
            if not (math.isfinite(pi_mult_ov) and pi_mult_ov > 0.0):
                raise ValueError(f"resume_pi_lr_mult must be finite and > 0, got {self.cfg.resume_pi_lr_mult}")
            self.cfg.pi_lr_mult = pi_mult_ov
            self.cfg.lr_decay_ret = 0.0
            self._decay_at = None
            set_lr(self.opt_pi, self.lr_at(self.it) * self._current_pi_lr_mult(self.it))
        elif self.cfg.resume_reset_pi_opt:
            set_lr(self.opt_pi, self.lr_at(self.it) * self._current_pi_lr_mult(self.it))

        self._setup_compiled()
        self._record_resume_provenance(ckpt_path, ckpt_sha256, ck, eff_overrides)
        return ck

    def apply_recruitment_overrides(
        self,
        knee_target: float | None = None,
        bi_multiplier: float | None = None,
    ) -> dict:
        """Apply explicit recruitment preferences after ``load()`` and before graph capture or rollout."""
        if self.impedance is None:
            raise ValueError("Recruitment overrides require an impedance-action checkpoint")
        k = self.impedance.recruitment_knee_target if knee_target is None else float(knee_target)
        b = self.impedance.recruitment_bi_multiplier if bi_multiplier is None else float(bi_multiplier)
        self.impedance.set_recruitment_preferences(knee_target=k, bi_multiplier=b)
        self.cfg.recruitment_knee_target = self.impedance.recruitment_knee_target
        self.cfg.recruitment_bi_multiplier = self.impedance.recruitment_bi_multiplier
        self.graphs = None
        self.collector = None
        if self._compiled:
            self._setup_compiled(True)
        return self._recruitment_summary()

    def get_inference_policy(self, device=None):
        pi = self.deployed
        pi.eval()
        if device is not None:
            pi.to(device)

        imp_state = torch.zeros(self.uenv.num_envs, self.imp_state_dim, device=self.device) if (self.imp_state_dim and pi.raw_output) else None

        @torch.no_grad()
        def policy(obs) -> torch.Tensor:
            nonlocal imp_state
            S = self.cmd.read_state() if pi.raw_output else None
            if imp_state is not None:
                fresh = (self.uenv.episode_length_buf == 0).unsqueeze(-1)
                imp_state = torch.where(fresh, 0.0, imp_state)
                u, imp_state = self.map_action(
                    pi, obs["policy"], obs["goal"], S, self.cmd.f, imp_state=imp_state, return_imp_state=True
                )
                return u
            return self.map_action(pi, obs["policy"], obs["goal"], S, self.cmd.f)

        return policy

    def add_git_repo_to_log(self, repo_file_path: str):
        pass

    def _make_logger(self):
        if not self.log_dir:
            return lambda row: None
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, "train_log.csv")
        new = not os.path.exists(path)
        fh = open(path, "a", newline="")
        writer, tb, wb = None, None, None
        if self.cfg.logger == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb = SummaryWriter(self.log_dir)
            except ImportError:
                print("[WARN] tensorboard is not installed; logging to train_log.csv only")
        elif self.cfg.logger == "wandb":
            import wandb

            wb = wandb.init(project=self.cfg.wandb_project, name=self.cfg.run_name or os.path.basename(self.log_dir),
                            dir=self.log_dir, config=asdict(self.cfg))  # fmt: skip

        tb_groups = {
            "ep_ret_norm": "core",
            "ep_len": "core",
            "wm_loss": "core",
            "wm_I_vs_R": "core",
            "it_per_s": "core",
            "nonfinite": "core",
            "I_delta_pct": "metabolics",
            "C_I_delta_pct": "metabolics",
            "C_R_delta_pct": "metabolics",
            "C_R_Dev3": "metabolics",
            "C_R_FR3": "metabolics",
            "z_0": "latent",
            "z_1": "latent",
            "z_2": "latent",
            "z_3": "latent",
        }

        def log(row: dict):
            nonlocal writer, new
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
            fh.flush()
            if tb is not None:
                for k, v in row.items():
                    group = tb_groups.get(k)
                    if group is not None:
                        tb.add_scalar(f"{group}/{k}", v, row["iteration"])
            if wb is not None:
                wb.log({f"train/{k}": v for k, v in row.items()}, step=row["iteration"])

        return log


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return lowercase SHA256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_cfg_value(v):
    if isinstance(v, tuple):
        return [_norm_cfg_value(x) for x in v]
    if isinstance(v, list):
        return [_norm_cfg_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm_cfg_value(val) for k, val in sorted(v.items())}
    return v


def _compute_config_diff(
    saved_cfg: dict,
    effective_cfg: dict,
    defaults_cfg: dict,
    legacy_net_defaults: dict,
) -> dict[str, dict[str, object]]:
    """Compute exact saved-vs-effective config diff, ignoring new default-off fields absent from legacy checkpoints."""
    saved = dict(saved_cfg)
    for k, v in legacy_net_defaults.items():
        saved.setdefault(k, v)
    diff: dict[str, dict[str, object]] = {}
    for k in sorted(set(saved) | set(effective_cfg)):
        in_saved = k in saved
        s_val = _norm_cfg_value(saved.get(k))
        e_val = _norm_cfg_value(effective_cfg.get(k))
        if not in_saved and e_val == _norm_cfg_value(defaults_cfg.get(k)):
            continue
        if s_val == e_val:
            continue
        diff[k] = {"saved": s_val, "effective": e_val}
    return diff


def _nanmean(x: list[float]) -> float:
    x = [v for v in x if v == v]
    return float(sum(x) / max(len(x), 1))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)

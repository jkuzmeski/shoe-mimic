"""Generative impedance runner subclassing SuperMimicRunner with Hogan unanchoring and WM warm-start."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
from typing import Literal

import torch

from muscle_supermimic.rl.supermimic import networks
from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
from muscle_supermimic.rl.supermimic.networks import Policy
from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner

from .impedance import GenerativeImpedanceMapper
from .mdp import ensure_hmp


@dataclass
class GenerativeImpedanceRunnerCfg(SuperMimicRunnerCfg):
    class_name: str = "GenerativeImpedanceRunner"
    impedance_action: bool = True
    impedance_tau_act: float = 0.05
    impedance_zeta: float = 0.9
    impedance_tau_cap_frac: float = 0.12
    impedance_act_aware: bool = True

    # Hogan equilibrium-angle unanchoring curriculum
    impedance_unanchor_warmup_iters: int = 1000
    """Hold ``unanchor_alpha`` at ``impedance_unanchor_init`` for this many iterations before unanchoring."""
    impedance_unanchor_iters: int = 3000
    """Linearly ramp ``unanchor_alpha`` from ``impedance_unanchor_init`` to ``impedance_unanchor_final`` (0: off)."""
    impedance_unanchor_init: float = 0.0
    """Initial unanchoring fraction (0: reference-anchored, 1: unanchored equilibrium angle)."""
    impedance_unanchor_final: float = 1.0
    """Final unanchoring fraction reached after warmup + ramp."""
    impedance_unanchor_target: Literal["neutral", "hmp"] = "neutral"
    """Unanchored equilibrium baseline: ``neutral`` (joint mid-range, pure Hogan) or ``hmp`` (Nigg's phase-averaged HMP)."""
    impedance_virtual_vel: bool = True
    """Use Hogan virtual trajectory velocity ``qd_eq = (q_eq - prev_q_eq) / dt`` in the damping term when unanchoring."""

    # Frame-locked kinematic scaffold fade
    mimic_fade_warmup_iters: int = 1000
    """Hold frame-locked ``mimic_*`` kinematic reward weights at 1.0 for this many iterations before fading."""
    mimic_fade_iters: int = 3000
    """Linearly fade frame-locked ``mimic_*`` kinematic rewards to ``mimic_fade_final_scale`` (0: off)."""
    mimic_fade_final_scale: float = 0.0
    """Final multiplier for frame-locked ``mimic_*`` kinematic rewards after fading."""

    # World-model warm-start from a trained multi-shoe tracking checkpoint
    wm_init_checkpoint: str = ""
    """Optional checkpoint path to warm-start only the world model (weights + normalizers) for a new policy."""


class GenerativeImpedanceRunner(SuperMimicRunner):
    """SuperMimicRunner extended with Hogan equilibrium-angle unanchoring, Nigg HMP, and WM warm-start."""

    NET_FIELDS = SuperMimicRunner.NET_FIELDS + ("impedance_unanchor_target", "impedance_virtual_vel")

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs):
        gen_names = {f.name for f in fields(GenerativeImpedanceRunnerCfg)}
        self._gen_cfg = GenerativeImpedanceRunnerCfg(**{k: v for k, v in train_cfg.items() if k in gen_names})
        super().__init__(env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        self.cfg = self._gen_cfg
        self._mimic_fade_mask = torch.tensor(
            [
                n.startswith("mimic_") and not n.startswith("mimic_grf") and n != "mimic_forward_speed"
                for n in self.reward_names
            ],
            dtype=torch.bool,
            device=device,
        )
        ensure_hmp(self.heads)
        self.heads.unanchor_alpha.fill_(float(self.cfg.impedance_unanchor_init))
        if self.cfg.wm_init_checkpoint and not self.cfg.resume:
            self.load_world_model(self.cfg.wm_init_checkpoint)

    def _build_networks(self):
        self.cfg = self._gen_cfg
        ensure_hmp(self.heads)
        super()._build_networks()
        c = self.cfg
        if c.impedance_action:
            self.impedance = GenerativeImpedanceMapper(
                self.cmd.info.m,
                self.cmd.kin,
                self.cmd.geo,
                self.motion.q,
                self.uenv.step_dt,
                self.device,
                ref_qd=self.motion.qd,
                muscle=self.muscle if c.impedance_act_aware else None,
                tau_act=c.impedance_tau_act,
                zeta=c.impedance_zeta,
                tau_cap_frac=c.impedance_tau_cap_frac,
                passive_joints=self.cmd.passive_joints,
                hmp=self.heads.hmp,
                unanchor_alpha=c.impedance_unanchor_init,
                unanchor_target=c.impedance_unanchor_target,
                virtual_vel=c.impedance_virtual_vel,
            )
            self.imp_state_dim = self.impedance.state_dim
        else:
            self.imp_state_dim = 0
        self.heads.unanchor_alpha.fill_(float(c.impedance_unanchor_init))

    def update_reward_curriculum(self, it: int) -> None:
        """Update GRF annealing, frame-locked mimic fade, and Hogan equilibrium-angle unanchoring."""
        c = self.cfg
        w = self.reward_w0.clone()
        changed = False
        if c.grf_curriculum_iters > 0 and bool(self._grf_mask.any()):
            progress = min(1.0, max(0.0, (it - c.grf_warmup_iters) / c.grf_curriculum_iters))
            scale = c.grf_init_scale + (1.0 - c.grf_init_scale) * progress
            w = torch.where(self._grf_mask, w * scale, w)
            changed = True
        if c.mimic_fade_iters > 0 and bool(self._mimic_fade_mask.any()):
            progress = min(1.0, max(0.0, (it - c.mimic_fade_warmup_iters) / c.mimic_fade_iters))
            scale = 1.0 + (c.mimic_fade_final_scale - 1.0) * progress
            w = torch.where(self._mimic_fade_mask, w * scale, w)
            changed = True
        if changed:
            self.reward_w.copy_(w)
            if self.collector is None:
                for i, rc in enumerate(self.uenv.reward_manager._term_cfgs):
                    if self._grf_mask[i] or self._mimic_fade_mask[i]:
                        rc.weight = float(self.reward_w[i].item() / self.reward_scale)
        if self.impedance is not None and c.impedance_unanchor_iters > 0:
            progress = min(1.0, max(0.0, (it - c.impedance_unanchor_warmup_iters) / c.impedance_unanchor_iters))
            alpha = c.impedance_unanchor_init + (c.impedance_unanchor_final - c.impedance_unanchor_init) * progress
            self.impedance.set_unanchor_alpha(alpha)
            self.heads.unanchor_alpha.fill_(float(alpha))

    def map_action(
        self,
        pi_mod: Policy,
        obs: torch.Tensor,
        goal: torch.Tensor,
        S,
        f: torch.Tensor,
        *,
        noise: float = 0.0,
        imp_state: torch.Tensor | None = None,
        return_imp_state: bool = False,
    ):
        """Evaluate ``pi_mod`` and map impedance parameters via ``GenerativeImpedanceMapper``."""
        raw = pi_mod(obs, goal)
        if not pi_mod.raw_output:
            u = networks.explore(raw, noise, self.cfg.action_noise_dist).to(raw.dtype) if noise > 0 else raw
            return (u, None) if return_imp_state else u
        assert self.impedance is not None
        if noise > 0:
            raw = raw + noise * torch.randn_like(raw)
        m = self.motion
        f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])
        imp = self._imp_call if (self._imp_call is not None and torch.is_grad_enabled()) else self.impedance
        u, next_imp = imp(S, f1, raw, imp_state=imp_state, return_state=True)
        u = u.to(raw.dtype)
        return (u, next_imp) if return_imp_state else u

    def load_world_model(self, path: str, strict: bool = True, map_location=None):
        """Warm-start only the world model (weights + normalizers) from a compatible tracking checkpoint."""
        ck = torch.load(path, map_location=map_location or self.device, weights_only=False)
        ck_cfg = ck.get("cfg", {})
        for key in ("wm_shoe_contact", "wm_shoe_impulse", "wm_contact_head", "wm_shoe_prior", "wm_shoe_material"):
            if key in ck_cfg and bool(ck_cfg[key]) != bool(getattr(self.cfg, key)):
                raise ValueError(
                    f"World-model warm-start mismatch on {key}: checkpoint={ck_cfg[key]}, cfg={getattr(self.cfg, key)}"
                )
        wm_sd = ck["wm"]
        if "inc_norm.mean" not in wm_sd:
            wm_sd = {**wm_sd, **{f"inc_norm.{k}": wm_sd[f"out_norm.{k}"] for k in ("mean", "var", "count")}}
        self.wm.load_state_dict(wm_sd, strict=strict)
        if self.wm_imag is not self.wm:
            self.wm_imag.load_state_dict(wm_sd, strict=strict)
        return ck

    def save(self, path: str, infos=None):
        super().save(path, infos=infos)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ck.setdefault("ctrl", {})["unanchor_alpha"] = float(self.heads.unanchor_alpha.item())
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location=None):
        ck = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        ctrl = ck.get("ctrl") or {}
        if "unanchor_alpha" in ctrl:
            alpha = float(ctrl["unanchor_alpha"])
            self.heads.unanchor_alpha.fill_(alpha)
            if self.impedance is not None:
                self.impedance.set_unanchor_alpha(alpha)
        return ck

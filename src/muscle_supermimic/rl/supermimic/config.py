"""SuperMimic runner configuration for the active v45-2b stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class SuperMimicRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "SuperMimicRunner"
    obs_groups: dict[str, tuple[str, ...]] = field(default_factory=lambda: {"policy": ("policy",), "goal": ("goal",)})
    command_name: str = "motion"

    # paired human metabolic supervision (Option 2b)
    human_mode: Literal["off", "control", "head", "joint"] = "off"
    human_target: tuple[float, float, float] | None = None
    human_audit: bool = False
    human_alpha: float = 0.01
    human_wm_weight: float = 0.1
    human_raw_weight: float = 0.25
    human_phase_bins: int = 8

    # schedule & logging
    max_iterations: int = 320_000
    save_interval: int = 2000
    log_interval: int = 50
    logger: Literal["wandb", "tensorboard"] = "tensorboard"
    max_hours: float = 0.0

    # data collection
    buffer_steps: int = 1000
    utd: float = 0.4
    action_noise: float = 0.1
    action_noise_tau: float = 0.0
    action_noise_min_frac: float = 1.0
    warmup_steps: int = 64

    # world model & contact head (Hyperfoam shoe prior + residual)
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_only_iters: int = 500
    touch_loss_weight: float = 1.0
    wm_contact_head: bool = False
    contact_head_hidden: tuple[int, ...] = (256, 256)
    contact_loss_weight: float = 1.0
    wm_shoe_prior: bool = True
    wm_shoe_material: bool = False
    wm_contact_residual: bool = True
    wm_structured: bool = False
    wm_mirror: float = 0.0

    # policy, impedance mapper & critic
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    latent_dim: int = 32
    critic_hidden: tuple[int, ...] = (256, 128)
    init_excitation: float = 0.1
    impedance_action: bool = False
    impedance_tau_act: float = 0.05
    impedance_zeta: float = 0.9
    impedance_omega_n: float = 15.0
    impedance_tau_cap_frac: float = 0.12
    impedance_act_aware: bool = True
    impedance_metabolic_reg: bool = False
    impedance_metabolic_reg_clip: tuple[float, float] = (0.2, 6.0)
    impedance_pgd_iters: int = 8
    impedance_reg: float = 1e-2
    impedance_cocontract_scale: float = 0.0
    recruitment_knee_target: float = 0.0
    recruitment_bi_multiplier: float = 1.0
    grf_warmup_iters: int = 0
    grf_curriculum_iters: int = 0
    grf_init_scale: float = 0.25
    horizon: int = 32
    pi_batch: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    use_critic: bool = True
    critic_shoe_info: bool = False
    remat_imagination: bool = True
    critic_target_alpha: float = 0.0
    value_clip: bool = False
    state_grad_clip: float = 100.0

    # optimization & execution
    lr: float = 2e-4
    lr_decay_iters: int = 250_000
    grad_clip: float = 1.0
    policy_grad_clip_value: float = 0.1
    amp: Literal["none", "bf16"] = "bf16"
    compile: bool = True
    pi_ema: float = 0.0
    pi_opt: Literal["adam", "muon"] = "adam"
    wm_opt: Literal["adam", "muon"] = "adam"
    muon_momentum: float = 0.95
    pi_beta1: float = 0.9
    fused_adam: bool = False
    no_sync: bool = False
    pi_lr_mult: float = 1.0
    lr_decay_ret: float = 0.0
    lr_decay_len: int = 300
    lr_decay_by: int = 0
    empty_cache: bool = True
    cuda_graph: bool = False
    collect_graph: bool = False
    overlap_collect: bool = False
    overlap_wm: bool = False

    # Stage-2 resume controls
    resume_overrides: dict[str, object] = field(default_factory=dict)
    resume_wm_warmup_iters: int = 0
    resume_pi_lr_mult: float | None = None
    resume_reset_pi_opt: bool = False

"""SuperMimic runner configuration (paper Table A.5 / supermimic_vibed defaults)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class SuperMimicRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "SuperMimicRunner"
    obs_groups: dict[str, tuple[str, ...]] = field(default_factory=lambda: {"policy": ("policy",), "goal": ("goal",)})
    """Observation groups: ``policy`` is the decoder's proprioception history, ``goal`` the encoder's input."""
    command_name: str = "motion"
    human_mode: Literal["off", "control", "head", "joint"] = "off"
    human_target: tuple[float, float, float] | None = None
    human_audit: bool = False
    human_alpha: float = 0.01
    human_wm_weight: float = 0.1
    human_raw_weight: float = 0.25
    human_phase_bins: int = 8
    max_iterations: int = 320_000
    save_interval: int = 2000
    log_interval: int = 50
    logger: Literal["wandb", "tensorboard"] = "tensorboard"

    # data collection
    buffer_steps: int = 1000
    """Replay buffer length per env (the buffer holds buffer_steps x num_envs transitions)."""
    utd: float = 0.4
    """Updates per vectorized simulator step (2.5 sim steps per iteration)."""
    action_noise: float = 0.1
    """Exploration noise N(0, sigma^2) added to the action, i.e. the excitations, during collection, then clipped to
    [0, 1]. Noise on the logits would shrink to sigma * e(1 - e) at low excitations."""
    action_noise_tau: float = 0.0
    """Temporal correlation time constant [s] for Ornstein-Uhlenbeck (AR(1)) exploration noise on impedance actions
    (0: i.i.d. per step; e.g. 0.15 s ~ one stance phase)."""
    action_noise_min_frac: float = 1.0
    """Minimum per-env noise multiplier for shoe-balanced stratified exploration across vectorized envs (1.0: uniform)."""
    action_noise_dist: Literal["gaussian", "beta", "reflect"] = "gaussian"
    """Distribution of the exploration noise (networks.explore): "gaussian" adds N(0, action_noise^2) and clips to [0, 1],
    which biases near-silent muscles upwards; "beta" draws from a Beta distribution with mean the policy's excitation and
    standard deviation action_noise at 0.5, shrinking towards 0 and 1, so it stays in the box with no bias (Trial 10:
    the policy stalls, near-silent muscles are never driven up); "reflect" adds N(0, action_noise^2) and folds the draws
    back into [0, 1] at the bounds: the Gaussian's step sizes, nothing piled on 0 or 1, biased upwards near 0."""
    warmup_steps: int = 64
    """Simulator steps before any update."""

    # world model
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_only_iters: int = 500
    """World-model-only iterations at the start."""
    touch_loss_weight: float = 1.0
    """Weight of the world model's foot-touch loss."""
    wm_shoe_contact: bool = False
    """Condition the world model on differentiable Digital Shoe wrenches, using one contact update per control step."""
    wm_shoe_impulse: bool = False
    """Apply differentiable Digital Shoe impulses to the articulated body and learn the remaining transition."""
    wm_shoe_cpu: bool = False
    """Store replay buffer ``shoe_state`` snapshots in pinned host RAM (requires ``collect_graph=False``)."""
    wm_shoe_substeps: int = 0
    """Substeps per control step inside ``wm_shoe_impulse`` (0: env decimation; smaller values save Warp tape VRAM)."""
    wm_shoe_ckpt_chunk: int = 0
    """If > 0, checkpoint every this many substeps inside ``advance_impulse`` to bound peak Warp tape memory."""
    wm_shoe_diff_sweeps: int = 0
    """If > 0, warm-start differentiable contact column ends with the tiled solver before running this many diff sweeps (0: all)."""
    wm_contact_head: bool = False
    """Predict per-foot step impulse and final heel/forefoot loads with a small contact head and condition the world
    model transition on them."""
    contact_head_hidden: tuple[int, ...] = (256, 256)
    contact_loss_weight: float = 1.0
    wm_shoe_prior: bool = True
    """Condition the learned contact head on analytical Digital Shoe footprint mechanics and supervise 6D (force + torque) foot impulses."""
    wm_shoe_material: bool = False
    """Condition the contact head on normalized per-shoe constitutive and contact properties (auto-enabled for multi-shoe runs)."""
    wm_contact_residual: bool = True
    """Predict residual contact impulses on top of the analytical Digital Shoe force/moment prior."""
    wm_contact_drift: bool = True
    """Apply exact articulated-body contact impulse drift M(q)^-1 J(q)^T J_imp inside the world model."""

    # policy and critic
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    latent_dim: int = 32
    critic_hidden: tuple[int, ...] = (256, 128)
    init_excitation: float = 0.1
    """Initial policy output: every muscle at this excitation (sigmoid of the decoder's output bias)."""
    impedance_action: bool = False
    """Layer a differentiable per-joint impedance controller (delta_q, kp, kd) onto the Hill muscle solver."""
    impedance_tau_act: float = 0.05
    """First-order lag time constant [s] smoothing impedance parameters across steps (ImpedanceMimic: 50 ms; 0: off)."""
    impedance_zeta: float = 0.9
    """Nominal damping ratio prior in ``ImpedanceMuscleMapper``."""
    impedance_omega_n: float = 15.0
    """Nominal natural frequency prior [rad/s] for the inertial stiffness term ``omega_n^2 * I_diag``."""
    impedance_tau_cap_frac: float = 0.12
    """Minimum stiffness prior as a fraction of joint isometric torque capacity."""
    impedance_act_aware: bool = True
    """Solve impedance muscle allocation in step-mean activation bounds ``[a_min, a_max]`` instead of raw excitations."""
    impedance_metabolic_reg: bool = False
    """Weight the impedance QP diagonal regularizer by normalized Umberger activation/maintenance heat cost."""
    impedance_metabolic_reg_clip: tuple[float, float] = (0.2, 6.0)
    """Min/max clip bounds on normalized Umberger muscle regularizer weights before mean-1 renormalization."""
    impedance_pgd_iters: int = 8
    """Number of FISTA iterations inside ``ImpedanceMuscleMapper`` (12-16 recommended with metabolic_reg / cocontract)."""
    impedance_reg: float = 1e-2
    """Base diagonal QP regularization weight in ``ImpedanceMuscleMapper``."""
    impedance_cocontract_scale: float = 0.0
    """Map excess positive joint stiffness (``raw_kp > 0``) into torque-nullspace agonist+antagonist co-contraction (0: off)."""
    recruitment_knee_target: float = 0.0
    """Soft preferred activation target ``k`` in ``[0, 1]`` for bilateral knee muscles in ``ImpedanceMuscleMapper`` (0: off)."""
    recruitment_bi_multiplier: float = 1.0
    """Regularization weight multiplier ``b > 0`` for bilateral two-joint muscles in ``ImpedanceMuscleMapper`` (1: off)."""
    grf_warmup_iters: int = 0
    """Hold ``mimic_grf*`` weights at ``grf_init_scale`` for this many iterations before annealing up."""
    grf_curriculum_iters: int = 0
    """Linearly ramp ``mimic_grf*`` reward weights from ``grf_init_scale`` to ``1.0`` over this many iterations (0: off)."""
    grf_init_scale: float = 0.25
    """Initial GRF reward multiplier during ``grf_curriculum_iters`` (ImpedanceMimic staged annealing)."""
    horizon: int = 32
    pi_batch: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    critic_epochs: int = 5
    critic_minibatches: int = 4
    use_critic: bool = True
    critic_shoe_info: bool = False
    """Condition the critic on per-shoe physical descriptors (material, canonical sole probes, mass, toe rest)
    and the filtered impedance command state (when impedance_tau_act > 0)."""
    remat_imagination: bool = True
    """Recompute each imagined step in the backward pass: the muscle geometry of every step would otherwise stay in
    memory."""
    critic_target_alpha: float = 0.0
    """Target critic for the policy's bootstrap and the lambda-return targets, V' <- alpha V' + (1 - alpha) V
    after each critic update (as in SHAC). 0 uses the online critic, as SuperMimic does."""
    value_clip: bool = False
    """Clamp bootstrapped values to the largest attainable return, max step reward / (1 - gamma), so the policy
    cannot exploit critic overestimation beyond it. Off in SuperMimic."""
    state_grad_clip: float = 100.0
    """Not in SuperMimic (where it is 0, off): at every imagined step, clip each trajectory's gradient with respect
    to what is carried to the next step (body state, activation, touch, last action) to this norm, measured on that
    trajectory's own objective (the loss averages pi_batch of them). It bounds the closed-loop growth of the BPTT
    gradient (observation -> policy -> activation -> world model -> observation) that lets a few imagined
    trajectories dominate an update (MS-Human-700: pre-clip policy gradient norms of 1e2-1e5, ~100 % from 1 % of the
    trajectories). 0: off."""

    # optimization
    lr: float = 2e-4
    lr_decay_iters: int = 250_000
    """Cosine decay to 0.03 x lr over this many iterations."""
    grad_clip: float = 1.0
    policy_grad_clip_value: float = 0.1
    amp: Literal["none", "bf16"] = "bf16"
    """Autocast dtype for MLP matmuls (state integration, FK and rewards stay fp32)."""
    compile: bool = True
    """torch.compile the world-model rollout, imagination step and heads (CUDA only)."""

    # ---- BlinkMimic / InstantTrack options (github.com/fuyichen0725/blinkmimic). The defaults reproduce the runner
    # above; scripts/train_blink.sh sets the drop-in recipe (docs/training.md) ----
    pi_ema: float = 0.0
    """Polyak average of the policy weights and normalizers (decay per policy update; InstantTrack: 0.995). The
    average is the deployed policy: checkpoints store it as "pi" (what ms-eval and play read) and the live policy as
    "pi_live"; collection keeps using the live policy. 0: off."""
    pi_opt: Literal["adam", "muon"] = "adam"
    """Policy optimizer: Adam, or Muon (Jordan et al. 2024) on the hidden weight matrices of the encoder and decoder at
    Adam's update RMS (same lr; Liu et al. 2025) with Adam on the first / last layers and vectors (optim.py)."""
    wm_opt: Literal["adam", "muon"] = "adam"
    """World-model optimizer: Adam, or the same Muon / Adam split on the world-model MLP."""
    muon_momentum: float = 0.95
    """Momentum of Muon's (Nesterov) update on the hidden matrices, policy and world model (torch.optim.Muon's default)."""
    pi_beta1: float = 0.9
    """Adam beta1 of the policy (SHAC uses 0.7)."""
    fused_adam: bool = False
    """Fused Adam kernels (with no_sync also the device-side skip of a non-finite policy update)."""
    no_sync: bool = False
    """Remove the host-device synchronizations of the update loop: the normalizers' freeze test, the sampling of
    imagination starts (a stable sort instead of nonzero) and the finite-gradient test before the policy step (the
    gradient is zeroed and the step gated on the device: needs fused_adam). Same updates up to floating-point rounding."""
    pi_lr_mult: float = 1.0
    """Policy learning rate = lr x this (world model and critic keep lr)."""
    lr_decay_ret: float = 0.0
    """Progress-triggered decay of pi_lr_mult (0: off): once the logged training return (ep_ret_norm, every
    log_interval iterations) reaches this, the multiplier ramps linearly to 1 over lr_decay_len iterations."""
    lr_decay_len: int = 300
    lr_decay_by: int = 0
    """With lr_decay_ret: start the decay at this iteration at the latest, also if the training return has not reached
    lr_decay_ret (0: no deadline)."""
    empty_cache: bool = True
    """torch.cuda.empty_cache() after every policy update: hands the update's cached blocks to MuJoCo-Warp, which
    allocates outside torch's pool, at the price of a device synchronization and the allocator refilling its cache."""
    wm_structured: bool = False
    """Semi-implicit world model (BlinkMimic): the network predicts the velocity increments and position corrections
    on top of the drift the old and new velocities imply over the step's Euler substeps, instead of the position
    increments themselves (networks.WorldModel)."""
    wm_mirror: float = 0.0
    """Share of each world-model batch replaced by its left-right mirror image (BlinkMimic: 0.5), the physical symmetry
    of the body as data augmentation: states, activations, excitations and foot touch are mirrored with the maps of
    tasks/tracking/mdp/mirror.py, validated on the model at start-up. 0: off."""
    eprobe_share: float = 0.0
    """Evaluation-guided resets (BlinkMimic: 0.15): this share of the training resets goes to the eprobe_win_s before
    the places where the deployed policy fails. Every eprobe_every iterations from eprobe_start, a sweep runs it,
    deterministic and without resets, in a second evaluation-only env: one probe world per eprobe_tile_s of every
    clip, started a random lead in eprobe_lead_s earlier on the reference and run to its tile's end; the per-bin
    counts of first failures decay by eprobe_decay per sweep. 0: off. The sweep runs eagerly and costs about as much
    as that many simulator steps of that many worlds (printed per sweep)."""
    eprobe_tile_s: float = 6.0
    eprobe_lead_s: tuple[float, float] = (4.0, 9.0)
    eprobe_every: int = 125
    eprobe_start: int = 1000
    """First sweep: before it nearly every probe fails and the focus would be about uniform."""
    eprobe_win_s: float = 10.0
    eprobe_decay: float = 0.7
    cuda_graph: bool = False
    """Systems (BlinkMimic): capture one world-model update and one policy + critic update (sampling, forward,
    backward, optimizer, EMA) as CUDA graphs after three warm-up calls and replay them from then on. The same updates
    up to floating-point rounding, on another random stream. Needs no_sync, fused_adam, empty_cache off and a CUDA
    device; the learning rate is then a device tensor filled every iteration, and Adam keeps its step on the GPU."""
    collect_graph: bool = False
    """Systems (BlinkMimic's --collect_graph --reset_masked): one collection step (observation, policy and action
    noise, the simulator's substeps including MuJoCo-Warp's solver loop, reward, termination, buffer write, normalizer
    updates, bin statistics and the resets of ended episodes as fixed-size masked updates) runs through a thin
    simulator wrapper (collector.py) in place of mjlab's manager env and is replayed as one CUDA graph after three
    eager warm-up steps: no host synchronization in a step. The same transitions up to floating-point rounding, on
    another random stream. Needs no_sync and the motion command's bin_fix, no eprobe_share and no observation history;
    the replay buffer's write head lives on the device. On a CPU device the wrapper runs eagerly."""
    overlap_collect: bool = False
    """Systems: each iteration's collection runs on a second CUDA stream, concurrently with that iteration's world-model
    and policy updates, once the collection and update graphs are captured (iterations before that run serially).
    The collector acts with its own copy of the policy, refreshed from the live policy at the start of every iteration
    (the parameters it acts with are the same as without overlap), and owns the observation and world-model
    normalizer statistics, copied to the trainer's at the start of every iteration; it draws from its own random
    state. The updates sample the buffer as it stood at the start of the iteration, without the rows the collection
    is overwriting: the newest steps reach them one iteration later. Needs collect_graph and cuda_graph on a GPU."""
    overlap_wm: bool = False
    """Systems (InstantTrack v1.3's --overlap_wm): once both update graphs are captured, the world-model updates run on
    their own stream concurrently with the policy update; imagination steps a copy of the world model (parameters and
    normalizers) taken at the start of each iteration's updates, one update round older. The world-model graph is
    captured on its own stream with its own random state. Needs cuda_graph."""
    # DEP-RL exploration (Schumacher et al., ICLR 2023; defaults: depRL's MyoSuite myoLegWalk settings)
    dep: bool = False
    """Explore with DEP as DEP-RL does (depRL's StochSwitchDep, per env): DEP alone drives every env for
    ``dep_init_steps``; then, outside every ``dep_test_episode_every``-th episode, it takes an env over for
    ``dep_intervention_length`` steps with probability ``dep_intervention_proba`` per step. The policy, with its
    action noise, acts otherwise. DEP senses every env's muscle lengths (the simulator's actuator lengths) and keeps
    learning at every step. Runs in the graphed collector (needs collect_graph)."""
    dep_init_steps: int = -1
    """Simulator steps of DEP alone at the start, as depRL fills its replay buffer with DEP before its first batch.
    -1: until the policy's first update (the warmup and the world-model-only iterations)."""
    dep_intervention_proba: float = 0.0004
    dep_intervention_length: int = 5
    dep_test_episode_every: int = 3
    """Every this many episodes of an env runs the policy alone (depRL's greedy episodes); 0: none."""
    dep_kappa: float = 1169.7
    dep_tau: int = 40
    dep_time_dist: int = 5
    dep_bias_rate: float = 0.002
    dep_s4avg: int = 2
    """DEP's gain, correlation window, correlation time lag, bias rate and sensor smoothing (depRL's names)."""
    dep_force_scale: float = 0.0
    """DEP's sensors: muscle lengths plus this times muscle forces, each min-max normalized (depRL's force_scale)."""
    max_hours: float = 0.0
    """Stop after this much training wall-clock (the runner's clock: compilation, graph capture and checkpoints
    included, process start-up and data loading excluded), saving a final checkpoint. 0: no limit."""

    # Optional Stage-2 resume / paired continuation controls (all default off; preserves v43 continuation behavior)
    resume_overrides: dict[str, object] = field(default_factory=dict)
    """Explicit config overrides to re-apply after ``runner.load()`` restores checkpoint ``NET_FIELDS`` and before
    ``torch.compile`` or CUDA graph capture."""
    resume_wm_warmup_iters: int = 0
    """Additional world-model-only warmup iterations immediately after a training resume (0: off)."""
    resume_pi_lr_mult: float | None = None
    """Optional policy learning-rate multiplier override applied after resume (None: keep checkpoint/configured schedule)."""
    resume_reset_pi_opt: bool = False
    """Reinitialize the policy optimizer state on training resume instead of restoring ``ck['opt_pi']`` (False: keep)."""

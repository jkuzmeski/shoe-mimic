"""Unit and smoke tests for the generative impedance runner (Hogan impedance + Nigg HMP)."""

from __future__ import annotations

from dataclasses import asdict
import math
from types import SimpleNamespace

import numpy as np
import torch

from muscle_supermimic.assets.robots import mshuman700
from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.tasks.generative_impedance.habitual_path import HabitualMotionPath
from muscle_supermimic.tasks.generative_impedance.impedance import GenerativeImpedanceMapper
from muscle_supermimic.tasks.generative_impedance.mdp import (
    bad_fall_analytic,
    ensure_hmp,
    generative_goal_analytic,
    heading_alignment_analytic,
    hmp_corridor_analytic,
    upright_pelvis_analytic,
)
from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads
from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry


def _make_synthetic_clip(path, info: ModelInfo, *, num_frames: int = 240, fps: float = 100.0, freq_hz: float = 1.5):
    t = np.arange(num_frames, dtype=np.float64) / fps
    q = np.zeros((num_frames, len(info.indep_names)), dtype=np.float64)
    for j, name in enumerate(info.indep_names):
        if name == "hip_flexion_r":
            q[:, j] = 0.25 + 0.45 * np.cos(2.0 * math.pi * freq_hz * t)
        elif name == "hip_flexion_l":
            q[:, j] = 0.25 - 0.45 * np.cos(2.0 * math.pi * freq_hz * t)
        elif name == "knee_angle_r":
            q[:, j] = 0.6 + 0.4 * np.sin(2.0 * math.pi * freq_hz * t)
        elif name == "ankle_angle_r":
            q[:, j] = 0.1 * np.sin(2.0 * math.pi * freq_hz * t + 0.5)
    root_pos = np.stack((3.0 * t, np.zeros_like(t), np.full_like(t, 0.96)), axis=-1)
    root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (num_frames, 1))
    np.savez(
        path,
        fps=fps,
        root_pos=root_pos,
        root_quat=root_quat,
        joint_pos=q,
        joint_names=np.array(info.indep_names),
    )


def test_task_registered_with_mjlab():
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    from muscle_supermimic.tasks.generative_impedance.runner import (
        GenerativeImpedanceRunner,
        GenerativeImpedanceRunnerCfg,
    )

    task_id = "Mjlab-SuperMimic-Flat-MS-Human-700-Generative-Impedance"
    env_cfg = load_env_cfg(task_id)
    rl_cfg = load_rl_cfg(task_id)
    runner_cls = load_runner_cls(task_id)

    assert runner_cls is GenerativeImpedanceRunner
    assert isinstance(rl_cfg, GenerativeImpedanceRunnerCfg)
    assert "generative_goal" in env_cfg.observations["goal"].terms
    assert {"hmp_corridor", "metabolic_cost", "mimic_forward_speed", "upright_pelvis", "heading_alignment"} <= set(
        env_cfg.rewards
    )
    assert "fall" in env_cfg.terminations and "root_pos_dev" not in env_cfg.terminations


def test_hmp_phase_extraction_and_corridor(tmp_path):
    m = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(m)
    kin = SkeletonKinematics(("pelvis", "calcn_r", "calcn_l"), "cpu", m)
    clip_path = tmp_path / "run.npz"
    _make_synthetic_clip(clip_path, info, num_frames=240, fps=100.0, freq_hz=1.5)
    motion = MotionLib([str(clip_path)], kin, control_dt=0.01, device="cpu")

    hmp = HabitualMotionPath.from_motion(kin, motion, num_bins=100)
    assert abs(hmp.stride_freq_hz - 1.5) < 0.1
    assert abs(hmp.mean_pelvis_height - 0.96) < 0.02
    assert bool(hmp.lower_limb_mask.any())

    # Circular wrap continuity at phase 0 and 1.
    q0, _, _ = hmp.sample(torch.tensor([0.0]))
    q1, _, _ = hmp.sample(torch.tensor([1.0]))
    torch.testing.assert_close(q0, q1, atol=1e-5, rtol=1e-5)

    # Zero excess inside corridor, positive & differentiable outside.
    f = torch.tensor([25, 50])
    q_mean, _, q_std = hmp.sample_at_frame(f)
    q_in = q_mean + 0.5 * q_std.clamp(min=0.035)
    assert float(hmp.corridor_excess(q_in, f, band_scale=1.0, min_band_rad=0.035).abs().max()) == 0.0

    q_out = (q_mean + 0.25).detach().requires_grad_(True)
    exc = hmp.corridor_excess(q_out, f, band_scale=1.0, min_band_rad=0.035)
    assert float(exc.min()) > 0.1
    exc.square().sum().backward()
    assert q_out.grad is not None and bool((q_out.grad > 0).all())


def test_generative_impedance_unanchor_and_virtual_vel(tmp_path):
    m = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(m)
    kin = SkeletonKinematics(("pelvis", "calcn_r", "calcn_l"), "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    muscle = MuscleActivation(m, substeps=5, dt=0.002, device="cpu")
    clip_path = tmp_path / "run.npz"
    _make_synthetic_clip(clip_path, info, num_frames=120, fps=100.0, freq_hz=1.5)
    motion = MotionLib([str(clip_path)], kin, control_dt=0.01, device="cpu")
    hmp = HabitualMotionPath.from_motion(kin, motion)

    legacy = ImpedanceMuscleMapper(
        m, kin, geo, motion.q, 0.01, "cpu", ref_qd=motion.qd, muscle=muscle, tau_act=0.05, zeta=0.9, tau_cap_frac=0.12
    )
    gen = GenerativeImpedanceMapper(
        m, kin, geo, motion.q, 0.01, "cpu", ref_qd=motion.qd, muscle=muscle, tau_act=0.05, zeta=0.9, tau_cap_frac=0.12,
        hmp=hmp, unanchor_alpha=0.0, unanchor_target="neutral", virtual_vel=False,
    )

    B = 4
    f = torch.tensor([10, 20, 30, 40])
    S = (
        motion.root_p[f],
        motion.root_R[f],
        motion.root_v[f],
        motion.root_w[f],
        motion.q[f],
        motion.qd[f],
        torch.full((B, info.num_muscles), 0.1),
        torch.zeros(B, 4),
    )
    theta = torch.randn(B, 3 * gen.nq) * 0.2
    u_leg = legacy(S, f, theta)
    u_gen = gen(S, f, theta)
    torch.testing.assert_close(u_gen, u_leg, atol=1e-6, rtol=1e-5)

    # At alpha = 1.0 (neutral + virtual_vel), output must be completely independent of ref_q / ref_qd.
    gen_v = GenerativeImpedanceMapper(
        m, kin, geo, motion.q.clone(), 0.01, "cpu", ref_qd=motion.qd.clone(), muscle=muscle,
        tau_act=0.05, zeta=0.9, tau_cap_frac=0.12, hmp=hmp, unanchor_alpha=1.0,
        unanchor_target="neutral", virtual_vel=True,
    )
    theta_req = (torch.randn(B, 3 * gen_v.nq) * 0.3).requires_grad_(True)
    imp0 = torch.zeros(B, gen_v.state_dim)
    u1, imp1 = gen_v(S, f, theta_req, imp_state=imp0, return_state=True)
    assert imp1.shape == (B, gen_v.state_dim)
    # Step 0 has valid=0 so virtual velocity is zero (no reset spike); step 1 uses (q_eq - prev_q_eq) / dt.
    u2, imp2 = gen_v(S, f + 1, theta_req + 0.05, imp_state=imp1, return_state=True)
    assert torch.isfinite(u1).all() and torch.isfinite(u2).all()
    assert float(u1.min()) >= 0.0 and float(u1.max()) <= 1.0
    u2.sum().backward()
    assert theta_req.grad is not None and torch.isfinite(theta_req.grad).all()

    # Perturbing ref_q and ref_qd at alpha = 1.0 must not change u1 or u2.
    with torch.no_grad():
        gen_v.ref_q.add_(1.23)
        gen_v.ref_qd.add_(-4.56)
        u1_b, imp1_b = gen_v(S, f, theta_req.detach(), imp_state=imp0, return_state=True)
        u2_b, _ = gen_v(S, f + 1, theta_req.detach() + 0.05, imp_state=imp1_b, return_state=True)
    torch.testing.assert_close(u1_b, u1.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(u2_b, u2.detach(), atol=1e-6, rtol=1e-6)


def test_generative_mdp_analytic_terms(tmp_path):
    m = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(m)
    kin = SkeletonKinematics(("pelvis", "calcn_r", "calcn_l"), "cpu", m)
    geo = MuscleGeometry(m, "cpu")
    clip_path = tmp_path / "run.npz"
    _make_synthetic_clip(clip_path, info, num_frames=180, fps=100.0, freq_hz=1.5)
    motion = MotionLib([str(clip_path)], kin, control_dt=0.01, device="cpu")
    heads = TrackingHeads(kin, motion, geo)
    hmp = ensure_hmp(heads)

    f = torch.tensor([20, 60])
    q_mean, _, _ = hmp.sample_at_frame(f)
    S = (
        motion.root_p[f].clone(),
        motion.root_R[f].clone(),
        motion.root_v[f].clone(),
        motion.root_w[f].clone(),
        q_mean.clone(),
        motion.qd[f].clone(),
        torch.full((2, info.num_muscles), 0.1),
        torch.zeros(2, 4),
    )
    ctx = StepCtx(S, f, torch.full((2, info.num_muscles), 0.1))

    goal = generative_goal_analytic(heads, ctx)
    assert goal.shape == (2, 2 + 1 + heads.nq + 1)
    assert float(hmp_corridor_analytic(heads, ctx).min()) == 1.0
    assert float(upright_pelvis_analytic(heads, ctx).min()) > 0.99
    assert float(heading_alignment_analytic(heads, ctx).min()) > 0.99
    assert not bool(bad_fall_analytic(heads, ctx).any())

    # Horizontal (x, y) drift must NOT trigger bad_fall.
    S_drift = (S[0] + torch.tensor([50.0, -20.0, 0.0]),) + S[1:]
    assert not bool(bad_fall_analytic(heads, StepCtx(S_drift, f)).any())

    # Dropping pelvis height below 0.55 * mean_height MUST trigger bad_fall.
    p_low = S[0].clone()
    p_low[:, 2] = 0.3
    S_fall = (p_low,) + S[1:]
    assert bool(bad_fall_analytic(heads, StepCtx(S_fall, f)).all())


def test_generative_runner_curriculum_and_smoke(tmp_path):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.tasks.generative_impedance.env_cfg import mshuman700_generative_impedance_env_cfg
    from muscle_supermimic.tasks.generative_impedance.runner import (
        GenerativeImpedanceRunner,
        GenerativeImpedanceRunnerCfg,
    )

    m = mshuman700.compiled_model(locomotion=True)
    info = ModelInfo(m)
    clip_path = tmp_path / "run.npz"
    _make_synthetic_clip(clip_path, info, num_frames=120, fps=100.0, freq_hz=1.5)

    env_cfg = mshuman700_generative_impedance_env_cfg(digital_shoes=False, passive_mtp=False, anchored_warmup=True)
    env_cfg.scene.num_envs = 2
    env_cfg.auto_reset = False
    env_cfg.commands["motion"].motion_file = str(clip_path)
    env_cfg.commands["motion"].compile = False

    rl_cfg = GenerativeImpedanceRunnerCfg(
        wm_hidden=(64,),
        enc_hidden=(64,),
        dec_hidden=(64,),
        critic_hidden=(64,),
        latent_dim=8,
        wm_window=2,
        wm_batches=1,
        wm_batch=4,
        wm_only_iters=0,
        pi_batch=4,
        horizon=2,
        warmup_steps=6,
        buffer_steps=16,
        compile=False,
        amp="none",
        impedance_unanchor_warmup_iters=10,
        impedance_unanchor_iters=20,
        impedance_unanchor_init=0.0,
        impedance_unanchor_final=1.0,
        mimic_fade_warmup_iters=10,
        mimic_fade_iters=20,
        mimic_fade_final_scale=0.0,
    )

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device="cpu"))
    try:
        runner = GenerativeImpedanceRunner(env, asdict(rl_cfg), log_dir=str(tmp_path), device="cpu")
        assert runner.imp_state_dim == 3 * runner.impedance.nq + runner.impedance.nq + 1

        # Curriculum progression check.
        runner.update_reward_curriculum(0)
        assert abs(float(runner.impedance.unanchor_alpha) - 0.0) < 1e-6
        qpos_idx = runner.reward_names.index("mimic_qpos")
        hmp_idx = runner.reward_names.index("hmp_corridor")
        w_qpos_0 = float(runner.reward_w[qpos_idx])
        w_hmp_0 = float(runner.reward_w[hmp_idx])

        runner.update_reward_curriculum(20)
        assert abs(float(runner.impedance.unanchor_alpha) - 0.5) < 1e-6
        assert abs(float(runner.heads.unanchor_alpha) - 0.5) < 1e-6
        assert abs(float(runner.reward_w[qpos_idx]) - 0.5 * w_qpos_0) < 1e-6
        assert abs(float(runner.reward_w[hmp_idx]) - w_hmp_0) < 1e-6

        runner.update_reward_curriculum(30)
        assert abs(float(runner.impedance.unanchor_alpha) - 1.0) < 1e-6
        assert abs(float(runner.reward_w[qpos_idx]) - 0.0) < 1e-6
        assert abs(float(runner.reward_w[hmp_idx]) - w_hmp_0) < 1e-6

        # Collect + WM update + policy update + save/load + WM warm-start.
        runner.init_collection()
        stats = {k: [] for k in runner.stats_keys}
        runner.collect(8, stats)
        wm_loss, _, _ = runner.wm_update()
        pi_loss, v_loss, *_ = runner.policy_update()
        assert torch.isfinite(wm_loss) and torch.isfinite(pi_loss) and torch.isfinite(v_loss)

        ckpt = tmp_path / "gen.pt"
        runner.save(str(ckpt))
        runner.update_reward_curriculum(0)
        assert abs(float(runner.impedance.unanchor_alpha) - 0.0) < 1e-6
        runner.load(str(ckpt), load_cfg={"actor": True})
        assert abs(float(runner.impedance.unanchor_alpha) - 1.0) < 1e-6

        # World-model-only warm-start check.
        runner.load_world_model(str(ckpt))
    finally:
        env.close()

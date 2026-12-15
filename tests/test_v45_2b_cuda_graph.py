"""CUDA-graph capture, replay, overlap, and eager-vs-graph parity tests for v45 Option 2b."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from muscle_supermimic.assets.robots.model_info import ModelInfo
from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
from test_mtp_physics import _write_periodic_treadmill_clip
from test_v44_3_resume import _tiny_impedance_cfg

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_paired_cuda_env(
    tmp_path: Path, *, num_envs: int = 32, n_frames: int = 90, seed: int = 42, compliant_tendons: bool = False
):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    names = list(ModelInfo(get_spec(locomotion=True).compile()).indep_names)
    clips = []
    for shoe in ("Dev3", "FR3"):
        clip = tmp_path / shoe / "test.npz"
        clip.parent.mkdir(parents=True, exist_ok=True)
        _write_periodic_treadmill_clip(clip, n_frames, names)
        clips.append(str(clip))
    manifest = tmp_path / "clips.txt"
    manifest.write_text("\n".join(clips) + "\n", encoding="utf-8")
    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.auto_reset = False
    cfg.commands["motion"].motion_file = str(manifest)
    cfg.commands["motion"].bin_fix = True
    cfg.commands["motion"].compliant_tendons = compliant_tendons
    cfg.commands["motion"].compile = False
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))


def _synthetic_grf(n_frames: int = 180, device: str = "cuda:0") -> torch.Tensor:
    return ((torch.arange(n_frames, device=device) % 15 >= 5).float() * 300.0)[:, None].expand(-1, 2).clone()


def _cg_cfg(**extra) -> dict:
    base = _tiny_impedance_cfg(
        wm_hidden=(64, 64, 64),
        enc_hidden=(64, 64, 64),
        dec_hidden=(64, 64, 64),
        critic_hidden=(32, 32),
        buffer_steps=64,
        warmup_steps=20,
        wm_window=3,
        wm_batches=2,
        wm_batch=16,
        wm_only_iters=0,
        horizon=3,
        pi_batch=32,
        critic_epochs=1,
        critic_minibatches=1,
        utd=1.0,
        lr=3e-4,
        pi_ema=0.99,
        pi_opt="muon",
        wm_opt="muon",
        fused_adam=True,
        no_sync=True,
        empty_cache=False,
        cuda_graph=True,
        collect_graph=True,
        overlap_collect=True,
        overlap_wm=True,
        compile=False,
        amp="none",
        human_target=(15.6, 15.0, 4.0),
        human_mode="joint",
        human_alpha=0.01,
        human_wm_weight=0.1,
        human_raw_weight=0.25,
        human_phase_bins=2,
        log_interval=2,
        save_interval=100,
    )
    base.update(extra)
    return base


@pytest.mark.parametrize("human_mode", ["joint", "control", "head"])
def test_v45_2b_cuda_graph_capture_and_replay(tmp_path: Path, human_mode: str):
    """CUDA graphs (wm + policy + collect + overlap) capture & replay cleanly across all 2b modes."""
    env = _make_paired_cuda_env(tmp_path / human_mode, num_envs=32)
    try:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        runner = SuperMimicRunner(env, _cg_cfg(human_mode=human_mode), log_dir=str(tmp_path / f"run_{human_mode}"), device="cuda:0")
        runner.motion.grf_z_n = _synthetic_grf(runner.motion.num_frames, device="cuda:0")

        runner.learn(8)

        assert runner.graphs is not None
        assert runner.graphs["wm"].graph is not None and runner.graphs["wm"].calls >= 8
        assert runner.graphs["policy"].graph is not None and runner.graphs["policy"].calls >= 5
        assert runner.collector is not None and runner.collector.graph is not None and runner.collector.calls >= 8

        assert bool(runner.human_stats["paired_valid"])
        assert torch.isfinite(runner.human_stats["wm_I_vs_R"])
        assert float(runner.human_stats["code_grad"]) > 0.0
        assert float(runner.pi.human_code.detach().norm()) > 0.0

        for mod in (runner.wm, runner.pi, runner.critic, runner.deployed):
            assert all(torch.isfinite(p).all() for p in mod.parameters())
        if human_mode in ("joint", "head"):
            assert runner.energy_head is not None
            assert bool(runner.human_stats["C_R_valid"])
            assert float(runner.energy_head.net[-1].weight.detach().norm()) > 0.0
            assert all(torch.isfinite(p).all() for p in runner.energy_head.parameters())
        else:
            assert runner.energy_head is None

        if human_mode == "joint":
            ckpt = str(tmp_path / "joint_cg.pt")
            runner.save(ckpt)
            resumed = SuperMimicRunner(env, _cg_cfg(human_mode="joint", resume=True), log_dir=str(tmp_path / "resumed"), device="cuda:0")
            resumed.motion.grf_z_n = _synthetic_grf(resumed.motion.num_frames, device="cuda:0")
            resumed.load(ckpt)
            assert torch.is_tensor(resumed.opt_energy.param_groups[0]["lr"])
            assert all(torch.is_tensor(g["lr"]) for g in resumed.opt_pi.param_groups)
            torch.testing.assert_close(resumed.deployed.context(), runner.deployed.context())
            torch.testing.assert_close(resumed.energy_head.state_dict(), runner.energy_head.state_dict())
            resumed.learn(6)
            assert resumed.graphs["wm"].graph is not None and resumed.graphs["policy"].graph is not None
            assert all(torch.isfinite(p).all() for p in resumed.pi.parameters())
            assert all(torch.isfinite(p).all() for p in resumed.energy_head.parameters())
    finally:
        env.close()


def _clone_runner_state(dst: SuperMimicRunner, src: SuperMimicRunner) -> None:
    dst.wm.load_state_dict(copy.deepcopy(src.wm.state_dict()))
    dst.pi.load_state_dict(copy.deepcopy(src.pi.state_dict()))
    dst.critic.load_state_dict(copy.deepcopy(src.critic.state_dict()))
    if dst.pi_avg is not None and src.pi_avg is not None:
        dst.pi_avg.load_state_dict(copy.deepcopy(src.pi_avg.state_dict()))
        dst._ema_n = src._ema_n
    if dst.energy_head is not None and src.energy_head is not None:
        dst.energy_head.load_state_dict(copy.deepcopy(src.energy_head.state_dict()))


def test_v45_2b_eager_vs_cuda_graph_parity(tmp_path: Path):
    """Eager (no_sync=False) vs CUDA-graph (no_sync=True) multi-step parity on identical replay batches, including ok=False."""
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    env = _make_paired_cuda_env(tmp_path / "parity", num_envs=32, seed=123)
    try:
        eager_cfg = _cg_cfg(
            human_mode="joint",
            cuda_graph=False,
            collect_graph=False,
            overlap_collect=False,
            overlap_wm=False,
            no_sync=False,
            fused_adam=True,
            pi_opt="adam",
            wm_opt="adam",
            critic_epochs=1,
            critic_minibatches=1,
        )
        graph_cfg = _cg_cfg(
            human_mode="joint",
            cuda_graph=True,
            collect_graph=False,
            overlap_collect=False,
            overlap_wm=False,
            no_sync=True,
            fused_adam=True,
            pi_opt="adam",
            wm_opt="adam",
            critic_epochs=1,
            critic_minibatches=1,
        )

        r_eager = SuperMimicRunner(env, eager_cfg, device="cuda:0")
        r_graph = SuperMimicRunner(env, graph_cfg, device="cuda:0")
        grf = _synthetic_grf(r_eager.motion.num_frames, device="cuda:0")
        r_eager.motion.grf_z_n = grf
        r_graph.motion.grf_z_n = grf

        r_eager.init_collection()
        stats = {k: [] for k in r_eager.stats_keys}
        r_eager.collect(24, stats)
        # Clone weights AND post-collection normalizer statistics so both runners start identically.
        _clone_runner_state(r_graph, r_eager)

        # Capture fixed deterministic replay window & paired starts (one valid, one missing-shoe invalid).
        r_eager._prepare_human_graph_state()
        r_graph._prepare_human_graph_state()
        fixed_w = {k: v.clone() for k, v in r_eager.buffer.sample_windows(eager_cfg["wm_batch"], eager_cfg["wm_window"]).items()}
        fixed_s, fixed_h = r_eager._paired_starts(eager_cfg["pi_batch"])
        fixed_s = {k: v.clone() for k, v in fixed_s.items()}
        fixed_h = {k: v.clone() for k, v in fixed_h.items()}

        # Build an invalid paired batch (all transitions forced to clip 0 -> FR3 missing -> ok=False).
        dev0 = int((r_eager.dev_clip).nonzero(as_tuple=False)[0].item())
        f_clip0 = int(r_eager.motion.clip_start[dev0].item()) + 6
        bad_s = {k: v.clone() for k, v in fixed_s.items()}
        bad_s["f"] = torch.full_like(bad_s["f"], f_clip0)

        # Static input buffers read by both runners on every update so graph replay sees the exact same batches.
        w_buf = {k: v.clone() for k, v in fixed_w.items()}
        s_buf = {k: v.clone() for k, v in fixed_s.items()}
        h_buf = {k: v.clone() for k, v in fixed_h.items()}

        for r in (r_eager, r_graph):
            r.buffer = r_eager.buffer
            r.buffer.sample_windows = lambda B, k, _w=w_buf: _w  # type: ignore[assignment]
            r._paired_starts = lambda B, _s=s_buf, _h=h_buf: (_s, _h)  # type: ignore[assignment]

        wm_g, pi_g = r_graph.make_graphs()
        assert wm_g.warmup == 3 and pi_g.warmup == 3

        # Run 6 steps: step 0 eager EMA init, steps 1..3 graph warmup, step 4 capture + replay, step 5 pure replay.
        for step in range(6):
            torch.manual_seed(1000 + step)
            torch.cuda.manual_seed_all(1000 + step)
            wm_e_out = r_eager.wm_update()
            pi_e_out = r_eager.policy_update()

            torch.manual_seed(1000 + step)
            torch.cuda.manual_seed_all(1000 + step)
            wm_g_out = wm_g()
            pi_g_out = pi_g()

            for a, b in zip(wm_e_out, wm_g_out, strict=True):
                torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4)
            for idx, (a, b) in enumerate(zip(pi_e_out, pi_g_out, strict=True)):
                # pi_out[3] is the unclipped gradient norm `gn`, which has ~1e-3 GPU atomicAdd backward jitter even eager-vs-eager.
                if idx == 3:
                    torch.testing.assert_close(b, a, atol=5e-3, rtol=3e-3)
                else:
                    torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4)

        assert wm_g.graph is not None and wm_g.calls == 6
        assert pi_g.graph is not None and pi_g.calls == 5

        torch.testing.assert_close(r_graph.pi.human_code, r_eager.pi.human_code, atol=2e-4, rtol=2e-4)
        for (kn, pe), (_, pg) in zip(r_eager.energy_head.named_parameters(), r_graph.energy_head.named_parameters(), strict=True):
            torch.testing.assert_close(pg, pe, atol=2e-4, rtol=2e-4, msg=f"energy_head.{kn}")
        for (kn, pe), (_, pg) in zip(r_eager.pi.named_parameters(), r_graph.pi.named_parameters(), strict=True):
            assert float((pg.detach() - pe.detach()).abs().mean()) < 5e-5, f"pi.{kn} mean diff too large"
            torch.testing.assert_close(pg, pe, atol=2e-3, rtol=2e-3, msg=f"pi.{kn}")
        for (kn, pe), (_, pg) in zip(r_eager.wm.named_parameters(), r_graph.wm.named_parameters(), strict=True):
            assert float((pg.detach() - pe.detach()).abs().mean()) < 5e-5, f"wm.{kn} mean diff too large"
            torch.testing.assert_close(pg, pe, atol=2e-3, rtol=2e-3, msg=f"wm.{kn}")
        for key in ("wm_I_vs_R", "C_R_Dev3", "C_R_FR3", "I_Dev3", "I_FR3", "C_I_Dev3", "C_I_FR3"):
            torch.testing.assert_close(r_graph.human_stats[key], r_eager.human_stats[key], atol=2e-4, rtol=2e-4, msg=key)
        torch.testing.assert_close(
            r_graph.human_stats["code_grad"], r_eager.human_stats["code_grad"], atol=5e-3, rtol=3e-3, msg="code_grad"
        )
        assert bool(r_graph.human_stats["paired_valid"]) and bool(r_eager.human_stats["paired_valid"])

        # Now flip the static start buffer to an invalid-coverage batch (ok=False) and replay the captured graph!
        hc_before = r_graph.pi.human_code.detach().clone()
        eh_before = {k: v.detach().clone() for k, v in r_graph.energy_head.state_dict().items()}
        dec_before = r_graph.pi.dec[-1].weight.detach().clone()
        hc_step_before = r_graph.opt_pi.state[r_graph.pi.human_code]["step"].clone()
        hc_m_before = r_graph.opt_pi.state[r_graph.pi.human_code]["exp_avg"].clone()

        for k in s_buf:
            s_buf[k].copy_(bad_s[k])
        torch.manual_seed(2000)
        torch.cuda.manual_seed_all(2000)
        pi_e_bad = r_eager.policy_update()
        torch.manual_seed(2000)
        torch.cuda.manual_seed_all(2000)
        pi_g_bad = pi_g()

        assert not bool(r_eager.human_stats["paired_valid"])
        assert not bool(r_graph.human_stats["paired_valid"])
        assert float(r_graph.human_stats["code_grad"]) == 0.0
        # human_code, its Adam state, and energy_head must stay completely frozen when ok=False.
        torch.testing.assert_close(r_graph.pi.human_code, hc_before, atol=0.0, rtol=0.0)
        torch.testing.assert_close(r_graph.opt_pi.state[r_graph.pi.human_code]["step"], hc_step_before, atol=0.0, rtol=0.0)
        torch.testing.assert_close(r_graph.opt_pi.state[r_graph.pi.human_code]["exp_avg"], hc_m_before, atol=0.0, rtol=0.0)
        for k, v in r_graph.energy_head.state_dict().items():
            torch.testing.assert_close(v, eh_before[k], atol=0.0, rtol=0.0, msg=f"frozen energy_head.{k}")
        # Tracking decoder weights still update and match eager!
        assert float((r_graph.pi.dec[-1].weight.detach() - dec_before).abs().max()) > 0.0
        assert float((r_graph.pi.dec[-1].weight.detach() - r_eager.pi.dec[-1].weight.detach()).abs().mean()) < 5e-5
        torch.testing.assert_close(r_graph.pi.dec[-1].weight, r_eager.pi.dec[-1].weight, atol=2e-3, rtol=2e-3)
        for idx, (a, b) in enumerate(zip(pi_e_bad, pi_g_bad, strict=True)):
            if idx == 3:
                assert torch.isfinite(b) and float(b) > 0.0
                torch.testing.assert_close(b, a, atol=5e-2, rtol=5e-2)
            else:
                torch.testing.assert_close(b, a, atol=5e-4, rtol=5e-4)
    finally:
        env.close()


def test_v45_2b_stateful_compliant_tendon_cuda_graph_and_parity(tmp_path: Path):
    """Stateful lm_geo compliant-tendon power captures & replays cleanly with overlap and matches eager."""
    torch.manual_seed(77)
    torch.cuda.manual_seed_all(77)
    env = _make_paired_cuda_env(tmp_path / "stateful", num_envs=32, seed=77, compliant_tendons=True)
    try:
        # 1. End-to-end CUDA graph + collect_graph + overlap_collect + overlap_wm capture & replay.
        runner = SuperMimicRunner(env, _cg_cfg(human_mode="joint"), log_dir=str(tmp_path / "run_stateful"), device="cuda:0")
        runner.motion.grf_z_n = _synthetic_grf(runner.motion.num_frames, device="cuda:0")
        assert runner.stateful_tendon_power

        runner.learn(8)

        assert "lm" in runner.buffer.fields and "power" in runner.buffer.fields
        assert runner.collector is not None and runner.collector.lm_geo is not None
        assert torch.isfinite(runner.collector.lm_geo).all()
        assert runner.graphs is not None
        assert runner.graphs["wm"].graph is not None and runner.graphs["policy"].graph is not None
        assert runner.collector.graph is not None
        assert bool(runner.human_stats["paired_valid"]) and bool(runner.human_stats["C_R_valid"])
        assert torch.isfinite(runner.human_stats["wm_I_vs_R"])
        assert float(runner.human_stats["code_grad"]) > 0.0
        assert float(runner.pi.human_code.detach().norm()) > 0.0
        assert float(runner.energy_head.net[-1].weight.detach().norm()) > 0.0

        # 2. Eager vs CUDA-graph parity on identical stateful (lm, lm0, power) replay batches.
        common = dict(
            human_mode="joint", collect_graph=False, overlap_collect=False, overlap_wm=False,
            fused_adam=True, pi_opt="adam", wm_opt="adam", critic_epochs=1, critic_minibatches=1,
        )
        r_e = SuperMimicRunner(env, _cg_cfg(cuda_graph=False, no_sync=False, **common), device="cuda:0")
        r_g = SuperMimicRunner(env, _cg_cfg(cuda_graph=True, no_sync=True, **common), device="cuda:0")
        grf = _synthetic_grf(r_e.motion.num_frames, device="cuda:0")
        r_e.motion.grf_z_n = r_g.motion.grf_z_n = grf
        r_e.init_collection()
        stats = {k: [] for k in r_e.stats_keys}
        r_e.collect(24, stats)
        assert r_e._collect_lm is not None and torch.isfinite(r_e._collect_lm).all()
        _clone_runner_state(r_g, r_e)

        r_e._prepare_human_graph_state()
        r_g._prepare_human_graph_state()
        w_buf = {k: v.clone() for k, v in r_e.buffer.sample_windows(r_e.cfg.wm_batch, r_e.cfg.wm_window).items()}
        assert "lm0" in w_buf and "power" in w_buf
        s_raw, h_raw = r_e._paired_starts(r_e.cfg.pi_batch)
        assert "lm" in s_raw
        s_buf = {k: v.clone() for k, v in s_raw.items()}
        h_buf = {k: v.clone() for k, v in h_raw.items()}
        for r in (r_e, r_g):
            r.buffer = r_e.buffer
            r.buffer.sample_windows = lambda B, k, _w=w_buf: _w  # type: ignore[assignment]
            r._paired_starts = lambda B, _s=s_buf, _h=h_buf: (_s, _h)  # type: ignore[assignment]

        wm_g, pi_g = r_g.make_graphs()
        for step in range(6):
            torch.manual_seed(3000 + step)
            torch.cuda.manual_seed_all(3000 + step)
            wm_e_out = r_e.wm_update()
            pi_e_out = r_e.policy_update()
            torch.manual_seed(3000 + step)
            torch.cuda.manual_seed_all(3000 + step)
            wm_g_out = wm_g()
            pi_g_out = pi_g()
            for a, b in zip(wm_e_out, wm_g_out, strict=True):
                torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4)
            for idx, (a, b) in enumerate(zip(pi_e_out, pi_g_out, strict=True)):
                if idx == 3:
                    torch.testing.assert_close(b, a, atol=5e-3, rtol=3e-3)
                else:
                    torch.testing.assert_close(b, a, atol=2e-4, rtol=2e-4)

        assert wm_g.graph is not None and pi_g.graph is not None
        torch.testing.assert_close(r_g.pi.human_code, r_e.pi.human_code, atol=2e-4, rtol=2e-4)
        for key in ("wm_I_vs_R", "C_R_Dev3", "C_R_FR3", "I_Dev3", "I_FR3", "C_I_Dev3", "C_I_FR3"):
            torch.testing.assert_close(r_g.human_stats[key], r_e.human_stats[key], atol=2e-4, rtol=2e-4, msg=key)
    finally:
        env.close()

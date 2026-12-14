"""Focused unit + disposable resume-and-reload pilot tests for v44.3 paired continuation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _make_tiny_cpu_env(tmp_path: Path, *, num_envs: int = 2, n_frames: int = 30):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from test_mtp_physics import _write_periodic_treadmill_clip

    m_bare = get_spec(locomotion=True).compile()
    clip = tmp_path / "run.npz"
    _write_periodic_treadmill_clip(clip, n_frames, list(ModelInfo(m_bare).indep_names))
    env_cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    env_cfg.scene.num_envs = num_envs
    env_cfg.auto_reset = False
    env_cfg.commands["motion"].motion_file = str(clip)
    env_cfg.commands["motion"].compile = False
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"))


def _tiny_impedance_cfg(**extra) -> dict:
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg

    base = asdict(SuperMimicRunnerCfg(
        wm_hidden=(32,),
        enc_hidden=(32,),
        dec_hidden=(32,),
        critic_hidden=(16,),
        buffer_steps=20,
        warmup_steps=6,
        wm_window=3,
        wm_batches=1,
        wm_batch=8,
        wm_only_iters=0,
        horizon=2,
        pi_batch=4,
        critic_epochs=1,
        critic_minibatches=2,
        utd=1.0,
        lr=3e-4,
        pi_ema=0.9,
        compile=False,
        amp="none",
        log_interval=1,
        save_interval=2,
        impedance_action=True,
        impedance_tau_act=0.02,
        impedance_omega_n=10.0,
        impedance_zeta=0.9,
        impedance_tau_cap_frac=0.25,
        impedance_act_aware=True,
        impedance_metabolic_reg=True,
        impedance_metabolic_reg_clip=(0.5, 2.5),
        impedance_pgd_iters=12,
        impedance_reg=1e-2,
        impedance_cocontract_scale=0.0,
    ))
    base.update(extra)
    return base


def _create_source_ckpt(env, src_dir: Path, *, start_it: int = 8000, start_sim_steps: int = 123456) -> Path:
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner

    src_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    runner = SuperMimicRunner(env, _tiny_impedance_cfg(), log_dir=str(src_dir), device="cpu")
    runner.learn(num_learning_iterations=2)
    runner.it = start_it
    runner.sim_steps = start_sim_steps
    ckpt = src_dir / f"model_{start_it:06d}.pt"
    runner.save(str(ckpt))
    return ckpt


def test_resume_overrides_survive_load_and_persist_through_train_and_reload(tmp_path):
    """Explicit resume overrides survive NET_FIELDS reload, write provenance SHA256+diff, affect train/eval, and save cleanly."""
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner, sha256_file
    import run_v44_3_paired as paired

    env = _make_tiny_cpu_env(tmp_path)
    try:
        src_ckpt = _create_source_ckpt(env, tmp_path / "v43-corridor-8k", start_it=8000, start_sim_steps=123456)
        expected_sha = sha256_file(src_ckpt)

        # Start with intentionally mismatched wm_hidden so load() MUST rebuild networks AND still keep overrides.
        out_dir = tmp_path / "v44.3-override-test"
        ov = {
            "recruitment_knee_target": 0.10,
            "recruitment_bi_multiplier": 2.0,
            "impedance_reg": 0.02,
            "impedance_pgd_iters": 16,
        }
        cfg = _tiny_impedance_cfg(wm_hidden=(64,), resume=True, resume_overrides=ov, save_interval=2)
        runner = SuperMimicRunner(env, cfg, log_dir=str(out_dir), device="cpu")
        assert runner._compiled is False
        runner.load(str(src_ckpt))

        # 1. Architecture restored from checkpoint while explicit overrides survived.
        assert runner.cfg.wm_hidden == (32,)
        assert runner.cfg.recruitment_knee_target == pytest.approx(0.10)
        assert runner.cfg.recruitment_bi_multiplier == pytest.approx(2.0)
        assert runner.cfg.impedance_reg == pytest.approx(0.02)
        assert runner.cfg.impedance_pgd_iters == 16
        assert runner.impedance.recruitment_knee_target == pytest.approx(0.10)
        assert runner.impedance.recruitment_bi_multiplier == pytest.approx(2.0)
        assert runner.impedance.pgd_iters == 16

        # 2. Provenance file records exact source SHA256, iteration, sim_steps, overrides, and config diff.
        prov_path = out_dir / "resume-provenance.json"
        assert prov_path.is_file()
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        assert prov["source_checkpoint_sha256"] == expected_sha
        assert prov["source_iteration"] == 8000
        assert prov["source_sim_steps"] == 123456
        for k, v in ov.items():
            assert prov["resume_overrides"][k] == pytest.approx(v)
            assert k in prov["config_diff"]
            assert prov["config_diff"][k]["effective"] == pytest.approx(v)

        # 3. Override affects both no_grad collection/eval AND grad-enabled imagination path.
        env.unwrapped.reset()
        obs = env.get_observations()
        S = runner.cmd.read_state()
        f = runner.cmd.f.clone()
        u_eval = runner.get_inference_policy()(obs)
        assert torch.isfinite(u_eval).all() and bool(((u_eval >= 0.0) & (u_eval <= 1.0)).all())

        runner.pi.train()
        runner.opt_pi.zero_grad(set_to_none=True)
        u_imag = runner.map_action(runner.pi, obs["policy"], obs["goal"], S, f)
        u_imag.square().sum().backward()
        grad_norms = [float(p.grad.norm()) for p in runner.pi.parameters() if p.grad is not None]
        assert any(g > 0.0 for g in grad_norms)

        # 4. Iteration advancement and save cadence from 8000 -> 8004 saving every 2 (8002, 8004).
        runner.learn(num_learning_iterations=4)
        assert runner.it == 8004
        assert (out_dir / "model_008002.pt").is_file()
        assert (out_dir / "model_008004.pt").is_file()
        assert paired._expected_save_iters(8000, 1000, 250) == [8250, 8500, 8750, 9000]

        # 5. Saved checkpoint embeds effective override + provenance, and reloads cleanly without extra flags.
        ck_saved = torch.load(out_dir / "model_008004.pt", map_location="cpu", weights_only=False)
        assert ck_saved["cfg"]["recruitment_knee_target"] == pytest.approx(0.10)
        assert ck_saved["cfg"]["recruitment_bi_multiplier"] == pytest.approx(2.0)
        assert ck_saved["cfg"]["impedance_reg"] == pytest.approx(0.02)
        assert ck_saved["cfg"]["impedance_pgd_iters"] == 16
        assert ck_saved["resume_provenance"]["source_checkpoint_sha256"] == expected_sha

        fresh = SuperMimicRunner(env, _tiny_impedance_cfg(), log_dir=None, device="cpu")
        fresh.load(str(out_dir / "model_008004.pt"), load_cfg={"actor": True})
        assert fresh.impedance.recruitment_knee_target == pytest.approx(0.10)
        assert fresh.impedance.recruitment_bi_multiplier == pytest.approx(2.0)
        assert fresh.impedance.pgd_iters == 16

        # 6. Architectural field override mismatch must fail fast.
        bad = SuperMimicRunner(env, _tiny_impedance_cfg(resume=True, resume_overrides={"enc_hidden": (64,)}), device="cpu")
        with pytest.raises(ValueError, match="architectural"):
            bad.load(str(src_ckpt))
    finally:
        env.close()


def test_stage2_resume_controls_warmup_pi_lr_mult_and_reset_opt(tmp_path):
    """Stage-2 resume controls: default-off preserves checkpoint opt/LR; opt-in warmup/lr-mult/reset-opt work cleanly."""
    import copy
    import csv

    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    import run_v44_3_paired as paired

    env = _make_tiny_cpu_env(tmp_path)
    try:
        src_ckpt = _create_source_ckpt(env, tmp_path / "src", start_it=8000, start_sim_steps=5000)
        src_ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)

        # 1. Default-off preserves exact opt_pi state and updates policy on iter 8000.
        r_def = SuperMimicRunner(env, _tiny_impedance_cfg(resume=True), log_dir=str(tmp_path / "def"), device="cpu")
        r_def.load(str(src_ckpt))
        assert paired._opt_state_equal(r_def.opt_pi.state_dict(), src_ck["opt_pi"])
        assert r_def._resume_wm_warmup_until is None
        pi_before = paired._params_snapshot(r_def.pi)
        r_def.learn(num_learning_iterations=1)
        assert paired._state_dict_max_abs_delta(pi_before, paired._params_snapshot(r_def.pi)) > 0.0

        # 2. Stage-2 opt-in: wm_warmup_iters=2 holds policy/critic frozen for 2 iters, then unfreezes on iter 3;
        #    resume_reset_pi_opt empties opt_pi state while keeping opt_wm/opt_v; resume_pi_lr_mult scales pi_lr.
        s2_dir = tmp_path / "stage2"
        r_s2 = SuperMimicRunner(
            env,
            _tiny_impedance_cfg(
                resume=True,
                resume_wm_warmup_iters=2,
                resume_pi_lr_mult=0.25,
                resume_reset_pi_opt=True,
            ),
            log_dir=str(s2_dir),
            device="cpu",
        )
        r_s2.load(str(src_ckpt))
        assert len(r_s2.opt_pi.state_dict()["state"]) == 0
        assert paired._opt_state_equal(r_s2.opt_wm.state_dict(), src_ck["opt_wm"])
        assert paired._opt_state_equal(r_s2.opt_v.state_dict(), src_ck["opt_v"])
        assert r_s2._resume_wm_warmup_until == 8002
        expected_lr = r_s2.lr_at(8000) * 0.25
        assert float(r_s2.opt_pi.param_groups[0]["lr"]) == pytest.approx(expected_lr, rel=1e-6)

        wm_0 = paired._params_snapshot(r_s2.wm)
        pi_0 = paired._params_snapshot(r_s2.pi)
        v_0 = paired._params_snapshot(r_s2.critic)
        r_s2.learn(num_learning_iterations=2)
        assert r_s2.it == 8002
        assert paired._state_dict_max_abs_delta(wm_0, paired._params_snapshot(r_s2.wm)) > 0.0
        assert paired._state_dict_max_abs_delta(pi_0, paired._params_snapshot(r_s2.pi)) == 0.0
        assert paired._state_dict_max_abs_delta(v_0, paired._params_snapshot(r_s2.critic)) == 0.0

        # Next iteration (8002 -> 8003) resumes policy & critic updates at 0.25x policy LR.
        r_s2.learn(num_learning_iterations=1)
        assert r_s2.it == 8003
        assert paired._state_dict_max_abs_delta(pi_0, paired._params_snapshot(r_s2.pi)) > 0.0
        assert paired._state_dict_max_abs_delta(v_0, paired._params_snapshot(r_s2.critic)) > 0.0
        rows = list(csv.DictReader((s2_dir / "train_log.csv").open("r", encoding="utf-8")))
        assert float(rows[-1]["pi_mult"]) == pytest.approx(0.25)
        assert float(rows[-1]["pi_lr"]) == pytest.approx(float(rows[-1]["lr"]) * 0.25, rel=1e-4)

        # 3. Source checkpoint with completed lr_decay_ret ramp must not override explicit resume_pi_lr_mult.
        ck_dec = copy.deepcopy(src_ck)
        ck_dec["cfg"]["lr_decay_ret"] = 0.5
        ck_dec["ctrl"]["decay_at"] = 1000
        dec_ckpt = tmp_path / "src_decayed.pt"
        torch.save(ck_dec, dec_ckpt)
        r_dec = SuperMimicRunner(
            env,
            _tiny_impedance_cfg(resume=True, lr_decay_ret=0.5, resume_pi_lr_mult=0.25),
            log_dir=str(tmp_path / "stage2_dec"),
            device="cpu",
        )
        r_dec.load(str(dec_ckpt))
        assert r_dec._decay_at is None and r_dec.cfg.lr_decay_ret == 0.0
        assert r_dec._current_pi_lr_mult(8000) == pytest.approx(0.25)
        assert float(r_dec.opt_pi.param_groups[0]["lr"]) == pytest.approx(r_dec.lr_at(8000) * 0.25, rel=1e-6)
    finally:
        env.close()


def test_disposable_resume_and_reload_pilot_verifier(tmp_path):
    """End-to-end disposable paired pilot checks weights, opts, LRs, replay, grads, reload, and A-vs-B isolation."""
    import run_v44_3_paired as paired

    env = _make_tiny_cpu_env(tmp_path)
    try:
        src_ckpt = _create_source_ckpt(env, tmp_path / "v43-corridor-8k", start_it=8000, start_sim_steps=10000)
        report = paired.run_resume_reload_pilot(
            env,
            src_ckpt,
            tmp_path / "pilot_out",
            _tiny_impedance_cfg(),
            {"recruitment_knee_target": 0.10, "recruitment_bi_multiplier": 2.0},
            iterations=4,
            save_every=2,
            device="cpu",
            seed=42,
        )
        assert report["passed"] is True, json.dumps(report, indent=2)
        assert report["paired_checks"]["sim_steps_delta_matched"] is True
        assert report["paired_checks"]["control_matches_source_action"] is True
        assert report["paired_checks"]["only_intended_intervention_differs"] is True
        assert set(report["arm_a_vs_b_config_diff"].keys()) == {
            "recruitment_knee_target",
            "recruitment_bi_multiplier",
        }
        assert report["action_b_vs_a_max_diff"] > 0.0
        assert report["arm_a"]["expected_saves"] == [8002, 8004]
        assert report["arm_b"]["expected_saves"] == [8002, 8004]
        assert (tmp_path / "pilot_out" / "pilot-verification.json").is_file()
    finally:
        env.close()


def test_train_multi_shoe_cli_resume_overrides_and_stage2_flags():
    """CLI captures only explicit overrides for resume_overrides (not preset defaults) and parses Stage-2 flags."""
    from muscle_supermimic.rl.supermimic.config import SuperMimicRunnerCfg
    import train_multi_shoe as tms

    # Control continuation: preset values must NOT leak into resume_overrides.
    args_a = tms.parse_args([
        "--out", "logs/subjects/F06/v44.3-control",
        "--preset", "v43_corridor",
        "--resume-checkpoint", "logs/subjects/F06/v43-corridor-8k/model_008000.pt",
        "--iterations", "1000",
        "--save-every", "250",
    ])
    cfg_a = SuperMimicRunnerCfg(resume=True)
    tms.apply_impedance_args(cfg_a, args_a)
    ov_a = tms.apply_resume_args(cfg_a, args_a)
    assert ov_a == {}
    assert cfg_a.resume_wm_warmup_iters == 0
    assert cfg_a.resume_pi_lr_mult is None
    assert cfg_a.resume_reset_pi_opt is False

    # Intervention continuation with explicit overrides & Stage-2 controls.
    args_b = tms.parse_args([
        "--out", "logs/subjects/F06/v44.3-knee10",
        "--preset", "v43_corridor",
        "--resume-checkpoint", "logs/subjects/F06/v43-corridor-8k/model_008000.pt",
        "--iterations", "1000",
        "--save-every", "250",
        "--seed", "42",
        "--recruitment-knee-target", "0.10",
        "--recruitment-bi-multiplier", "2.0",
        "--resume-wm-warmup-iters", "50",
        "--resume-pi-lr-mult", "0.3",
        "--resume-reset-pi-opt",
    ])
    cfg_b = SuperMimicRunnerCfg(resume=True)
    tms.apply_impedance_args(cfg_b, args_b)
    ov_b = tms.apply_resume_args(cfg_b, args_b)
    assert ov_b == {"recruitment_knee_target": 0.10, "recruitment_bi_multiplier": 2.0}
    assert cfg_b.seed == 42
    assert cfg_b.resume_wm_warmup_iters == 50
    assert cfg_b.resume_pi_lr_mult == pytest.approx(0.3)
    assert cfg_b.resume_reset_pi_opt is True

    # Explicit reset back to 0.0 IS captured in resume_overrides.
    args_zero = tms.parse_args([
        "--out", "logs/subjects/F06/v44.3-reset-k",
        "--resume-checkpoint", "logs/subjects/F06/v43-corridor-8k/model_008000.pt",
        "--recruitment-knee-target", "0.0",
    ])
    cfg_z = SuperMimicRunnerCfg(resume=True)
    tms.apply_impedance_args(cfg_z, args_zero)
    assert tms.apply_resume_args(cfg_z, args_zero) == {"recruitment_knee_target": 0.0}


def _write_fake_eval_dir(
    eval_dir: Path,
    *,
    fr3_p: float,
    dev3_p: float,
    mpjpe: float,
    fz_rmse: float,
    fr3_trials: dict[str, float] | None = None,
    dev3_trials: dict[str, float] | None = None,
    n_failed: int = 0,
    speed_drift_fr3: float = 0.05,
    speed_drift_dev3: float = -0.05,
    n_speed_flagged: int = 0,
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "metabolics").mkdir(parents=True, exist_ok=True)
    pct = 100.0 * (dev3_p - fr3_p) / fr3_p
    fr3_t = fr3_trials or {"2": fr3_p}
    dev3_t = dev3_trials or {"1": dev3_p + 0.05, "2": dev3_p - 0.05}
    per_clip = {}
    for tid, val in fr3_t.items():
        per_clip[f"FR3/FR3_{tid}.npz"] = {
            "shoe": "FR3",
            "umberger2010_uchida2016": {"gross_power_w_kg": val},
            "bhargava2004": {"gross_power_w_kg": val * 0.95},
        }
    for tid, val in dev3_t.items():
        per_clip[f"Dev3/Dev3_{tid}.npz"] = {
            "shoe": "Dev3",
            "umberger2010_uchida2016": {"gross_power_w_kg": val},
            "bhargava2004": {"gross_power_w_kg": val * 0.95},
        }
    metab = {
        "by_shoe": {
            "FR3": {
                "umberger2010_uchida2016": {
                    "gross_power_w_kg": fr3_p,
                    "speed_drift_pct": speed_drift_fr3,
                    "n_speed_drift_flagged": 0,
                },
            },
            "Dev3": {
                "umberger2010_uchida2016": {
                    "gross_power_w_kg": dev3_p,
                    "speed_drift_pct": speed_drift_dev3,
                    "n_speed_drift_flagged": n_speed_flagged,
                },
            },
        },
        "comparison_dev3_vs_fr3": {
            "umberger2010_uchida2016": {
                "pct_gross_power_dev3_vs_fr3": pct,
                "pct_gross_power_drift_corrected_dev3_vs_fr3": pct - 0.02,
                "pct_cot_gross_ref_speed_dev3_vs_fr3": pct,
                "pct_cot_gross_dev3_vs_fr3": pct + 0.05,
            },
            "bhargava2004": {"pct_gross_power_dev3_vs_fr3": pct + 0.03},
        },
        "per_clip": per_clip,
    }
    holdout = {
        "checkpoint": str(eval_dir / "ckpt.pt"),
        "evaluation": {
            "mpjpe_mm": mpjpe,
            "fz_rmse_n": fz_rmse,
            "norm_return": 0.82,
            "n_failed": n_failed,
            "failed": [f"clip_{i}" for i in range(n_failed)],
            "per_clip": {k: 0.82 for k in per_clip},
        },
    }
    (eval_dir / "metabolics" / "metabolics.json").write_text(json.dumps(metab), encoding="utf-8")
    (eval_dir / "holdout-metrics.json").write_text(json.dumps(holdout), encoding="utf-8")


def test_paired_commands_eval_jobs_and_trajectory_adaptation_report(tmp_path):
    """Paired command builder enforces sibling dirs; trajectory report computes exact B-A, adaptation effect, and scorecard."""
    import run_v44_3_paired as paired

    subj_logs = tmp_path / "logs" / "subjects" / "F06"
    src_ckpt = subj_logs / "v43-corridor-8k" / "model_008000.pt"
    src_ckpt.parent.mkdir(parents=True, exist_ok=True)
    src_ckpt.write_bytes(b"fake-ckpt-bytes")

    spec = paired.build_paired_commands(
        "F06",
        "knee10",
        ["--recruitment-knee-target", "0.10"],
        subject_dir=tmp_path / "data" / "subjects" / "F06",
        source_checkpoint=src_ckpt,
        iterations=1000,
        save_every=250,
        seed=42,
    )
    assert Path(spec["out_a"]) == (subj_logs / "v44.3-control").resolve()
    assert Path(spec["out_b"]) == (subj_logs / "v44.3-knee10").resolve()
    assert spec["source_checkpoint_sha256"] is not None
    assert "--recruitment-knee-target" not in spec["arm_a_argv"]
    assert "--recruitment-knee-target" in spec["arm_b_argv"]

    # Reject non-sibling directory and disallowed intervention flags.
    with pytest.raises(ValueError, match="siblings"):
        paired.build_paired_commands("F06", "x", [], source_checkpoint=src_ckpt, out_b=tmp_path / "other" / "v44.3-x")
    with pytest.raises(ValueError, match="must not override"):
        paired.build_paired_commands("F06", "x", ["--seed", "7"], source_checkpoint=src_ckpt)

    # Eval command builder: only frozen B at 8k gets intervention_eval_args.
    jobs = paired.build_eval_commands(
        "F06", src_ckpt, Path(spec["out_a"]), Path(spec["out_b"]), ["--recruitment-knee-target", "0.10"]
    )
    assert len(jobs) == 2 * 5 * 3  # 2 arms x 5 checkpoints x 3 batches
    b_frozen_jobs = [j for j in jobs if j["arm"] == "B" and j["frozen"]]
    b_adapt_jobs = [j for j in jobs if j["arm"] == "B" and not j["frozen"]]
    assert all("--recruitment-knee-target" in j["argv"] for j in b_frozen_jobs)
    assert all("--recruitment-knee-target" not in j["argv"] for j in b_adapt_jobs)
    assert all("analyze_metabolics.py" in j["analyze_cmd"] for j in jobs)

    # Populate synthetic 5-checkpoint trajectories for F06 & F11 and verify exact B - A and adaptation effect.
    arm_a = Path(spec["out_a"])
    arm_b = Path(spec["out_b"])
    for d in (arm_a, arm_b):
        d.mkdir(parents=True, exist_ok=True)
        (d / "resume-provenance.json").write_text(
            json.dumps({
                "source_checkpoint_sha256": spec["source_checkpoint_sha256"],
                "source_iteration": 8000,
                "source_sim_steps": 100000,
                "source_wall_time": 100.0,
            }),
            encoding="utf-8",
        )
        (d / "train_log.csv").write_text(
            "iteration,wall_h,sim_steps\n9000,0.5,125000\n",
            encoding="utf-8",
        )

    iters = (8000, 8250, 8500, 8750, 9000)
    # F06 synthetic held-out: A stays around +2.0%, B frozen=+1.5%, B adapted drops to +0.8% (mean over 8.5/8.75/9k).
    a_deltas = [2.0, 2.0, 2.0, 2.1, 1.9]  # A_frozen=2.0, A_after=2.0
    b_deltas = [1.5, 1.1, 0.9, 0.8, 0.7]  # B_frozen=1.5, B_after=0.8
    for it, da, db in zip(iters, a_deltas, b_deltas, strict=True):
        stem = f"model_{it:06d}"
        _write_fake_eval_dir(
            arm_a / "eval_ho" / stem,
            fr3_p=10.0,
            dev3_p=10.0 * (1 + da / 100),
            mpjpe=35.0,
            fz_rmse=200.0,
            n_failed=1 if it == 8250 else 0,
        )
        _write_fake_eval_dir(arm_b / "eval_ho" / stem, fr3_p=10.0, dev3_p=10.0 * (1 + db / 100), mpjpe=34.0, fz_rmse=205.0)
        _write_fake_eval_dir(arm_a / "eval_all" / stem, fr3_p=10.0, dev3_p=10.0 * (1 + (da + 0.1) / 100), mpjpe=35.0, fz_rmse=200.0)
        _write_fake_eval_dir(arm_b / "eval_all" / stem, fr3_p=10.0, dev3_p=10.0 * (1 + (db + 0.1) / 100), mpjpe=34.0, fz_rmse=205.0)
        # Swap batch for 2x2 counterfactual mech_pct / kin_pct
        _write_fake_eval_dir(arm_a / "eval_swap" / stem, fr3_p=10.15, dev3_p=10.05, mpjpe=35.0, fz_rmse=200.0)
        _write_fake_eval_dir(arm_b / "eval_swap" / stem, fr3_p=10.06, dev3_p=10.02, mpjpe=34.0, fz_rmse=205.0)

    rep_f06 = paired.build_paired_report("F06", arm_a, arm_b, iters=iters, last_k=3, parvo_pct=0.219)
    assert rep_f06["sim_steps_comparison"]["delta_sim_steps_matched"] is True
    assert rep_f06["sim_steps_comparison"]["arm_a"]["delta_sim_steps"] == 25000
    ho = rep_f06["splits"]["held_out"]
    assert ho["primary_matched_iterations"] == [8500, 8750, 9000]
    ep = ho["endpoints"]["power_delta_pct"]
    assert ep["A_frozen"] == pytest.approx(2.0, abs=1e-9)
    assert ep["B_frozen"] == pytest.approx(1.5, abs=1e-9)
    assert ep["A_after"] == pytest.approx(2.0, abs=1e-9)
    assert ep["B_after"] == pytest.approx(0.8, abs=1e-9)
    assert ep["final_B_minus_A"] == pytest.approx(-1.2, abs=1e-9)
    # Adaptation effect = (B_after - B_frozen) - (A_after - A_frozen) = (0.8 - 1.5) - (2.0 - 2.0) = -0.7
    assert ep["adaptation_effect"] == pytest.approx(-0.7, abs=1e-9)
    assert ho["scorecard"]["A_after"]["within_1pp"] is False
    assert ho["scorecard"]["B_after"]["within_1pp"] is True
    assert ho["trajectory"][1]["arm_a"]["failed_clips"] == ["clip_0"]
    assert rep_f06["splits"]["all_clips"]["endpoints"]["mech_pct"]["B_after"] is not None

    # Cross-runner scorecard (+/-1 pp hits, MAE, separation) across F06 & F11.
    f11_ho = paired.summarize_paired_split(
        {it: {"power_delta_pct": 3.3} for it in iters},
        {it: {"power_delta_pct": 3.5 if it == 8000 else 4.1} for it in iters},
        iters=iters,
        last_k=3,
        parvo_pct=4.383,
    )
    xscore = paired.compute_cross_runner_scorecard({"F06": ho, "F11": f11_ho})
    assert xscore["A_after"]["hits_within_1pp"] == 0
    assert xscore["B_after"]["hits_within_1pp"] == 2
    assert xscore["B_after"]["separation_pp"] == pytest.approx(4.1 - 0.8, abs=1e-6)
    assert xscore["B_after"]["mae_pp"] < xscore["A_after"]["mae_pp"]

    md = paired.format_paired_report_md(rep_f06)
    assert "## Split: `held_out`" in md and "## Split: `all_clips`" in md
    assert "Adaptation" in md


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_resume_deferred_compile_and_fresh_graph_capture(tmp_path):
    """On CUDA, resume with override keeps device LR tensors, drops stale graphs, captures fresh graphs, and reloads cleanly."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from test_mtp_physics import _write_periodic_treadmill_clip

    m_bare = get_spec(locomotion=True).compile()
    clip = tmp_path / "run_cuda.npz"
    _write_periodic_treadmill_clip(clip, 30, list(ModelInfo(m_bare).indep_names))
    env_cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    env_cfg.scene.num_envs = 4
    env_cfg.auto_reset = False
    env_cfg.commands["motion"].motion_file = str(clip)
    env_cfg.commands["motion"].bin_fix = True
    env_cfg.commands["motion"].compile = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0"))
    try:
        base_cfg = _tiny_impedance_cfg(
            wm_hidden=(64, 64),
            enc_hidden=(64, 32),
            dec_hidden=(64, 32),
            buffer_steps=32,
            warmup_steps=8,
            cuda_graph=True,
            collect_graph=False,
            fused_adam=True,
            no_sync=True,
            empty_cache=False,
            compile=False,
            amp="bf16",
            pi_opt="muon",
            wm_opt="muon",
        )
        src_dir = tmp_path / "cuda_src"
        r0 = SuperMimicRunner(env, base_cfg, log_dir=str(src_dir), device="cuda:0")
        r0.learn(num_learning_iterations=5)
        assert r0.graphs is not None and r0.graphs["wm"].graph is not None and r0.graphs["policy"].graph is not None
        r0.it = 8000
        src_ckpt = src_dir / "model_008000.pt"
        r0.save(str(src_ckpt))

        # Check compile=True is deferred until AFTER load() + overrides on CUDA.
        r_comp = SuperMimicRunner(
            env,
            {**base_cfg, "compile": True, "resume": True, "resume_overrides": {"recruitment_knee_target": 0.10}},
            log_dir=None,
            device="cuda:0",
        )
        assert r_comp._compiled is False
        r_comp.load(str(src_ckpt))
        assert r_comp._compiled is True
        assert r_comp.impedance.recruitment_knee_target == pytest.approx(0.10)

        res_dir = tmp_path / "cuda_res"
        r1 = SuperMimicRunner(
            env,
            {
                **base_cfg,
                "resume": True,
                "resume_overrides": {"recruitment_knee_target": 0.10},
                "resume_pi_lr_mult": 0.5,
                "resume_reset_pi_opt": True,
                "save_interval": 2,
            },
            log_dir=str(res_dir),
            device="cuda:0",
        )
        r1.load(str(src_ckpt))
        assert r1.graphs is None
        assert r1.impedance.recruitment_knee_target == pytest.approx(0.10)
        assert all(torch.is_tensor(g["lr"]) for g in r1.opt_pi.param_groups)
        assert float(r1.opt_pi.param_groups[0]["lr"]) == pytest.approx(r1.lr_at(8000) * 0.5, rel=1e-5)

        r1.learn(num_learning_iterations=4)
        assert r1.it == 8004
        assert r1.graphs is not None and r1.graphs["wm"].graph is not None and r1.graphs["policy"].graph is not None
        assert int(r1.nonfinite) == 0
        assert (res_dir / "model_008002.pt").is_file() and (res_dir / "model_008004.pt").is_file()
    finally:
        env.close()

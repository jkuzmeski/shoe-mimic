"""Runner pieces that need no environment."""

import torch

from muscle_supermimic.rl.supermimic.runner import ClipRowGrad


def test_clip_row_grad_bounds_each_row_over_the_group():
    a = torch.randn(3, 4, requires_grad=True)
    b = torch.randn(3, 2, 2, requires_grad=True)
    stats = []
    a1, b1 = ClipRowGrad.apply(1.0, 2.0, stats, a, b)
    torch.testing.assert_close(a1, a, rtol=0, atol=0)
    torch.testing.assert_close(b1, b, rtol=0, atol=0)
    w = torch.tensor([10.0, 0.01, 0.3])
    ((a1.sum(-1) + b1.flatten(1).sum(-1)) * w).sum().backward()
    # row i's gradient is w_i over 8 entries: scaled norm 2 * w_i * sqrt(8) -> rows 0 and 2 exceed 1, row 1 does not
    norm = 2.0 * torch.sqrt(a.grad.square().sum(-1) + b.grad.flatten(1).square().sum(-1))
    torch.testing.assert_close(norm, torch.tensor([1.0, 2 * 0.01 * 8**0.5, 1.0]))
    torch.testing.assert_close(a.grad[1], torch.full((4,), 0.01))  # unclipped row untouched
    assert len(stats) == 1 and abs(float(stats[0]) - 2 / 3) < 1e-6


def test_replay_buffer_contact_head_windows_and_mirror_perm():
    from muscle_supermimic.rl.supermimic.buffer import ReplayBuffer

    buf = ReplayBuffer(T=8, N=2, body_dim=6, num_muscles=3, num_touch=4, device="cpu", contact_target_dim=10)
    for t in range(6):
        buf.add({
            "s": torch.full((2, 6), float(t)),
            "act": torch.full((2, 3), 0.1 * t),
            "touch": torch.arange(4, dtype=torch.float32)[None].expand(2, 4) + 10.0 * t,
            "a": torch.full((2, 3), 0.2 * t),
            "s1": torch.full((2, 6), float(t + 1)),
            "touch1": torch.zeros(2, 4),
            "contact": torch.arange(10, dtype=torch.float32)[None].expand(2, 10) + 100.0 * t,
            "r": torch.zeros(2),
            "f": torch.full((2,), t, dtype=torch.long),
            "ep_step": torch.full((2,), t, dtype=torch.long),
            "done": torch.zeros(2, dtype=torch.bool),
        })
    w = buf.sample_windows(4, 3)
    assert w["contact"].shape == (4, 3, 10) and w["touch"].shape == (4, 4)
    torch.testing.assert_close(w["touch"][:, 0], (w["contact"][:, 0, 0] / 100.0) * 10.0)
    c = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0]]])
    imp = c[..., :6].view(*c.shape[:-1], 2, 3).flip(-2)
    imp = imp * imp.new_tensor([1.0, -1.0, 1.0])
    hf = c[..., 6:].view(*c.shape[:-1], 2, 2).flip(-2).flatten(-2)
    mir = torch.cat((imp.flatten(-2), hf), -1)
    torch.testing.assert_close(mir, torch.tensor([[[4.0, -5.0, 6.0, 1.0, -2.0, 3.0, 30.0, 40.0, 10.0, 20.0]]]))

    # 16D force+moment impulse targets: force (1,-1,1) and moment (-1,1,-1)
    c16 = torch.arange(1, 17, dtype=torch.float32).view(1, 1, 16)
    w_sign = c16.new_tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    imp16 = (c16[..., :12].view(1, 1, 2, 6).flip(-2) * w_sign).flatten(-2)
    hf16 = c16[..., 12:].view(1, 1, 2, 2).flip(-2).flatten(-2)
    mir16 = torch.cat((imp16, hf16), -1)
    expected16 = torch.tensor([[[7., -8., 9., -10., 11., -12., 1., -2., 3., -4., 5., -6., 15., 16., 13., 14.]]])
    torch.testing.assert_close(mir16, expected16)
    assert w["f0"].shape == (4,)


def test_multi_shoe_clip_matching_and_allocation():
    from types import SimpleNamespace
    import pytest
    from muscle_supermimic.tasks.tracking.mdp.commands import _allocate_env_shoes, _match_clip_shoes
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import ShoeContactCfg, ShoeProfileCfg, material_feature_vector

    profiles = (ShoeProfileCfg(name="FR3"), ShoeProfileCfg(name="Dev3"))
    files = ["D:/data/FR3/train/03p5s/FR3_1.npz", "D:/data/Dev3/train/09p5s/Dev3_1.npz", "D:/data/FR3/held/FR3_2.npz"]
    assert _match_clip_shoes(files, profiles) == [0, 1, 0]
    with pytest.raises(ValueError, match="matched 0"):
        _match_clip_shoes(["D:/data/Other/clip.npz"], profiles)
    assert _allocate_env_shoes(6, 2, ()) == [0, 0, 0, 1, 1, 1]
    assert _allocate_env_shoes(5, 2, (0.6, 0.4)) == [0, 0, 0, 1, 1]

    cfg = ShoeContactCfg(shoes=profiles, friction=0.8)
    resolved = cfg.profiles()
    assert len(resolved) == 2 and all(p.friction == 0.8 for p in resolved)

    mat = SimpleNamespace(
        instantaneous_shear_modulus_pa=2.7e5, hyperfoam_exponent=18.0, equilibrium_fraction=0.66,
        instantaneous_shear_modulus_2_pa=1.9e4, hyperfoam_exponent_2=-0.6, maxwell_relaxation_time_s=0.005,
        pasternak_n_per_m=565.0, shear_layer_fraction=0.1, slider_modulus_pa=1e-10, slider_yield_pa=1e-10,
        effective_poisson_ratio=0.0,
    )
    fcfg = SimpleNamespace(mu=0.8, normal_damping=0.0, bristle_shear_fraction=0.15)
    vec = material_feature_vector(mat, fcfg)
    assert len(vec) == 14 and all(isinstance(x, float) for x in vec)


def test_multi_shoe_env_and_runner_physical_neural_sim(tmp_path):
    """End-to-end 2-env passive-MTP CUDA check with FR3 (917 cols) + Dev3 (944 cols), 50/50 split & WM material prior."""
    import os
    from dataclasses import asdict
    import json
    from pathlib import Path
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Digital Shoe multi-shoe test")
    fr3_cal = Path("logs/fr3-feetfinder-plantar-pilot/angle-study/lowered/roll-and-pitch-down-6mm/summary.json")
    dev3_cal = Path("logs/dev3-feetfinder-plantar-pilot/angle-study/roll-and-pitch-down-6mm/summary.json")
    fr3_clip = Path("data/f01_scaled_impedance/2026-11-25/cal23_fr3_both/calibrated_fixed/FR3/train/03p5s/FR3_1.npz").resolve()
    dev3_clip = Path("data/f01_scaled_impedance/2026-11-25/cal23/calibrated/Dev3/train/03p5s/Dev3_1.npz").resolve()
    if not all(p.is_file() for p in (fr3_cal, dev3_cal, fr3_clip, dev3_clip)):
        pytest.skip("FR3/Dev3 calibration summaries or clips not present")

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from muscle_supermimic.assets.robots.mshuman700 import SUBJECT_SCALE_ENV, SubjectScale
    from muscle_supermimic.tasks.tracking.mdp.shoe_contact import SHOE_MATERIAL_DIM, apply_shoe_mount

    fr3 = json.loads(fr3_cal.read_text(encoding="utf-8"))
    dev3 = json.loads(dev3_cal.read_text(encoding="utf-8"))
    mix_txt = tmp_path / "mix.txt"
    mix_txt.write_text(f"{fr3_clip}\n{dev3_clip}\n", encoding="utf-8")

    task = "Mjlab-SuperMimic-Flat-MS-Human-700-Locomotion-Digital-Shoe-GRF-3D-Forward-Speed-Passive-MTP"
    prev_scale = os.environ.get(SUBJECT_SCALE_ENV)
    os.environ[SUBJECT_SCALE_ENV] = json.dumps(SubjectScale.from_dict(fr3["subject_scale"]).to_dict())
    env = None
    try:
        cfg = load_env_cfg(task)
        cmd_cfg = cfg.commands["motion"]
        cmd_cfg.motion_file = str(mix_txt)
        cmd_cfg.sampling_mode = "return"
        cmd_cfg.bin_fix = True
        cmd_cfg.compile = False
        apply_shoe_mount(cmd_cfg.shoes, {
            "shoes": [
                {**fr3["shoe_mount"], "name": "FR3"},
                {**dev3["shoe_mount"], "name": "Dev3"},
            ],
        })
        cfg.scene.num_envs = 2
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
        rl = asdict(load_rl_cfg(task))
        rl.update(
            wm_hidden=(64, 64), enc_hidden=(64, 32), dec_hidden=(64, 32), critic_hidden=(32,),
            contact_head_hidden=(32, 32), buffer_steps=24, warmup_steps=6, wm_batch=8, wm_batches=1,
            wm_window=4, pi_batch=4, horizon=2, compile=False, cuda_graph=True, collect_graph=True,
            overlap_collect=False, overlap_wm=False, empty_cache=False, log_interval=1, save_interval=100,
            fused_adam=True, no_sync=True, wm_mirror=0.0, wm_only_iters=0, wm_contact_head=True, wm_shoe_prior=True,
            wm_shoe_material=True, wm_contact_residual=True, wm_contact_drift=False,
        )
        runner = load_runner_cls(task)(env, rl, log_dir=str(tmp_path), device="cuda:0")
        cmd = runner.cmd
        sc = cmd.shoe_contact
        assert sc.num_shoes == 2
        assert cmd.env_shoe_id.tolist() == [0, 1]
        assert sc._groups[0].feet[0][1].column_count == 917
        assert sc._groups[1].feet[0][1].column_count == 944
        assert runner.wm.has_shoe_material and runner.wm.shoe_mat_props.shape == (2, 2, SHOE_MATERIAL_DIM)
        assert runner.wm.shoe_anchors.shape == (2, 2, 944, 3)

        runner.learn(num_learning_iterations=5)
        assert runner.collector.graph is not None
        assert runner.graphs["wm"].graph is not None and runner.graphs["policy"].graph is not None
        # Envs stayed on their paired shoe clips and both beds stayed finite.
        assert cmd.clip_shoe_id[cmd.motion.clip_id[cmd.f]].tolist() == [0, 1]
        assert not bool(sc.invalid.any())
        assert all(torch.isfinite(v).all() for v in runner.wm.state_dict().values())
    finally:
        if env is not None:
            env.close()
        if prev_scale is None:
            os.environ.pop(SUBJECT_SCALE_ENV, None)
        else:
            os.environ[SUBJECT_SCALE_ENV] = prev_scale

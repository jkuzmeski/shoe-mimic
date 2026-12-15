import json
from pathlib import Path

import pytest
import torch

from muscle_supermimic.rl.supermimic.human import EnergyResidual, paired_means, pair_errors, read_pre
from muscle_supermimic.rl.supermimic.networks import Critic, Policy, WorldModel


def test_labels(tmp_path):
    root = Path(__file__).resolve().parents[1] / "data/subjects"
    if not (root / "F06/experimental_metabolics.json").exists():
        pytest.skip("Local subject files unavailable")
    path = root / "F06/experimental_metabolics.json"
    a = read_pre(path, "F06")
    b = read_pre(root / "F11/experimental_metabolics.json", "F11")
    assert a == pytest.approx((13.708839, 13.678937, 0.218600), abs=1e-6)
    assert b == pytest.approx((17.118533, 16.399790, 4.382638), abs=1e-6)
    assert b[2] - a[2] == pytest.approx(4.164039)
    with pytest.raises(ValueError):
        read_pre(path, "F11")
    for key, value in (("shoe", "FR3"), ("power_peronnet_w_kg", float("nan")), ("bout", 2), ("window_min", [2, 1])):
        data = json.loads(path.read_text())
        data["sessions"]["PRE"]["bouts"][0][key] = value
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            read_pre(bad, "F06")


def test_paired_gradients_and_coverage():
    x = torch.tensor([11., 13., 13., 14., 18., 10., 12., 999.], dtype=torch.double, requires_grad=True)
    clips = torch.tensor([0, 0, 0, 1, 1, 2, 2, -1])
    bins = torch.tensor([0, 1, 1, 0, 1, 0, 1, -1])
    valid = clips >= 0
    dev = torch.tensor([True, True, False])
    pair, ok, counts = paired_means(x, clips, bins, valid, dev, 2)
    assert ok and counts.sum() == 7
    assert pair.tolist() == [14., 11.]
    target = x.new_tensor([15, 15, 0])
    loss = lambda y: sum(pair_errors(paired_means(y, clips, bins, valid, dev, 2)[0], target, ok))
    assert torch.autograd.gradcheck(loss, (x,))
    loss(x).backward()
    assert x.grad[-1] == 0 and x.grad[0] > 0 and x.grad[5] < 0
    for mask in (valid & (clips != 2), valid & (x != 11)):
        pair, ok, _ = paired_means(x, clips, bins, mask, dev, 2)
        assert not ok and sum(pair_errors(pair, target, ok)) == 0


def test_network_context():
    pi = Policy(3, 2, 4, (8,), (8,), human_target=(15., 16., -6.25))
    ctx = pi.context()
    assert ctx.shape == (7,)
    critic = Critic(3, (8,), human=True)
    obs = torch.ones(5, 3)
    goal = torch.ones(5, 2)
    assert not torch.equal(critic(obs, ctx), critic(obs, -ctx))
    pi(obs, goal).sum().backward()
    assert pi.human_code.grad.abs().sum() > 0
    wm = WorldModel(3, 4, 2, hidden=(8,), human=True)
    state = (obs, torch.eye(3).expand(5, 3, 3), obs, obs, obs, obs)
    act = torch.ones(5, 4)
    a = wm.step(state, act, act, context=ctx)[1]
    # The scratch WM output projection starts exactly zero. Fit it once first.
    torch.nn.functional.mse_loss(a, torch.ones_like(a)).backward()
    torch.optim.SGD(wm.parameters(), lr=0.1).step()
    a = wm.step(state, act, act, context=ctx)[1]
    b = wm.step(state, act, act, context=-ctx)[1]
    assert not torch.equal(a, b)


def test_live_allocator_and_power():
    from test_impedance import _build_locomotion_mapper_context, _stance_state
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    model, kin, geo, _, met, passive, _, names = _build_locomotion_mapper_context()
    state = _stance_state(kin, names)
    mapper = ImpedanceMuscleMapper(model, kin, geo, state[4], 0.01, "cpu", ref_qd=state[5], passive_joints=passive)
    assert torch.linalg.matrix_rank(mapper.human_map) == 4
    for side in ("l", "r"):
        assert mapper.human_map[names.index("gasmed_" + side)].tolist() == [1, -1, 0, -1]
    assert (mapper.energy_groups.sum(1) == 1).all() and (mapper.energy_groups.sum(0) > 0).all()
    z = torch.zeros(4, requires_grad=True)
    theta = torch.full((1, 3 * mapper.nq), 0.1)
    f = torch.zeros(1, dtype=torch.long)
    excitation = mapper(state, f, theta, human_code=z)
    torch.testing.assert_close(excitation, mapper(state, f, theta), rtol=0, atol=0)
    excitation.square().sum().backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    length, velocity, _ = geo.length_moment_arms(state[4], state[5])
    cap, _ = mapper.hill_gains(length, velocity, state[6])
    args = length, velocity, cap, excitation.detach(), excitation.detach()
    power, features = met.net_power_w_kg(*args, energy_groups=mapper.energy_groups)
    torch.testing.assert_close(power, met.net_power_w_kg(*args))
    torch.testing.assert_close(power, features[:, -8:].sum(-1))
    head = EnergyResidual()
    assert head(features, z).item() == 0
    with torch.no_grad():
        head.net[-1].weight.fill_(0.1)
    assert head(torch.zeros_like(features), z).item() == 0
    head.requires_grad_(False)
    features.requires_grad_(True)
    before = z.grad.clone()
    head(features, z).sum().backward()
    assert features.grad.norm() > 0
    torch.testing.assert_close(before, z.grad)


def test_phase_and_masked_replay():
    from types import SimpleNamespace
    from muscle_supermimic.rl.supermimic.human import reference_phase, power_consistency

    fz = torch.tensor([0.] * 5 + [200.] * 3 + [0.] * 5 + [200.] * 3)
    motion = SimpleNamespace(
        files=["Dev3/one", "FR3/two"], clip_start=torch.tensor([0, 16]), clip_end=torch.tensor([15, 31]),
        clip_id=torch.arange(2).repeat_interleave(16), grf_z_n=fz.repeat(2)[:, None],
    )
    phase, dev = reference_phase(motion, 4)
    assert dev.tolist() == [True, False]
    assert phase[:16].tolist() == [-1] * 5 + [0, 0, 1, 1, 2, 2, 3, 3] + [-1] * 3
    assert torch.equal(phase[:16], phase[16:])
    imag = torch.tensor([[2., 1., 12.], [3., 4., 5.]], requires_grad=True)
    replay = torch.zeros_like(imag, requires_grad=True)
    loss = power_consistency(imag, replay, torch.tensor([[True, True, False], [False, False, False]]))
    assert loss.item() == pytest.approx(2.275)
    loss.backward()
    assert replay.grad is None
    assert imag.grad[0, 2] == 0 and imag.grad[1].norm() == 0


def test_joint_scratch_update_and_reload(tmp_path):
    """Two synthetic clips exercise training and deployment without a physical shoe asset."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700.mshuman700_cfg import get_spec
    from muscle_supermimic.rl.supermimic.runner import SuperMimicRunner
    from muscle_supermimic.tasks.tracking.config.mshuman700.env_cfgs import mshuman700_flat_tracking_env_cfg
    from test_mtp_physics import _write_periodic_treadmill_clip
    from test_v44_3_resume import _tiny_impedance_cfg

    torch.manual_seed(42)
    names = list(ModelInfo(get_spec(locomotion=True).compile()).indep_names)
    clips = []
    for shoe in ("Dev3", "FR3"):
        clip = tmp_path / shoe / "test.npz"
        clip.parent.mkdir()
        _write_periodic_treadmill_clip(clip, 90, names)
        clips.append(str(clip))
    manifest = tmp_path / "clips.txt"
    manifest.write_text("\n".join(clips))
    cfg = mshuman700_flat_tracking_env_cfg(locomotion=True, digital_shoes=False, passive_mtp=False, muscle_obs=False)
    cfg.scene.num_envs = 16
    cfg.auto_reset = False
    cfg.commands["motion"].motion_file = str(manifest)
    cfg.commands["motion"].compile = False
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    try:
        training = _tiny_impedance_cfg(human_target=(15.6, 15., 4.), human_mode="joint", human_audit=True, human_phase_bins=2, pi_batch=32)
        runner = SuperMimicRunner(env, training, log_dir=str(tmp_path), device="cpu")
        runner.motion.grf_z_n = ((torch.arange(180) % 15 >= 5).float() * 300)[:, None].expand(-1, 2)
        runner.learn(2)
        assert runner.human_stats["paired_valid"] and runner.human_stats["C_R_valid"]
        assert runner.pi.human_code.norm() > 0
        assert runner.energy_head.net[-1].weight.norm() > 0
        assert torch.isfinite(runner.human_stats["wm_I_vs_R"])
        checkpoint = str(tmp_path / "joint.pt")
        runner.save(checkpoint)
        restored = SuperMimicRunner(env, _tiny_impedance_cfg(), log_dir=str(tmp_path), device="cpu")
        restored.load(checkpoint, load_cfg={"actor": True})
        torch.testing.assert_close(restored.deployed.context(), runner.deployed.context())
        torch.testing.assert_close(restored.energy_head.state_dict(), runner.energy_head.state_dict())
    finally:
        env.close()


def test_stateful_compliant_tendon_power_parity_and_gradients():
    from test_impedance import _build_locomotion_mapper_context, _stance_state
    from muscle_supermimic.tasks.tracking.mdp.impedance import ImpedanceMuscleMapper

    model, kin, geo, _, met, passive, _, names = _build_locomotion_mapper_context()
    state = _stance_state(kin, names)
    mapper = ImpedanceMuscleMapper(model, kin, geo, state[4], 0.01, "cpu", ref_qd=state[5], passive_joints=passive)
    L0, _, _ = geo.length_moment_arms(state[4], state[5])

    H, B, M = 6, 2, L0.shape[-1]
    base_L = L0.expand(B, M)
    # Eccentric lengthening then concentric shortening trajectory across H+1 frames.
    deltas = torch.linspace(-0.008, 0.008, H + 1).sin()[:, None, None] * 0.006
    L_seq = (base_L.unsqueeze(0) + deltas).detach().clone().requires_grad_(True)
    a_vals = torch.linspace(0.25, 0.65, H + 1)[:, None, None].expand(H + 1, B, M)
    a_seq = a_vals.clone().requires_grad_(True)
    exc_seq = torch.linspace(0.45, 0.20, H)[:, None, None].expand(H, B, M).clone().requires_grad_(True)
    lm_0 = met.init_fiber_length(L_seq[0].detach()).clone().requires_grad_(True)

    # 1. rollout_compliant_tendon_power matches step-by-step net_power_from_tendon_step (both time_dim=0 and 1).
    net_roll, feat_roll, lm_last = met.rollout_compliant_tendon_power(
        L_seq, a_seq, exc_seq, lm_0, dt=0.01, time_dim=0, energy_groups=mapper.energy_groups
    )
    assert net_roll.shape == (H, B) and feat_roll.shape == (H, B, 40) and lm_last.shape == (B, M)
    assert torch.isfinite(net_roll).all() and torch.isfinite(feat_roll).all()
    torch.testing.assert_close(net_roll, feat_roll[..., -8:].sum(-1))

    lm_step = lm_0.detach()
    step_nets, step_feats = [], []
    with torch.no_grad():
        for t in range(H):
            n_t, f_t, lm_step = met.net_power_from_tendon_step(
                L_seq[t].detach(), L_seq[t + 1].detach(),
                a_seq[t].detach(), a_seq[t + 1].detach(),
                exc_seq[t].detach(), lm_step,
                dt=0.01, energy_groups=mapper.energy_groups,
            )
            step_nets.append(n_t)
            step_feats.append(f_t)
    torch.testing.assert_close(net_roll.detach(), torch.stack(step_nets, dim=0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(feat_roll.detach(), torch.stack(step_feats, dim=0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lm_last.detach(), lm_step, atol=1e-6, rtol=1e-6)

    net_td1, lm_td1 = met.rollout_compliant_tendon_power(
        L_seq.detach().transpose(0, 1), a_seq.detach().transpose(0, 1), exc_seq.detach().transpose(0, 1),
        lm_0.detach(), dt=0.01, time_dim=1,
    )
    torch.testing.assert_close(net_td1.transpose(0, 1), net_roll.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lm_td1, lm_last.detach(), atol=1e-6, rtol=1e-6)

    # 2. Smooth finite non-zero autograd gradients across L_seq, a_seq, exc_seq, and lm_0.
    net_roll.sum().backward()
    for name, tensor in (("L_seq", L_seq), ("a_seq", a_seq), ("exc_seq", exc_seq), ("lm_0", lm_0)):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), f"Bad grad on {name}"
        assert tensor.grad.abs().sum() > 0, f"Zero grad on {name}"

    # 3. Plantarflexor eps0 override updates stateful power and restores bit-exact baseline on None.
    with torch.no_grad():
        base_net, _ = met.rollout_compliant_tendon_power(L_seq.detach(), a_seq.detach(), exc_seq.detach(), lm_0.detach())
        met.set_plantarflexor_strain_at_fmax(0.02)
        stiff_net, _ = met.rollout_compliant_tendon_power(L_seq.detach(), a_seq.detach(), exc_seq.detach(), lm_0.detach())
        assert not torch.allclose(stiff_net, base_net)
        met.set_plantarflexor_strain_at_fmax(None)
        restored_net, _ = met.rollout_compliant_tendon_power(L_seq.detach(), a_seq.detach(), exc_seq.detach(), lm_0.detach())
        torch.testing.assert_close(restored_net, base_net, atol=0.0, rtol=0.0)


def test_v45_2b_rollout_r_minus_s_gate():
    """Stateful TorchMetabolicCost matches offline S within <=0.25 W/kg per shoe & <=0.25 pp Delta on F06 & F11."""
    import sys
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    run_dirs = {s: root / f"logs/subjects/{s}/v45-2b/extended-joint-a0023-s42/eval_train_2000" for s in ("F06", "F11")}
    if not all((d / "holdout-rollout.npz").is_file() and (d / "metabolics/metabolics.json").is_file() for d in run_dirs.values()):
        pytest.skip("Local v45-2b eval_train_2000 rollouts unavailable")

    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analyze_metabolics as am
    from muscle_supermimic.assets.robots.model_info import ModelInfo
    from muscle_supermimic.assets.robots.mshuman700 import get_mshuman700_cfg
    from muscle_supermimic.tasks.tracking.mdp.metabolics import (
        BASAL_COEFF_W_KG,
        TorchMetabolicCost,
        extract_muscle_params,
        infer_excitation,
    )
    from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry

    for subj, eval_dir in run_dirs.items():
        npz_path = eval_dir / "holdout-rollout.npz"
        rep = json.loads((eval_dir / "metabolics/metabolics.json").read_text(encoding="utf-8"))
        scale = am._load_subject_scale(npz_path, None)
        model = get_mshuman700_cfg(
            locomotion=True, digital_shoes=True, passive_mtp=True, subject_scale=scale
        ).spec_fn().compile()
        info = ModelInfo(model)
        geo = MuscleGeometry(model, "cpu")
        tc = TorchMetabolicCost(model, "cpu", body_mass_kg=scale.mass_kg)
        params = extract_muscle_params(model, body_mass_kg=scale.mass_kg)
        q_idx = np.asarray(model.jnt_qposadr[info.indep_ids], dtype=np.int64)

        with np.load(npz_path, allow_pickle=False) as arch:
            names = [str(n) for n in arch["names"]]
            qpos = arch["qpos"]
            act_all = arch["act"]
            alive_all = arch["alive"]
            dt = 1.0 / float(arch["fps"])

        surv = [(ci, cname) for ci, cname in enumerate(names) if cname in rep["per_clip"]]
        t_lens = [int(alive_all[:, ci].sum()) for ci, _ in surv]
        t_max = max(t_lens)
        C, M = len(surv), model.nu
        L_pad = torch.zeros((t_max, C, M), dtype=torch.float32)
        a_pad = torch.zeros((t_max, C, M), dtype=torch.float32)
        u_pad = torch.zeros((t_max - 1, C, M), dtype=torch.float32)
        with torch.no_grad():
            for idx_c, ((ci, _), t_valid) in enumerate(zip(surv, t_lens, strict=True)):
                q_ind = torch.as_tensor(qpos[:t_valid, ci][:, q_idx], dtype=torch.float32)
                L_c, _ = geo.length_velocity(q_ind, torch.zeros_like(q_ind))
                act_np = act_all[:t_valid, ci].astype(np.float64)
                u_inf = infer_excitation(act_np, dt, params.tau_act, params.tau_deact)
                L_pad[:t_valid, idx_c] = L_c
                L_pad[t_valid:, idx_c] = L_c[-1]
                a_pad[:t_valid, idx_c] = torch.as_tensor(act_np, dtype=torch.float32)
                a_pad[t_valid:, idx_c] = a_pad[t_valid - 1, idx_c]
                u_pad[: t_valid - 1, idx_c] = torch.as_tensor(u_inf[1:], dtype=torch.float32)
                if t_valid < t_max:
                    u_pad[t_valid - 1 :, idx_c] = u_pad[t_valid - 2, idx_c]
            lm0 = tc.init_fiber_length(L_pad[0])
            net_seq, _ = tc.rollout_compliant_tendon_power(L_pad, a_pad, u_pad, lm0, dt=dt, time_dim=0)
            gross = net_seq + BASAL_COEFF_W_KG

        by_r: dict[str, list[float]] = {"FR3": [], "Dev3": []}
        for idx_c, (_, cname) in enumerate(surv):
            c_rep = rep["per_clip"][cname]
            s_idx, e_idx = c_rep["umberger2010_uchida2016"]["window_frames"]
            r_win = float(gross[max(s_idx - 1, 0) : e_idx - 1, idx_c].mean().item())
            by_r[c_rep["shoe"]].append(r_win)

        s_hp = rep["human_power"]["S"]
        r_fr, r_dv = float(np.mean(by_r["FR3"])), float(np.mean(by_r["Dev3"]))
        r_delta = 100.0 * (r_dv - r_fr) / r_fr
        assert abs(r_fr - s_hp["FR3"]) <= 0.25, f"{subj} FR3 |R-S|={r_fr - s_hp['FR3']:+.3f} > 0.25"
        assert abs(r_dv - s_hp["Dev3"]) <= 0.25, f"{subj} Dev3 |R-S|={r_dv - s_hp['Dev3']:+.3f} > 0.25"
        assert abs(r_delta - s_hp["delta_pct"]) <= 0.25, f"{subj} |dDelta|={r_delta - s_hp['delta_pct']:+.3f}pp > 0.25"

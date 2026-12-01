"""Batched checkpoint evaluation (``ms-eval --batch K``): K policies at once in one env of K x C worlds.

World k C + j plays clip j with policy k. The same policy in two groups gives the same rollout, and each group's result
is its own policy's. Needs ``data/myofullbody/walk.npz``.
"""

import copy
import os

import pytest
import torch

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TASK, CLIP = "Mjlab-SuperMimic-Flat-MyoFullBody-No-Muscle-Obs", os.path.join(DATA, "myofullbody", "walk.npz")


def test_batched_evaluation_keeps_each_policy_to_its_own_worlds():
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build, evaluate_many

    if not os.path.exists(CLIP):
        pytest.skip(f"no test clip at {CLIP}")
    torch.manual_seed(0)
    env, runner = build(TASK, CLIP, "cpu", copies=3)
    assert env.unwrapped.num_envs == 3 * len(runner.cmd.motion.names)
    p0 = copy.deepcopy(runner.deployed).eval()
    p1 = copy.deepcopy(p0)
    with torch.no_grad():
        for w in p1.parameters():
            if w.dim() == 2:
                w.add_(0.3 * torch.randn_like(w) * w.std())
    r0, r1, r2 = evaluate_many(env, runner, [p0, p1, p0])
    # the same policy, the same rollout up to float rounding (the worlds share MuJoCo-Warp's contact pools, so what the
    # other groups do moves the last bits: 1e-8 here, ~1e-3 of a clip's return over a long closed-loop rollout); another
    # policy in the middle group (an untrained policy fails within a few steps either way: compare unrounded returns)
    assert abs(r0["norm_return"] - r2["norm_return"]) < 1e-5 and r0["n_failed"] == r2["n_failed"]
    assert r0["norm_return"] != r1["norm_return"]
    # fewer policies than copies: the spare worlds follow the last policy and are left out of the results
    (only,) = evaluate_many(env, runner, [p1])
    assert abs(only["norm_return"] - r1["norm_return"]) < 1e-3


def test_frame_helpers_of_the_error_metrics():
    """The rotation angle, the heading frame and the root-frame offsets the MPJPE variants use."""
    from muscle_supermimic.tasks.tracking.scripts.evaluate import _angle, _in_frame, _yaw

    def rz(a):
        c, s = torch.cos(torch.tensor(a)), torch.sin(torch.tensor(a))
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def rx(a):
        c, s = torch.cos(torch.tensor(a)), torch.sin(torch.tensor(a))
        return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    assert abs(_angle(torch.eye(3), rz(0.3)).item() - 0.3) < 1e-6 and abs(_angle(rx(2.0), rx(-1.0)).item() - 3.0) < 1e-5 and abs(_angle(rx(2.0), rx(-2.0)).item() - (2 * torch.pi - 4.0)) < 1e-5
    assert _angle(rz(1e-4), rz(1e-4)).item() == 0.0
    # the heading frame keeps only the yaw: a tilt about the x axis leaves it, a turn about z moves it
    assert torch.allclose(_yaw(rz(0.7) @ rx(0.4)), rz(0.7), atol=1e-6)
    # offsets in the root's frame do not change when the whole body turns and moves in the world
    torch.manual_seed(0)
    P, R = torch.randn(5, 3), rz(0.5) @ rx(0.2)
    G, t = rz(1.1) @ rx(-0.3), torch.tensor([1.0, -2.0, 0.5])
    assert torch.allclose(_in_frame(R, P), _in_frame(G @ R, P @ G.T + t), atol=1e-5)
    assert torch.allclose(_in_frame(_yaw(R), P), _in_frame(_yaw(rz(1.1) @ R), P @ rz(1.1).T + t), atol=1e-5)


def test_grf_step_errors_and_metrics_handle_masks_and_pooling():
    """GRF evaluation masks unmeasured foot-frames, excludes done worlds, and pools per-sample vs per-clip."""
    import math
    from types import SimpleNamespace
    from muscle_supermimic.tasks.tracking.scripts.evaluate import _grf_metrics, _grf_step_errors

    motion = SimpleNamespace(
        grf_z_n=torch.tensor([[800.0, 0.0], [1000.0, 600.0]]),
        grf_z_valid=torch.tensor([[True, False], [True, True]]),
        grf_xy_n=torch.tensor([[[10.0, -5.0], [99.0, 99.0]], [[-20.0, 10.0], [30.0, -10.0]]]),
    )
    forces = torch.tensor([[[13.0, -5.0, 810.0], [50.0, 50.0, 1200.0]], [[-20.0, 14.0, 980.0], [26.0, -10.0, 620.0]]])
    cmd = SimpleNamespace(
        motion=motion,
        f=torch.tensor([0, 1]),
        shoe_contact=SimpleNamespace(step_force_xyz=lambda: forces),
    )
    g = _grf_step_errors(cmd)
    # World 0: valid right only (err +10 N -> sq=100, fx err +3 -> sq=9, fy 0); left unmeasured (1200 N still counts in peak_fz).
    assert float(g["n_grf"][0]) == 1.0
    assert float(g["fz_sq"][0]) == pytest.approx(100.0)
    assert float(g["fx_sq"][0]) == pytest.approx(9.0)
    assert float(g["peak_fz"][0]) == pytest.approx(1200.0)
    # World 1: both valid (fz err -20 and +20 -> sq=800, pred_sum=1600, ref_sum=1600, fx_sq=16, fy_sq=16).
    assert float(g["n_grf"][1]) == 2.0
    assert float(g["fz_sq"][1]) == pytest.approx(800.0)
    out = _grf_metrics(g, ["clip_a", "clip_b"])
    assert out["fz_rmse_n"] == pytest.approx(math.sqrt(900.0 / 3.0))
    assert out["fz_rmse_n_clip"] == pytest.approx(0.5 * (10.0 + math.sqrt(400.0)))
    assert out["fz_mean_err_n"] == pytest.approx(10.0 / 3.0)
    assert out["peak_fz_n"] == pytest.approx(1200.0)
    assert out["fx_rmse_n"] == pytest.approx(math.sqrt(25.0 / 3.0))
    assert out["fy_rmse_n"] == pytest.approx(math.sqrt(16.0 / 3.0))

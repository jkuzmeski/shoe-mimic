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

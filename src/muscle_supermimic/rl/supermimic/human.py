"""Paired PRE supervision for a single runner. Shoe order is always Dev3, FR3."""

import json
import math
from pathlib import Path

import torch
from torch import nn


def read_pre(path: Path, subject: str) -> tuple[float, float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("subject") != subject:
        raise ValueError(f"Expected {subject}, got {data.get('subject')}")
    bouts = data.get("sessions", {}).get("PRE", {}).get("bouts", [])
    if len(bouts) != 4 or len({b["bout"] for b in bouts}) != 4:
        raise ValueError("Expected four unique PRE bouts")
    power = {"Dev3": [], "FR3": []}
    for b in bouts:
        start, end = b["window_min"]
        value = b["power_peronnet_w_kg"]
        if not (0 <= start < end and math.isfinite(end) and value > 0 and math.isfinite(value)):
            raise ValueError(f"Invalid PRE window or power in bout {b['bout']}")
        if b["shoe"] not in power or b["n_breaths"] <= 0:
            raise ValueError(f"Invalid shoe or breath count in bout {b['bout']}")
        power[b["shoe"]].append(value)
    if any(len(values) != 2 for values in power.values()):
        raise ValueError("Expected two PRE bouts per shoe")
    dev, fr = (sum(values) / 2 for values in power.values())
    return dev, fr, 100 * (dev - fr) / fr


def paired_means(power, clip, phase, valid, dev_clip, bins: int):
    """Reduce equal phase bins per clip then equal clips per shoe. Return coverage gate."""
    n = dev_clip.numel()
    active = valid & (clip >= 0) & (clip < n) & (phase >= 0) & (phase < bins)
    idx = torch.where(active, clip * bins + phase, 0).flatten().long()
    zeros = power.new_zeros(n * bins)
    counts = zeros.scatter_add(0, idx, active.flatten().to(power.dtype))
    totals = zeros.scatter_add(0, idx, torch.where(active, power, 0).flatten())
    means = (totals / counts.clamp_min(1)).reshape(n, bins).mean(1)
    weights = torch.stack((dev_clip, ~dev_clip)).to(power.dtype)
    sizes = weights.sum(1)
    pair = (weights * means).sum(1) / sizes.clamp_min(1)
    ok = (counts > 0).all() & (sizes > 0).all() & torch.isfinite(pair).all() & (pair > 0).all()
    return pair, ok, counts.reshape(n, bins)


def pair_errors(pair, target, ok):
    """Squared W/kg and percentage-point errors. A skipped batch contributes neither."""
    dev, fr = torch.where(ok, pair, target[:2]).unbind()
    delta = 100 * (dev - fr) / fr
    absolute = ((dev - target[0]).square() + (fr - target[1]).square()) / 2
    return absolute, torch.where(ok, (delta - target[2]).square(), 0)


class EnergyResidual(nn.Module):
    """Bilateral muscle features and a runner code, with zero correction at rest."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(44, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, code):
        z = code.detach()
        rest = self.net(torch.cat((z.new_zeros(40), z)))
        active = self.net(torch.cat((features, z.expand(*features.shape[:-1], 4)), -1))
        return 5 * torch.tanh((active - rest).squeeze(-1) / 5)


def reference_phase(motion, bins):
    """Right-foot strikes in each clip, leaving partial strides unassigned."""
    if motion.grf_z_n is None or bins < 1:
        raise ValueError("Paired training requires vertical GRF and positive phase bin count")
    phase = torch.full_like(motion.clip_id, -1)
    dev = []
    for path, start, end in zip(motion.files, motion.clip_start.tolist(), motion.clip_end.tolist(), strict=True):
        shoes = set(Path(path).parts) & {"Dev3", "FR3"}
        if len(shoes) != 1:
            raise ValueError(f"Unclear shoe in {path}")
        dev.append("Dev3" in shoes)
        contact = motion.grf_z_n[start:end + 1, 0] > 50
        windows = contact.unfold(0, 6, 1)
        strikes = torch.where(windows[:, -1] & ~windows[:, :-1].any(1))[0] + 5 + start
        if len(strikes) < 2:
            raise ValueError(f"No complete right stride in {path}")
        f = torch.arange(start, end + 1, device=phase.device)
        j = torch.searchsorted(strikes, f, right=True)
        valid = (j > 0) & (j < len(strikes))
        j = j[valid]
        phase[f[valid]] = (f[valid] - strikes[j - 1]) * bins // (strikes[j] - strikes[j - 1])
    if all(dev) or not any(dev):
        raise ValueError("Paired training requires both shoes")
    return phase, torch.tensor(dev, device=phase.device)


def power_consistency(imagined, replay, mask):
    """Frame and window losses with no targets across resets or invalid rows."""
    err = torch.where(mask, imagined - replay.detach(), 0)
    n = mask.sum(-1)
    frame = (err / 5).square().sum() / n.sum().clamp_min(1)
    window = (err.sum(-1) / n.clamp_min(1)).square().sum() / (n > 0).sum().clamp_min(1)
    return 0.25 * frame + window

"""Nigg's Habitual Motion Path (HMP): phase-averaged cyclic joint template and corridor."""

from __future__ import annotations

import math

import numpy as np
import torch

from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib

LOWER_LIMB_PREFIXES = ("hip_", "knee_", "ankle_", "subtalar_")


def _detect_cycle_peaks(signal: np.ndarray, dt: float, min_period_s: float = 0.4) -> np.ndarray:
    """Return indices of stride-cycle local maxima in a 1D periodic joint signal."""
    n = len(signal)
    if n < 5:
        return np.array([], dtype=np.int64)
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    smooth = np.convolve(np.pad(signal, 2, mode="edge"), kernel, mode="valid")
    lo, hi = float(smooth.min()), float(smooth.max())
    if hi - lo < 1e-4:
        return np.array([], dtype=np.int64)
    mid = lo + 0.5 * (hi - lo)
    min_dist = max(2, int(round(min_period_s / dt)))
    candidates = [
        i for i in range(1, n - 1)
        if smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] >= mid
    ]
    if not candidates:
        return np.array([], dtype=np.int64)
    selected: list[int] = []
    for idx in sorted(candidates, key=lambda i: smooth[i], reverse=True):
        if all(abs(idx - s) >= min_dist for s in selected):
            selected.append(idx)
    selected.sort()
    return np.array(selected, dtype=np.int64)


def _clip_phase(q_clip: np.ndarray, dt: float, phase_joint_idx: int) -> tuple[np.ndarray, float]:
    """Assign cyclic gait phase in [0, 1) to every frame of a single clip, plus nominal stride frequency [Hz]."""
    T = q_clip.shape[0]
    if T <= 1:
        return np.zeros(T, dtype=np.float32), 1.0
    peaks = _detect_cycle_peaks(q_clip[:, phase_joint_idx], dt)
    if len(peaks) < 2:
        period_s = max((T - 1) * dt, dt)
        phase = (np.arange(T, dtype=np.float64) * dt / period_s) % 1.0
        return phase.astype(np.float32), float(1.0 / period_s)

    diffs = np.diff(peaks).astype(np.float64)
    valid_diffs = diffs[(diffs * dt >= 0.4) & (diffs * dt <= 1.8)]
    med_steps = float(np.median(valid_diffs if len(valid_diffs) else diffs))
    period_s = max(med_steps * dt, dt)
    phase = np.empty(T, dtype=np.float64)
    for k in range(len(peaks) - 1):
        a, b = int(peaks[k]), int(peaks[k + 1])
        phase[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False)
    p0 = int(peaks[0])
    if p0 > 0:
        phase[:p0] = ((np.arange(p0, dtype=np.float64) - p0) / med_steps) % 1.0
    p_last = int(peaks[-1])
    phase[p_last:] = ((np.arange(p_last, T, dtype=np.float64) - p_last) / med_steps) % 1.0
    return phase.astype(np.float32), float(1.0 / period_s)


class HabitualMotionPath:
    """Subject-specific cyclic Habitual Motion Path (mean, velocity, corridor std) extracted from reference clips.

    Stores phase-binned templates on the target device for O(1), CUDA-graph-safe linear circular lookup.
    """

    def __init__(
        self,
        frame_phase: torch.Tensor,
        q_mean: torch.Tensor,
        qd_mean: torch.Tensor,
        q_std: torch.Tensor,
        stride_freq_hz: float,
        mean_pelvis_height: float,
        lower_limb_mask: torch.Tensor,
    ):
        self.frame_phase = frame_phase  # (N_frames,) in [0, 1)
        self.q_mean = q_mean  # (K, n_indep)
        self.qd_mean = qd_mean  # (K, n_indep)
        self.q_std = q_std  # (K, n_indep)
        self.num_bins = int(q_mean.shape[0])
        self.stride_freq_hz = float(stride_freq_hz)
        self.mean_pelvis_height = float(mean_pelvis_height)
        self.lower_limb_mask = lower_limb_mask  # (n_indep,) bool

    @classmethod
    def from_motion(
        cls,
        kin: SkeletonKinematics,
        motion: MotionLib,
        *,
        num_bins: int = 100,
        min_std_rad: float = 0.02,
    ) -> HabitualMotionPath:
        """Build a cyclic Habitual Motion Path from all clips in ``motion``."""
        device = motion.q.device
        q_np = motion.q.detach().cpu().numpy().astype(np.float64)
        qd_np = motion.qd.detach().cpu().numpy().astype(np.float64)
        names = list(kin.info.indep_names)
        if "hip_flexion_r" in names:
            phase_joint = names.index("hip_flexion_r")
        elif "knee_angle_r" in names:
            phase_joint = names.index("knee_angle_r")
        else:
            phase_joint = int(np.argmax(q_np.var(axis=0))) if q_np.shape[1] > 0 else 0

        starts = motion.clip_start.detach().cpu().numpy()
        lens = motion.clip_len.detach().cpu().numpy()
        total_frames = q_np.shape[0]
        frame_phase = np.zeros(total_frames, dtype=np.float32)
        freqs: list[float] = []
        for s, length in zip(starts, lens):
            s_i, l_i = int(s), int(length)
            ph, freq = _clip_phase(q_np[s_i : s_i + l_i], motion.dt, phase_joint)
            frame_phase[s_i : s_i + l_i] = ph
            freqs.append(freq)

        bin_idx = np.floor(frame_phase * num_bins).astype(np.int64) % num_bins
        nq = q_np.shape[1]
        q_mean = np.zeros((num_bins, nq), dtype=np.float64)
        qd_mean = np.zeros((num_bins, nq), dtype=np.float64)
        q_std = np.full((num_bins, nq), min_std_rad, dtype=np.float64)
        counts = np.zeros(num_bins, dtype=np.int64)

        for b in range(num_bins):
            mask = bin_idx == b
            c = int(mask.sum())
            counts[b] = c
            if c > 0:
                q_mean[b] = q_np[mask].mean(axis=0)
                qd_mean[b] = qd_np[mask].mean(axis=0)
                q_std[b] = np.maximum(q_np[mask].std(axis=0), min_std_rad) if c > 1 else min_std_rad

        populated = np.flatnonzero(counts > 0)
        if len(populated) == 0:
            q_mean[:] = q_np.mean(axis=0) if total_frames > 0 else 0.0
            qd_mean[:] = qd_np.mean(axis=0) if total_frames > 0 else 0.0
        elif len(populated) < num_bins:
            x_ext = np.concatenate((populated - num_bins, populated, populated + num_bins))
            all_b = np.arange(num_bins)
            for j in range(nq):
                q_mean[:, j] = np.interp(all_b, x_ext, np.tile(q_mean[populated, j], 3))
                qd_mean[:, j] = np.interp(all_b, x_ext, np.tile(qd_mean[populated, j], 3))
                q_std[:, j] = np.interp(all_b, x_ext, np.tile(q_std[populated, j], 3))

        mean_pelvis_h = float(motion.root_p[:, 2].mean().item()) if total_frames > 0 else 0.95
        lower_mask = torch.tensor(
            [any(n.startswith(p) for p in LOWER_LIMB_PREFIXES) for n in names],
            dtype=torch.bool,
            device=device,
        )
        return cls(
            frame_phase=torch.as_tensor(frame_phase, dtype=torch.float32, device=device),
            q_mean=torch.as_tensor(q_mean, dtype=torch.float32, device=device),
            qd_mean=torch.as_tensor(qd_mean, dtype=torch.float32, device=device),
            q_std=torch.as_tensor(q_std, dtype=torch.float32, device=device),
            stride_freq_hz=float(np.median(freqs)) if freqs else 1.4,
            mean_pelvis_height=mean_pelvis_h,
            lower_limb_mask=lower_mask,
        )

    def sample(self, phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Circularly interpolate ``(q_mean, qd_mean, q_std)`` at ``phase in [0, 1)``."""
        x = torch.remainder(phase, 1.0) * self.num_bins
        i0 = torch.floor(x).long() % self.num_bins
        i1 = (i0 + 1) % self.num_bins
        w = (x - torch.floor(x)).unsqueeze(-1)
        q = self.q_mean[i0] + w * (self.q_mean[i1] - self.q_mean[i0])
        qd = self.qd_mean[i0] + w * (self.qd_mean[i1] - self.qd_mean[i0])
        std = self.q_std[i0] + w * (self.q_std[i1] - self.q_std[i0])
        return q, qd, std

    def sample_at_frame(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Look up ``(q_mean, qd_mean, q_std)`` for reference frame indices ``f``."""
        return self.sample(self.frame_phase[f])

    def phase_sin_cos(self, f: torch.Tensor) -> torch.Tensor:
        """Return ``[sin(2*pi*phi), cos(2*pi*phi)]`` for frame indices ``f``."""
        ang = (2.0 * math.pi) * self.frame_phase[f]
        return torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)

    def corridor_excess(
        self,
        q: torch.Tensor,
        f: torch.Tensor,
        *,
        band_scale: float = 1.0,
        min_band_rad: float = 0.035,
    ) -> torch.Tensor:
        """Per-joint deviation outside Nigg's habitual corridor (0 inside the corridor)."""
        q_mean, _, q_std = self.sample_at_frame(f)
        band = (band_scale * q_std).clamp(min=min_band_rad)
        return ((q - q_mean).abs() - band).clamp(min=0.0)

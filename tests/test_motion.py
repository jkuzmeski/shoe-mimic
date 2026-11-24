"""Which clips a motion file names: a clip, a directory, or a list; and MuscleMimic's KIT split."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from muscle_supermimic.assets.robots.myofullbody import compiled_model
from muscle_supermimic.tasks.tracking.config.myofullbody.env_cfgs import TRACKED_BODIES
from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads, mimic_grf
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib, motion_files

SPLIT = os.path.join(os.path.dirname(__file__), "..", "data", "musclemimic")


def test_motion_files(tmp_path):
    for rel in ("a/1.npz", "a/b/2.npz", "3.npz"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    root = str(tmp_path)
    assert [Path(f) for f in motion_files(root)] == [tmp_path / r for r in ("3.npz", "a/1.npz", "a/b/2.npz")]
    assert motion_files(os.path.join(root, "3.npz")) == [os.path.join(root, "3.npz")]
    # a list keeps its order, resolves against its own directory and skips comments and blank lines
    (tmp_path / "a" / "clips.txt").write_text("# two clips\nb/2.npz\n\n1.npz  # the first\n")
    assert motion_files(str(tmp_path / "a" / "clips.txt")) == [os.path.join(root, "a", r) for r in ("b/2.npz", "1.npz")]
    (tmp_path / "bad.txt").write_text("3.npz\nnope.npz\n")
    with pytest.raises(FileNotFoundError, match="1 of 2 listed clips missing"):
        motion_files(str(tmp_path / "bad.txt"))


def test_reset_bins_leave_a_frame_to_step(tmp_path):
    kin = SkeletonKinematics(TRACKED_BODIES, "cpu", compiled_model())
    joint_names = kin.info.indep_names
    files = []
    for frames in (101, 102):
        path = tmp_path / f"clip_{frames}.npz"
        np.savez(
            path, fps=100, root_pos=np.zeros((frames, 3)),
            root_quat=np.tile([1, 0, 0, 0], (frames, 1)),
            joint_pos=np.zeros((frames, len(joint_names))), joint_names=joint_names,
        )
        files.append(str(path))

    motion = MotionLib(files, kin, control_dt=0.01, device="cpu", bin_frames=100)
    assert motion.bin_start.tolist() == [0, 100, 101, 201]
    assert motion.bin_reset_start.tolist() == [0, 99, 101, 201]
    assert motion.bin_reset_end.tolist() == [100, 100, 201, 202]


def _entries(name):
    with open(os.path.join(SPLIT, name)) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def test_musclemimic_kit_split():
    train, test = _entries("kit_kinesis_train.txt"), _entries("kit_kinesis_test.txt")
    assert (len(train), len(set(train)), len(test), len(set(test))) == (972, 972, 108, 108)
    assert not set(train) & set(test)
    assert all(e.startswith("MyoFullBody/gmr/KIT/") and e.endswith(".npz") for e in train + test)


def test_force_targets_align_to_control_clock_and_mask_unmeasured_feet(tmp_path):
    kin = SkeletonKinematics(TRACKED_BODIES, "cpu", compiled_model())
    clip = tmp_path / "clip.npz"
    pose = dict(
        fps=200, root_pos=np.zeros((5, 3)), root_quat=np.tile([1, 0, 0, 0], (5, 1)),
        joint_pos=np.zeros((5, kin.num_q)), joint_names=kin.info.indep_names,
    )
    np.savez(clip, **pose)
    assert MotionLib([str(clip)], kin, 0.01, "cpu").grf_z_n is None
    with pytest.raises(ValueError, match="needs grf_z_n and grf_z_valid"):
        MotionLib([str(clip)], kin, 0.01, "cpu", force_targets=True)

    force = np.array([[100, np.nan], [200, 0], [np.nan, 200], [50, 400], [np.nan, 500]])
    np.savez(clip, **pose, grf_z_n=force, grf_z_valid=np.isfinite(force))
    motion = MotionLib([str(clip)], kin, 0.0075, "cpu", force_targets=True)
    assert motion.grf_z_valid.tolist() == [[True, False], [False, True], [True, True]]
    assert motion.grf_z_n[1, 1] == 100
    assert motion.grf_z_n[2].tolist() == [50, 400]

    heads = SimpleNamespace(motion=motion, body_weight_n=1000, touch=lambda ctx: TrackingHeads.touch(None, ctx))
    loads = torch.tensor([[100, 0, 9999, 0], [9999, 0, 600, 0], [50, 0, 400, 0]], dtype=torch.float32)
    loads.requires_grad_()
    reward = mimic_grf(heads, StepCtx((None,) * 7 + (loads,), torch.arange(3)))
    torch.testing.assert_close(reward, torch.tensor([1.0, 0.5, 1.0]))
    reward.sum().backward()
    assert loads.grad[1, 0] == 0 and loads.grad[1, 2] < 0

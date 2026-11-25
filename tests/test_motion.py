"""Which clips a motion file names: a clip, a directory, or a list; and MuscleMimic's KIT split."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from muscle_supermimic.assets.robots.myofullbody import compiled_model
from muscle_supermimic.tasks.tracking.config.myofullbody.env_cfgs import TRACKED_BODIES
from muscle_supermimic.tasks.tracking.mdp.heads import (
    StepCtx,
    TrackingHeads,
    mimic_forward_speed,
    mimic_grf,
    mimic_grf_xy,
    muscle_effort,
)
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


def test_forward_speed_reward_tracks_signed_travel_and_stationary_clips():
    motion = SimpleNamespace(clip_id=torch.tensor([0, 0, 0, 1]), clip_velocity_xy=torch.tensor([[0., 3.], [0., 0.]]))
    velocity = torch.tensor([[0., 2., 0.], [3., 3., -2.], [0., 4., 0.], [1., 0., 0.]], requires_grad=True)
    reward = mimic_forward_speed(SimpleNamespace(motion=motion), StepCtx((None, None, velocity), torch.arange(4)))
    torch.testing.assert_close(reward, torch.tensor([0.5, 1., 0.5, 0.5]))
    reward.sum().backward()
    torch.testing.assert_close(velocity.grad, torch.tensor([[0., 0.5, 0.], [0., 0., 0.], [0., -0.5, 0.], [-0.5, 0., 0.]]))


def test_force_xy_targets_and_mimic_grf_xy(tmp_path):
    kin = SkeletonKinematics(TRACKED_BODIES, "cpu", compiled_model())
    clip = tmp_path / "clip3d.npz"
    pose = dict(
        fps=200, root_pos=np.zeros((5, 3)), root_quat=np.tile([1, 0, 0, 0], (5, 1)),
        joint_pos=np.zeros((5, kin.num_q)), joint_names=kin.info.indep_names,
    )
    z = np.array([[100, np.nan], [200, 0], [np.nan, 200], [50, 400], [np.nan, 500]])
    xyz = np.zeros((5, 2, 3), dtype=np.float32)
    xyz[..., 2] = np.nan_to_num(z, nan=0.0)
    xyz[:, 0, :2] = [[-100, 20], [-200, 40], [0, 0], [-50, 10], [0, 0]]
    xyz[:, 1, :2] = [[0, 0], [100, -10], [200, -20], [150, -30], [250, -40]]
    np.savez(clip, **pose, grf_z_n=z, grf_z_valid=np.isfinite(z), grf_xyz_n=xyz)
    motion = MotionLib([str(clip)], kin, 0.0075, "cpu", force_targets=True, force_xy_targets=True)
    torch.testing.assert_close(motion.grf_xy_n[1, 1], torch.tensor([150.0, -15.0]))
    torch.testing.assert_close(motion.grf_xy_n[2, 0], torch.tensor([-50.0, 10.0]))

    heads = SimpleNamespace(motion=motion, body_weight_n=400.0, grf_xy=lambda ctx: ctx.cache["grf_xy"])
    # frame 0 (R valid only): exact; frame 1 (L valid only): Fx off by +100 (= 0.25 BW), Fy exact -> err=1/2 -> 2/3
    forces_xy = torch.tensor(
        [[[-100, 20], [999, 999]], [[999, 999], [250, -15]], [[-50, 10], [150, -30]]], dtype=torch.float32, requires_grad=True
    )
    reward = mimic_grf_xy(heads, StepCtx((None,) * 8, torch.arange(3), cache={"grf_xy": forces_xy}))
    torch.testing.assert_close(reward, torch.tensor([1.0, 2.0 / 3.0, 1.0]))
    reward.sum().backward()
    assert forces_xy.grad[1, 0].abs().max() == 0 and forces_xy.grad[1, 1, 0] < 0


def test_step_avg_wide_grf_tail_and_muscle_effort(tmp_path):
    kin = SkeletonKinematics(TRACKED_BODIES, "cpu", compiled_model())
    clip = tmp_path / "clip_spike.npz"
    pose = dict(
        fps=200, root_pos=np.zeros((3, 3)), root_quat=np.tile([1, 0, 0, 0], (3, 1)),
        joint_pos=np.zeros((3, kin.num_q)), joint_names=kin.info.indep_names,
    )
    z = np.array([[100.0, np.nan], [100.0, np.nan], [100.0, np.nan]], dtype=np.float32)
    xyz = np.zeros((3, 2, 3), dtype=np.float32)
    xyz[..., 2] = np.nan_to_num(z, nan=0.0)
    np.savez(clip, **pose, grf_z_n=z, grf_z_valid=np.isfinite(z), grf_xyz_n=xyz)
    motion = MotionLib([str(clip)], kin, 0.01, "cpu", force_targets=True, force_xy_targets=True)
    heads = SimpleNamespace(
        motion=motion, body_weight_n=500.0,
        touch=lambda ctx: TrackingHeads.touch(None, ctx),
        grf_xyz=lambda ctx: TrackingHeads.grf_xyz(None, ctx),
        grf_z=lambda ctx, step_avg=False: TrackingHeads.grf_z(heads, ctx, step_avg=step_avg),
    )
    touch = torch.tensor([[9999.0, 0.0, 0.0, 0.0]])  # unused when step_avg=True
    grf_xyz = torch.tensor([[[0.0, 0.0, 2100.0], [0.0, 0.0, 0.0]]], requires_grad=True)  # 4 BW error on valid R foot
    r_pure = mimic_grf(heads, StepCtx((None,) * 7 + (touch,), torch.tensor([1]), cache={"grf_xyz": grf_xyz}), step_avg=True)
    (g_pure,) = torch.autograd.grad(r_pure.sum(), grf_xyz)
    r_wide = mimic_grf(
        heads, StepCtx((None,) * 7 + (touch,), torch.tensor([1]), cache={"grf_xyz": grf_xyz}), wide_bw=2.0, step_avg=True
    )
    (g_wide,) = torch.autograd.grad(r_wide.sum(), grf_xyz)
    assert abs(float(g_wide[0, 0, 2])) > 5.0 * abs(float(g_pure[0, 0, 2]))

    act = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    eff = muscle_effort(heads, StepCtx((None,) * 6 + (act, None), torch.tensor([0, 1])))
    torch.testing.assert_close(eff, torch.tensor([1.0, float(np.exp(-0.5))]))

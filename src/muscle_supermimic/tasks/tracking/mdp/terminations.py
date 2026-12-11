"""Termination terms. Failure: MuscleMimic's deviation checks (mean root-relative site position, root
position, root orientation), sigmoid-softened in imagination with ``soft_width``; time-outs: episode length
and the clip's last frame (bootstrapped)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import heads as H
from .heads import analytic

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .commands import MotionCommand


def _ctx(env: ManagerBasedRlEnv, command_name: str):
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    return cmd.heads, cmd.transition_ctx()


@analytic(H.bad_body_pos_dev)
def bad_body_pos_dev(env: ManagerBasedRlEnv, command_name: str, threshold: float, soft_width: float) -> torch.Tensor:
    del soft_width  # imagination only
    return H.bad_body_pos_dev(*_ctx(env, command_name), threshold=threshold)


@analytic(H.bad_root_pos_dev)
def bad_root_pos_dev(
    env: ManagerBasedRlEnv, command_name: str, threshold: float, soft_width: float, z_only: bool = False,
) -> torch.Tensor:
    del soft_width  # imagination only
    return H.bad_root_pos_dev(*_ctx(env, command_name), threshold=threshold, z_only=z_only)


@analytic(H.bad_root_ori_dev)
def bad_root_ori_dev(env: ManagerBasedRlEnv, command_name: str, threshold: float, soft_width: float) -> torch.Tensor:
    del soft_width  # imagination only
    return H.bad_root_ori_dev(*_ctx(env, command_name), threshold=threshold)


@analytic(H.bad_passive_shoe_state)
def bad_passive_shoe_state(env: ManagerBasedRlEnv, command_name: str, soft_width: float) -> torch.Tensor:
    del soft_width
    cmd = env.command_manager.get_term(command_name)
    return cmd.shoe_contact.invalid | H.bad_passive_shoe_state(cmd.heads, cmd.transition_ctx())


def motion_end(
    env: ManagerBasedRlEnv, command_name: str, tail_frames: int = 0, max_tail_frac: float = 0.03,
) -> torch.Tensor:
    """The step reached the clip's last frame (a time-out, not a failure).

    When ``tail_frames > 0`` (used in evaluation), stops before the final lookahead-clamped braking tail,
    capped at ``max_tail_frac`` of each clip's length so evaluated clips keep >= 97% coverage and tiny
    unit-test clips are unaffected.
    """
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    m = cmd.motion
    cid = m.clip_id[cmd.f]
    end = m.clip_end[cid]
    if tail_frames > 0:
        cap = (m.clip_len[cid].float() * max_tail_frac).long()
        tail = torch.minimum(torch.full_like(cap, int(tail_frames)), cap)
        end = end - tail
    return cmd.f + 1 >= end

"""Declarative termination terms: failure checks are registered in ``heads.py`` (hard in the
simulator, sigmoid-softened in imagination); ``motion_end`` is a time-out."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import heads as H
from .heads import TERMINATIONS, analytic, termination  # noqa: F401

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .commands import MotionCommand

for _name, _fn in TERMINATIONS.items():
    _fn.env_term.__module__ = __name__
    globals()[_name] = _fn.env_term


@analytic(H.bad_passive_shoe_state)
def bad_passive_shoe_state(env: ManagerBasedRlEnv, command_name: str, soft_width: float) -> torch.Tensor:
    del soft_width
    cmd = env.command_manager.get_term(command_name)
    return cmd.shoe_contact.invalid | H.bad_passive_shoe_state(cmd.heads, cmd.transition_ctx())


def motion_end(
    env: ManagerBasedRlEnv, command_name: str, tail_frames: int = 0, max_tail_frac: float = 0.03,
) -> torch.Tensor:
    """The step reached the clip's last frame (a time-out, not a failure)."""
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    m = cmd.motion
    cid = m.clip_id[cmd.f]
    end = m.clip_end[cid]
    if tail_frames > 0:
        cap = (m.clip_len[cid].float() * max_tail_frac).long()
        tail = torch.minimum(torch.full_like(cap, int(tail_frames)), cap)
        end = end - tail
    return cmd.f + 1 >= end

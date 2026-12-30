"""Declarative reward terms: every ``@reward`` in ``heads.py`` is exported here as an mjlab
``RewardManager`` term with ``.analytic`` attached for SuperMimic imagination.

To add a new reward term, decorate one function with ``@reward`` in ``heads.py`` — both the
simulator and differentiable imagination pick it up automatically.
"""

from __future__ import annotations

from .heads import REWARDS, reward  # noqa: F401

for _name, _fn in REWARDS.items():
    _fn.env_term.__module__ = __name__
    globals()[_name] = _fn.env_term

__all__ = ["REWARDS", "reward", *REWARDS.keys()]

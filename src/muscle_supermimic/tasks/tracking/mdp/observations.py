"""Declarative observation terms: every ``@observation`` registered in ``heads.py`` is exported here
as an mjlab ``ObservationManager`` term with ``.analytic`` attached for SuperMimic imagination."""

from __future__ import annotations

from .heads import OBSERVATIONS, observation  # noqa: F401

for _name, _fn in OBSERVATIONS.items():
    _fn.env_term.__module__ = __name__
    globals()[_name] = _fn.env_term

__all__ = ["OBSERVATIONS", "observation", *OBSERVATIONS.keys()]

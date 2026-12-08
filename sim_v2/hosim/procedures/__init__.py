"""Handover mechanisms. `build_mechanism(name, ...)` returns the configured one."""

from __future__ import annotations

from hosim.procedures.a3 import A3Handover
from hosim.procedures.base import HandoverMechanism, HoCommand, MechanismContext, StepInput
from hosim.procedures.cho import ConditionalHandover
from hosim.procedures.ltm import LTMHandover

REGISTRY: dict[str, type[HandoverMechanism]] = {"a3": A3Handover, "cho": ConditionalHandover, "ltm": LTMHandover}


def build_mechanism(name: str, cfg, n_ues: int, n_cells: int, ctx: MechanismContext) -> HandoverMechanism:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise NotImplementedError(f"handover mechanism '{name}' not implemented yet (have {list(REGISTRY)})")
    return cls(cfg, n_ues, n_cells, ctx)


__all__ = ["HandoverMechanism", "HoCommand", "MechanismContext", "StepInput", "build_mechanism", "REGISTRY"]

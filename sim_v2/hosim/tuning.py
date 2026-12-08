"""Tunable-parameter specification shared by the Gymnasium env and dataset randomisation.

Each parameter is either continuous ({low, high}, snapped to `offset_step_dB`) or discrete
({values: [...]}, e.g. a TimeToTrigger set).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hosim.config import Cfg


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float = 0.0
    high: float = 0.0
    values: tuple[float, ...] = ()

    @property
    def discrete(self) -> bool:
        return bool(self.values)

    def nearest_index(self, v: float) -> int:
        return int(np.argmin(np.abs(np.asarray(self.values) - v)))


def param_specs(cfg: Cfg, mechanism: str) -> list[ParamSpec]:
    out = []
    for name, d in cfg.tuning[mechanism].items():
        if "values" in d:
            out.append(ParamSpec(name, values=tuple(float(x) for x in d["values"])))
        else:
            out.append(ParamSpec(name, low=float(d["low"]), high=float(d["high"])))
    return out


def snap(x: np.ndarray | float, step: float) -> np.ndarray:
    return np.round(np.asarray(x, float) / step) * step


def sample_params(cfg: Cfg, mechanism: str, rng: np.random.Generator) -> dict[str, float]:
    """One global parameter set drawn uniformly over the tuning ranges."""
    step = float(cfg.tuning.offset_step_dB)
    out = {}
    for s in param_specs(cfg, mechanism):
        if s.discrete:
            out[s.name] = float(rng.choice(s.values))
        else:
            out[s.name] = float(snap(rng.uniform(s.low, s.high), step))
    return out

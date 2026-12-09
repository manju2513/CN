"""Action spaces (config `actions`). No overrides: the chosen action is applied after clipping only.

Discrete (default): an index into the product of per-dimension choices
  A3 / LTM: offset change {-2, -1, 0, +1, +2} dB  x  TTT step {-1, 0, +1} on the TTT value list   -> 15
  CHO:      exec-offset change {-2..+2} dB  x  prep-offset change {-1, 0, +1} dB  x  max candidates {1..4} -> 60
  Offset changes are clipped to [low, high]; TTT steps move along the list and stop at its ends; the current
  TTT is first mapped to its nearest list entry. Index order: first dimension slowest (itertools.product).
Continuous (PPO / SAC): a in [-1, 1]^d -> absolute values, mapped linearly onto each range; offsets snapped to
  0.5 dB (TS 38.331 step), TTT / max candidates to the nearest list entry.
"""

from __future__ import annotations

import itertools

import numpy as np

from hosim.constants import OFFSET_STEP_DB


class _Dim:
    def __init__(self, name: str, spec):
        self.name = name
        self.param = spec.get("param", "max_candidates")
        self.kind = ("delta" if "deltas_dB" in spec else "step" if "steps" in spec else "choice")
        self.choices = list(spec.get("deltas_dB") or spec.get("steps") or spec.get("values"))
        self.values = [float(v) for v in spec["values"]] if "values" in spec else None
        self.low = float(spec["low"]) if "low" in spec else (min(self.values) if self.values else None)
        self.high = float(spec["high"]) if "high" in spec else (max(self.values) if self.values else None)

    def current(self, params: dict, max_cand: int) -> float:
        return float(max_cand) if self.param == "max_candidates" else float(params[self.param])

    def apply(self, choice, cur: float) -> float:
        if self.kind == "delta":
            return float(np.clip(cur + float(choice), self.low, self.high))
        if self.kind == "step":
            i = int(np.argmin(np.abs(np.asarray(self.values) - cur)))
            return self.values[int(np.clip(i + int(choice), 0, len(self.values) - 1))]
        return float(choice)                                    # absolute choice (max candidates)

    def from_unit(self, u: float) -> float:
        """u in [0, 1] -> absolute value (continuous version)."""
        u = float(np.clip(u, 0.0, 1.0))
        if self.values is not None:
            return self.values[int(np.rint(u * (len(self.values) - 1)))]
        x = self.low + u * (self.high - self.low)
        return float(np.clip(np.round(x / OFFSET_STEP_DB) * OFFSET_STEP_DB, self.low, self.high))

    def normalise(self, cur: float) -> float:
        if self.values is not None:
            i = int(np.argmin(np.abs(np.asarray(self.values) - cur)))
            return i / max(len(self.values) - 1, 1)
        return (cur - self.low) / max(self.high - self.low, 1e-12)


class ActionSpace:
    """Both versions for one mechanism; `n` discrete actions, `dim` continuous dimensions."""

    def __init__(self, p3, mechanism: str):
        spec = p3.actions[mechanism]
        self.mechanism = mechanism
        self.dims = [_Dim(k, spec[k]) for k in spec.keys()]
        self.table = list(itertools.product(*[d.choices for d in self.dims]))
        self.n = len(self.table)
        self.dim = len(self.dims)
        self.params = [d.param for d in self.dims]
        noop = tuple(0 if d.kind != "choice" else None for d in self.dims)
        self._noop = [i for i, t in enumerate(self.table)
                      if all(n is None or c == n for c, n in zip(t, noop))]

    def watch_offset_dB(self) -> float:
        """Most permissive offset of the action set (the decision-point condition)."""
        return self.dims[0].low if self.mechanism != "cho" else next(d for d in self.dims if d.name == "prep_offset").low

    def decode(self, index: int, params: dict, max_cand: int = 0) -> dict[str, float]:
        """Discrete action index -> new parameter values for this UE / cell (clipped)."""
        if not (0 <= int(index) < self.n) or int(index) != index:
            raise ValueError(f"action index {index} outside 0..{self.n - 1}")
        choice = self.table[int(index)]
        return {d.param: d.apply(c, d.current(params, max_cand)) for d, c in zip(self.dims, choice)}

    def decode_continuous(self, a: np.ndarray) -> dict[str, float]:
        a = np.asarray(a, float).reshape(-1)
        assert len(a) == self.dim, (len(a), self.dim)
        return {d.param: d.from_unit((x + 1.0) / 2.0) for d, x in zip(self.dims, a)}

    def noop_index(self, max_cand: int | None = None) -> int:
        """Index that keeps every parameter (for CHO the max-candidates choice equal to max_cand)."""
        for i in self._noop:
            t = self.table[i]
            if all(d.kind != "choice" or max_cand is None or c == max_cand for d, c in zip(self.dims, t)):
                return i
        return self._noop[0]

    def normalised(self, params: dict, max_cand: int = 0) -> np.ndarray:
        return np.array([d.normalise(d.current(params, max_cand)) for d in self.dims], np.float32)

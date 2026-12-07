"""Common interface for handover mechanisms (legacy A3, CHO, LTM).

The simulator owns the UE connection state (serving cell, executing / outage, RLM).
A mechanism owns only its own per-UE decision state (TTT timers, prepared candidates,
pending preparations). Every step it receives the measurements and returns the handover
commands that the UE executes now. Parameters can be changed at run time with
`set_params()`, globally or per serving cell — this is the RL agent's handle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hosim.config import Cfg
from hosim.constants import TTT_ALLOWED_MS


@dataclass
class HoCommand:
    ue: int
    target: int
    attempt_id: int
    interruption_ms: float


@dataclass
class StepInput:
    """What a mechanism may look at in one step (all arrays indexed by UE)."""
    t_s: float
    connected: np.ndarray        # (U,) bool — UE connected and not executing / in outage
    serving: np.ndarray          # (U,) int
    l1_dBm: np.ndarray           # (U, B) L1 measurement (LTM)
    l3_dBm: np.ndarray           # (U, B) L3-filtered RSRP (A3, CHO)
    l3_updated: bool             # a new L3 output was produced in this step
    t310_running: np.ndarray     # (U,) bool
    serving_sinr_avg_dB: np.ndarray  # (U,) serving SINR averaged over the RLM out-of-sync window
    serving_sinr_dB: np.ndarray      # (U,) instantaneous serving SINR in this step


class MechanismContext:
    """Services the simulator offers to a mechanism: attempt ids, event log, counters."""

    def __init__(self, log, n_ues: int):
        self.log = log
        self.n_ues = n_ues
        self.counters: dict[str, np.ndarray] = {}   # per-UE signalling counters
        self.counting = True                        # simulator turns this off during warm-up
        self._next_attempt = 0

    def new_attempt(self, t_s: float, ue: int, source: int, target: int, mechanism: str,
                    params: dict[str, Any], candidates: list[int] | None = None) -> int:
        aid = self._next_attempt
        self._next_attempt += 1
        self.log.add(t_s, ue, "ATTEMPT", source=source, target=target, attempt_id=aid,
                     mechanism=mechanism, params=params, candidates=candidates)
        return aid

    def count(self, key: str, ue: int, n: int = 1) -> None:
        if not self.counting:
            return
        if key not in self.counters:
            self.counters[key] = np.zeros(self.n_ues, int)
        self.counters[key][ue] += n


class HandoverMechanism(ABC):
    name = "base"
    #: parameter name -> kind ("dB" continuous, "ttt" one of TTT_ALLOWED_MS, "ms" continuous)
    PARAM_KINDS: dict[str, str] = {}

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int, ctx: MechanismContext):
        self.cfg = cfg
        self.n_ues, self.n_cells = n_ues, n_cells
        self.ctx = ctx
        self.dt_ms = float(cfg.sim.time_step_ms)
        self.params: dict[str, np.ndarray] = {}
        ho = cfg.handover
        self.command_delivery = str(ho.command_delivery)
        self.qout_dB = float(cfg.rlf.sinr_qout_dB)
        self.decode_threshold_dB = float(ho.command_decoding_threshold_dB)
        self.retx_period_s = float(ho.command_retx_period_ms) / 1000

    # ---------------------------------------------------------------- RRC message delivery
    def command_deliverable(self, inp: StepInput, due_s: np.ndarray) -> np.ndarray:
        """Can an RRC message from the source (HO command / CHO or LTM configuration) that is
        due since `due_s` reach the UE in this step? The caller retries every step until it
        succeeds or the link fails. Modes (handover.command_delivery):
          per_transmission       one (re)transmission every command_retx_period_ms starting at
                                 `due_s`; it is decoded if the instantaneous source SINR >= threshold
          t310_not_running       only while the source link is in sync
          source_sinr_above_qout source SINR averaged over the RLM out-of-sync window >= Qout
          always                 ideal delivery
        """
        m = self.command_delivery
        due_s = np.asarray(due_s, float)
        extra = (None,) * (due_s.ndim - 1)                 # broadcast per-UE inputs over (U, B) dues

        def per_ue(x):
            return np.asarray(x)[(slice(None),) + extra]

        if m == "always":
            return np.ones(due_s.shape, bool)
        if m == "t310_not_running":
            return np.broadcast_to(per_ue(~inp.t310_running), due_s.shape)
        if m == "source_sinr_above_qout":
            return np.broadcast_to(per_ue(inp.serving_sinr_avg_dB >= self.qout_dB), due_s.shape)
        # transmission instants due + n*P (n >= 0); is one of them inside this step (t - dt, t]?
        dt = self.dt_ms / 1000
        with np.errstate(invalid="ignore"):
            n = np.floor((inp.t_s - due_s) / self.retx_period_s + 1e-9)
            slot = np.isfinite(n) & (n >= 0) & (due_s + n * self.retx_period_s > inp.t_s - dt + 1e-9)
        return slot & per_ue(inp.serving_sinr_dB >= self.decode_threshold_dB)

    # ---------------------------------------------------------------- parameters
    def _init_param(self, name: str, value: float) -> None:
        self.params[name] = np.full(self.n_cells, float(value))

    def set_params(self, cells: int | list[int] | np.ndarray | None = None, **values: float) -> None:
        """Set parameters globally (cells=None) or for the given serving cells.
        A value may also be a (B,) array with one entry per cell."""
        for name, v in values.items():
            if name not in self.params:
                raise KeyError(f"{self.name}: unknown parameter '{name}' (have {list(self.params)})")
            v_arr = np.asarray(v, float)
            if self.PARAM_KINDS.get(name) == "ttt" and not np.all(np.isin(v_arr, TTT_ALLOWED_MS)):
                raise ValueError(f"{name} must be one of {TTT_ALLOWED_MS}")
            if cells is None:
                self.params[name][:] = v_arr
            else:
                self.params[name][np.atleast_1d(cells)] = v_arr

    def get_params(self, cell: int | None = None) -> dict[str, Any]:
        if cell is None:
            return {k: v.copy() for k, v in self.params.items()}
        return {k: float(v[cell]) for k, v in self.params.items()}

    # ---------------------------------------------------------------- behaviour
    @abstractmethod
    def step(self, inp: StepInput) -> list[HoCommand]:
        ...

    @abstractmethod
    def reset_ue(self, ue: int) -> None:
        """Forget the UE's decision state (serving cell changed or link lost)."""

    @abstractmethod
    def active_attempt(self, ue: int) -> int:
        """Attempt id in progress for the UE (prepared but not executed), or -1."""

    def on_link_failure(self, ue: int) -> int:
        """Called on RLF in the serving cell; returns the aborted attempt id (or -1)."""
        aid = self.active_attempt(ue)
        self.reset_ue(ue)
        return aid

    def on_handover_complete(self, ue: int, source: int, target: int, t_s: float) -> None:
        """Called when execution succeeded (serving := target). Default: forget everything."""
        self.reset_ue(ue)

    def reserved_cell_s(self) -> np.ndarray:
        """Per-UE reserved-resource cost so far (prepared target cells x seconds, after warm-up)."""
        return np.zeros(self.n_ues)

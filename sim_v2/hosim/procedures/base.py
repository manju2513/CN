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
        self.delivery_rng = None                    # [sim-v2] set by the simulator (named stream "command_delivery")

    def new_attempt(self, t_s: float, ue: int, source: int, target: int, mechanism: str,
                    params: dict[str, Any], candidates: list[int] | None = None, origin: str = "trigger") -> int:
        """origin [sim-v2]: "trigger" = opened by a measurement event (a real decision point);
        "ltm_kept_candidates" = opened automatically after an LTM switch with kept candidate configs."""
        aid = self._next_attempt
        self._next_attempt += 1
        self.log.add(t_s, ue, "ATTEMPT", source=source, target=target, attempt_id=aid,
                     mechanism=mechanism, params=params, candidates=candidates, origin=origin)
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
        # [sim-v2] bler_curve mode: per-transmission failure probability from a logistic BLER curve in dB
        # through the two RLM anchor points (Qout -> 10 % BLER, Qin -> 2 % BLER, TS 38.133 §8.1).
        b = ho.get("command_bler", None)
        bq_out = float(b.qout_bler) if b is not None else 0.10
        bq_in = float(b.qin_bler) if b is not None else 0.02
        qin_dB = float(cfg.rlf.sinr_qin_dB)
        lo, li = np.log(bq_out / (1 - bq_out)), np.log(bq_in / (1 - bq_in))
        self.bler_slope_per_dB = (lo - li) / (qin_dB - self.qout_dB)      # > 0: BLER falls as SINR rises
        self.bler_sinr50_dB = self.qout_dB + lo / self.bler_slope_per_dB  # SINR with 50 % BLER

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
          bler_curve             [sim-v2] one transmission every command_retx_period_ms starting at `due_s`;
                                 it is decoded with probability 1 - BLER(instantaneous source SINR), BLER
                                 logistic in dB through (Qout, 10 %) and (Qin, 2 %). The original
                                 per_transmission mode treats the 10 %-BLER point as a hard 100 % cut-off.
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
        if m == "bler_curve":
            return slot & (self.ctx.delivery_rng.random(due_s.shape) >= per_ue(self.command_bler(inp.serving_sinr_dB)))
        return slot & per_ue(inp.serving_sinr_dB >= self.decode_threshold_dB)

    def command_bler(self, sinr_dB: np.ndarray) -> np.ndarray:
        """[sim-v2] Block error probability of one command transmission at the given SINR."""
        x = self.bler_slope_per_dB * (np.asarray(sinr_dB, float) - self.bler_sinr50_dB)
        return 1.0 / (1.0 + np.exp(np.clip(x, -50, 50)))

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

    # ---------------------------------------------------------------- [phase-3] per-UE overrides
    # Optional per-UE parameter values that take precedence over the serving cell's value (NaN = use the
    # cell value), plus a per-UE max_candidates for CHO / LTM (-1 = mechanism default). Empty by default,
    # so the behaviour is unchanged unless a controller sets them. Physics and labels are untouched.
    def pv(self, name: str, serving: np.ndarray) -> np.ndarray:
        """(U,) value of parameter `name` for every UE: the serving cell's value unless overridden."""
        v = self.params[name][serving]
        o = getattr(self, "_ue_override", {}).get(name)
        return v if o is None else np.where(np.isnan(o), v, o)

    def set_ue_params(self, ue: int, **values: float) -> None:
        if not hasattr(self, "_ue_override"):
            self._ue_override: dict[str, np.ndarray] = {}
        for name, v in values.items():
            if name == "max_candidates":
                self.set_ue_max_candidates(ue, int(v))
                continue
            if name not in self.params:
                raise KeyError(f"{self.name}: unknown parameter '{name}' (have {list(self.params)})")
            if self.PARAM_KINDS.get(name) == "ttt" and float(v) not in TTT_ALLOWED_MS:
                raise ValueError(f"{name} must be one of {TTT_ALLOWED_MS}")
            arr = self._ue_override.setdefault(name, np.full(self.n_ues, np.nan))
            arr[ue] = float(v)

    def clear_ue_params(self, ue: int | None = None) -> None:
        for arr in getattr(self, "_ue_override", {}).values():
            if ue is None:
                arr[:] = np.nan
            else:
                arr[ue] = np.nan
        if hasattr(self, "_ue_max_cand"):
            if ue is None:
                self._ue_max_cand[:] = -1
            else:
                self._ue_max_cand[ue] = -1

    def set_ue_max_candidates(self, ue: int, n: int) -> None:
        if not hasattr(self, "max_candidates"):
            raise KeyError(f"{self.name}: no max_candidates")
        if not hasattr(self, "_ue_max_cand"):
            self._ue_max_cand = np.full(self.n_ues, -1, int)
        self._ue_max_cand[ue] = int(n)

    def max_candidates_of(self, ue: int) -> int:
        m = getattr(self, "_ue_max_cand", None)
        return int(m[ue]) if m is not None and m[ue] >= 0 else int(self.max_candidates)

    def effective_params(self, ue: int, cell: int) -> dict[str, float]:
        """Parameters in force for this UE in `cell` (logged with an attempt)."""
        p = self.get_params(cell)
        for name, arr in getattr(self, "_ue_override", {}).items():
            if not np.isnan(arr[ue]):
                p[name] = float(arr[ue])
        return p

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

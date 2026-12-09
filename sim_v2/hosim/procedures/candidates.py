"""Candidate-cell management shared by CHO and LTM.

Both mechanisms prepare target cells in advance and keep a per-UE candidate set:

* Add:     neighbour meets  Mn - Hys > Mp + add_offset  (L3) for add_TTT -> measurement report ->
           network prepares the cell (target reserves resources) -> after `preparation_delay_ms`
           the RRC configuration is due -> delivered to the UE under handover.command_delivery
           (retried every step). Only delivered candidates are usable.
           At most `max_candidates` cells are preparing or prepared; strongest first.
* Release: candidate meets  Mn + Hys < Mp + release_offset  for release_TTT -> released at once
           (network decision; the release message itself is not modelled).
* Attempt: the handover procedure instance of a UE. It opens with the first preparation
           (ATTEMPT event, a decision point) and ends with execution (HO_EXEC ...), RLF in the
           source, or release of the last candidate (ATTEMPT_RELEASED -> label PREP_RELEASED).
           Further preparations in the same attempt are logged as PREP events (decision points).
* Cost:    reserved resources = number of preparing + prepared candidates integrated over time.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg
from hosim.procedures.base import HandoverMechanism, MechanismContext, StepInput


class CandidateMechanism(HandoverMechanism):
    #: names of this mechanism's parameters for the shared roles
    ROLE = {"add_offset": "", "add_hys": "", "add_ttt": "", "release_offset": "", "release_ttt": ""}

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int, ctx: MechanismContext,
                 max_candidates: int, preparation_delay_ms: float):
        super().__init__(cfg, n_ues, n_cells, ctx)
        U, B = n_ues, n_cells
        self.max_candidates = int(max_candidates)
        self.prep_delay_s = float(preparation_delay_ms) / 1000
        self.prepared = np.zeros((U, B), bool)     # configuration delivered to the UE
        self.preparing = np.zeros((U, B), bool)    # prepared at target, configuration not yet delivered
        self.due = np.full((U, B), np.inf)         # when the configuration becomes deliverable
        self.add_elapsed = np.zeros((U, B))
        self.add_triggered = np.zeros((U, B), bool)
        self.rel_elapsed = np.zeros((U, B))
        self.attempt = np.full(U, -1)
        self.executing = np.zeros(U, bool)         # an execution command was issued for the attempt
        self._reserved = np.zeros(U)

    # ------------------------------------------------------------------ helpers
    def _p(self, role: str, serving: np.ndarray) -> np.ndarray:
        return self.pv(self.ROLE[role], serving)[:, None]

    def reserved_cell_s(self) -> np.ndarray:
        return self._reserved.copy()

    def active_attempt(self, ue: int) -> int:
        return int(self.attempt[ue]) if not self.executing[ue] else -1

    def reset_ue(self, ue: int) -> None:
        for a in (self.prepared, self.preparing, self.add_triggered):
            a[ue] = False
        for a in (self.add_elapsed, self.rel_elapsed):
            a[ue] = 0.0
        self.due[ue] = np.inf
        self.attempt[ue] = -1
        self.executing[ue] = False

    def _release_all(self, ue: int) -> None:
        self.prepared[ue] = False
        self.preparing[ue] = False
        self.due[ue] = np.inf

    def _close_if_empty(self, inp: StepInput, ue: int) -> None:
        if self.attempt[ue] >= 0 and not self.executing[ue] and not (self.prepared[ue] | self.preparing[ue]).any():
            self.ctx.log.add(inp.t_s, ue, "ATTEMPT_RELEASED", source=int(inp.serving[ue]), attempt_id=int(self.attempt[ue]),
                             mechanism=self.name)
            self.attempt[ue] = -1

    # ------------------------------------------------------------------ candidate management
    def manage_candidates(self, inp: StepInput) -> None:
        U = np.arange(self.n_ues)
        conn, serv, l3 = inp.connected, inp.serving, inp.l3_dBm
        mp = l3[U, serv][:, None]
        hys = self._p("add_hys", serv)
        held = self.prepared | self.preparing
        not_serv = np.ones_like(held)
        not_serv[U, serv] = False

        # --- add (L3 event, per-neighbour TTT, cellsTriggeredList semantics as for A3)
        enter = conn[:, None] & not_serv & (l3 - hys > mp + self._p("add_offset", serv))
        leave = l3 + hys < mp + self._p("add_offset", serv)
        counting = enter & ~self.add_triggered & ~held
        self.add_elapsed = np.where(counting, self.add_elapsed + self.dt_ms, 0.0)
        fire = counting & (self.add_elapsed - self.dt_ms >= self._p("add_ttt", serv) - 1e-9)
        self.add_triggered = (self.add_triggered | fire) & ~leave
        for ue in np.flatnonzero(fire.any(axis=1)):
            self.ctx.count("measurement_reports", int(ue))
            if self.executing[ue]:
                continue
            free = self.max_candidates_of(int(ue)) - int(held[ue].sum())
            cand = np.flatnonzero(fire[ue])
            cand = cand[np.argsort(-l3[ue, cand])][:max(free, 0)]
            for c in cand:
                self._prepare(inp, int(ue), int(c))

        # --- release
        rel = (self.prepared | self.preparing) & (l3 + hys < mp + self._p("release_offset", serv))
        self.rel_elapsed = np.where(rel, self.rel_elapsed + self.dt_ms, 0.0)
        drop = rel & (self.rel_elapsed - self.dt_ms >= self._p("release_ttt", serv) - 1e-9)
        drop &= ~self.executing[:, None]
        if drop.any():
            self.prepared &= ~drop
            self.preparing &= ~drop
            self.due[drop] = np.inf
            self.rel_elapsed[drop] = 0.0
            for ue in np.flatnonzero(drop.any(axis=1)):
                self._close_if_empty(inp, int(ue))

        # --- deliver configurations that are due
        pend = self.preparing & conn[:, None] & (inp.t_s >= self.due - 1e-9)
        if pend.any():
            ok = pend & self.command_deliverable(inp, self.due)
            for ue, c in zip(*np.nonzero(ok)):
                self.ctx.count("rrc_reconfigurations", int(ue))
            self.prepared |= ok
            self.preparing &= ~ok

        # --- reserved resources
        if self.ctx.counting:
            self._reserved += (self.prepared | self.preparing).sum(axis=1) * self.dt_ms / 1000

    def _prepare(self, inp: StepInput, ue: int, cell: int) -> None:
        s = int(inp.serving[ue])
        if self.attempt[ue] < 0:
            self.attempt[ue] = self.ctx.new_attempt(inp.t_s, ue, s, cell, self.name, self.effective_params(ue, s),
                                                    candidates=[cell])
        else:
            self.ctx.log.add(inp.t_s, ue, "PREP", source=s, target=cell, attempt_id=int(self.attempt[ue]),
                             mechanism=self.name)
        self.ctx.count("preparations", ue)
        self.preparing[ue, cell] = True
        self.due[ue, cell] = inp.t_s + self.prep_delay_s

"""Legacy handover triggered by event A3 (TS 38.331 Â§5.5.4.4).

Entering:  Mn + Ofn + Ocn - Hys > Mp + Ofp + Ocp + Off
Leaving:   Mn + Ofn + Ocn + Hys < Mp + Ofp + Ocp + Off
Intra-frequency, so Ofn = Ofp = 0; Ocn / Ocp are the per-cell CIOs; Off = a3-Offset.
Mn, Mp are L3-filtered SS-RSRP. Parameters are those of the UE's serving cell.

* TTT: the entering condition must hold continuously for timeToTrigger, per neighbour.
  A neighbour that fired joins cellsTriggeredList and cannot fire again until it meets the
  leaving condition (reportAmount = 1). The measurement report (MR) is the decision point.
* Network: target = best triggered cell (Mn + Ocn). The HO command reaches the UE after
  `preparation_delay_ms`, if the source link can deliver it (`handover.command_delivery`);
  otherwise delivery is retried every step until it succeeds or the attempt ends in RLF
  (-> too-late).
* Execution: interruption of `interruption_ms`; HOF is evaluated by the simulator.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg
from hosim.procedures.base import HandoverMechanism, HoCommand, MechanismContext, StepInput


class A3Handover(HandoverMechanism):
    name = "a3"
    PARAM_KINDS = {"a3_offset_dB": "dB", "hysteresis_dB": "dB", "time_to_trigger_ms": "ttt", "cio_dB": "dB"}

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int, ctx: MechanismContext):
        super().__init__(cfg, n_ues, n_cells, ctx)
        p = cfg.handover.a3
        self._init_param("a3_offset_dB", p.a3_offset_dB)
        self._init_param("hysteresis_dB", p.hysteresis_dB)
        self._init_param("time_to_trigger_ms", p.time_to_trigger_ms)
        self._init_param("cio_dB", 0.0)
        for cell, v in (p.cio_dB.to_dict() if hasattr(p.cio_dB, "to_dict") else dict(p.cio_dB or {})).items():
            self.params["cio_dB"][int(cell)] = float(v)
        self.prep_delay_s = float(p.preparation_delay_ms) / 1000
        self.interruption_ms = float(p.interruption_ms)
        self.command_delivery = str(cfg.handover.command_delivery)
        self.qout_dB = float(cfg.rlf.sinr_qout_dB)

        U, B = n_ues, n_cells
        self.ttt_elapsed = np.zeros((U, B))
        self.triggered = np.zeros((U, B), bool)
        self.pending_attempt = np.full(U, -1)
        self.pending_target = np.full(U, -1)
        self.cmd_time = np.full(U, np.inf)
        self.n_ttt_cancel = 0

    # ------------------------------------------------------------------
    def reset_ue(self, ue: int) -> None:
        self.ttt_elapsed[ue] = 0.0
        self.triggered[ue] = False
        self.pending_attempt[ue] = -1
        self.pending_target[ue] = -1
        self.cmd_time[ue] = np.inf

    def active_attempt(self, ue: int) -> int:
        return int(self.pending_attempt[ue])

    def command_deliverable(self, inp: StepInput) -> np.ndarray:
        """Can an RRC message from the source reach the UE now? (retried every step)"""
        if self.command_delivery == "always":
            return np.ones_like(inp.connected)
        if self.command_delivery == "t310_not_running":
            return ~inp.t310_running
        return inp.serving_sinr_avg_dB >= self.qout_dB      # source_sinr_above_qout

    def a3_conditions(self, l3: np.ndarray, serving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Entering / leaving condition for every (UE, neighbour); serving cell excluded."""
        P = self.params
        U = l3.shape[0]
        mp = l3[np.arange(U), serving]
        off, hys = P["a3_offset_dB"][serving][:, None], P["hysteresis_dB"][serving][:, None]
        ocp = P["cio_dB"][serving][:, None]
        mn = l3 + P["cio_dB"][None, :]
        rhs = mp[:, None] + ocp + off
        enter = mn - hys > rhs
        leave = mn + hys < rhs
        enter[np.arange(U), serving] = False
        leave[np.arange(U), serving] = True
        return enter, leave

    def step(self, inp: StepInput) -> list[HoCommand]:
        cmds: list[HoCommand] = []
        conn = inp.connected
        enter, leave = self.a3_conditions(inp.l3_dBm, inp.serving)
        enter &= conn[:, None]

        # TTT timers per neighbour (only for cells not already in cellsTriggeredList)
        counting = enter & ~self.triggered
        was = self.ttt_elapsed > 0
        self.ttt_elapsed = np.where(counting, self.ttt_elapsed + self.dt_ms, 0.0)
        self.n_ttt_cancel += int((was & ~counting & ~self.triggered & conn[:, None]).sum())
        ttt = self.params["time_to_trigger_ms"][inp.serving][:, None]
        # elapsed counts the steps the condition has held, including this one; TTT = 0 fires at once
        fire = counting & (self.ttt_elapsed - self.dt_ms >= ttt - 1e-9)
        self.triggered = (self.triggered | fire) & ~leave

        idle = conn & (self.pending_attempt < 0)
        for ue in np.flatnonzero(fire.any(axis=1) & conn):
            self.ctx.count("measurement_reports", int(ue))
            if not idle[ue]:
                continue                     # one preparation at a time per UE
            cand = np.flatnonzero(fire[ue])
            s = int(inp.serving[ue])
            score = inp.l3_dBm[ue, cand] + self.params["cio_dB"][cand]
            tgt = int(cand[np.argmax(score)])
            aid = self.ctx.new_attempt(inp.t_s, int(ue), s, tgt, self.name, self.get_params(s),
                                       candidates=[int(c) for c in cand])
            self.ctx.count("preparations", int(ue))
            self.pending_attempt[ue], self.pending_target[ue] = aid, tgt
            self.cmd_time[ue] = inp.t_s + self.prep_delay_s

        ready = conn & (self.pending_attempt >= 0) & (inp.t_s >= self.cmd_time - 1e-9)
        ready &= self.command_deliverable(inp)
        for ue in np.flatnonzero(ready):
            cmds.append(HoCommand(int(ue), int(self.pending_target[ue]), int(self.pending_attempt[ue]),
                                  self.interruption_ms))
            self.ctx.log.add(inp.t_s, int(ue), "HO_COMMAND", source=int(inp.serving[ue]),
                             target=int(self.pending_target[ue]), attempt_id=int(self.pending_attempt[ue]))
            self.pending_attempt[ue] = -1
            self.cmd_time[ue] = np.inf
        return cmds

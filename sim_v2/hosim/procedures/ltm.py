"""L1/L2-Triggered Mobility (LTM, 3GPP Rel-18; TS 38.300 §9.2.3.5).

* Candidate configuration: RRC-level preparation of candidate cells in advance, using the L3
  "add" condition in `candidates.py` (Mn - Hys > Mp + candidate_add_offset for add_TTT).
* L1 reports: every `l1_report_period_ms` the UE reports the L1-RSRP (L1 measurement: sliding
  average of L1 samples) of the serving cell and the configured candidates. The UL report is
  assumed to be received (counted as signalling).
* Cell switch decision (network, on reports only):
  L1(cand) > L1(serving) + ltm_offset in every report for at least ltm_TTT -> switch to the best
  fulfilling candidate. The LTM cell switch command (MAC CE) is due `switch_command_delay_ms`
  later and is delivered under handover.command_delivery (retried until delivered or RLF).
* Execution: interruption `interruption_ms_rach_less` with early DL/UL sync (early TA ->
  RACH-less), otherwise `interruption_ms_with_rach`. HOF check as for every mechanism.
* Subsequent LTM: after a successful switch, the remaining candidate configurations are kept
  and the old serving cell becomes a candidate (if `keep_candidates_after_switch`), so the
  next switch needs no new RRC preparation. RLF / HOF release everything.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg
from hosim.procedures.base import HoCommand, MechanismContext, StepInput
from hosim.procedures.candidates import CandidateMechanism


class LTMHandover(CandidateMechanism):
    name = "ltm"
    PARAM_KINDS = {"candidate_add_offset_dB": "dB", "candidate_add_hysteresis_dB": "dB",
                   "candidate_add_time_to_trigger_ms": "ttt", "candidate_release_offset_dB": "dB",
                   "candidate_release_time_to_trigger_ms": "ttt", "ltm_offset_dB": "dB", "ltm_time_to_trigger_ms": "ms"}
    ROLE = {"add_offset": "candidate_add_offset_dB", "add_hys": "candidate_add_hysteresis_dB",
            "add_ttt": "candidate_add_time_to_trigger_ms", "release_offset": "candidate_release_offset_dB",
            "release_ttt": "candidate_release_time_to_trigger_ms"}

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int, ctx: MechanismContext):
        p = cfg.handover.ltm
        super().__init__(cfg, n_ues, n_cells, ctx, p.max_candidates, p.preparation_delay_ms)
        for k in self.PARAM_KINDS:
            self._init_param(k, p[k])
        self.report_period_s = float(p.l1_report_period_ms) / 1000
        self.switch_delay_s = float(p.switch_command_delay_ms) / 1000
        self.interruption_ms = float(p.interruption_ms_rach_less if p.early_sync else p.interruption_ms_with_rach)
        self.keep_after_switch = bool(p.keep_candidates_after_switch)
        self.cond_start = np.full((n_ues, n_cells), np.nan)   # first report time the switch condition held
        self.switch_target = np.full(n_ues, -1)
        self.switch_due = np.full(n_ues, np.inf)
        self._kept = np.zeros((n_ues, n_cells), bool)

    def reset_ue(self, ue: int) -> None:
        super().reset_ue(ue)
        self.cond_start[ue] = np.nan
        self.switch_target[ue] = -1
        self.switch_due[ue] = np.inf
        self._kept[ue] = False

    def on_handover_complete(self, ue: int, source: int, target: int, t_s: float) -> None:
        kept = self._kept[ue].copy()
        self.reset_ue(ue)
        if not self.keep_after_switch:
            return
        kept[target] = False
        kept[source] = True
        if kept.sum() > self.max_candidates_of(ue):            # drop arbitrary extras (old source is kept)
            extra = np.flatnonzero(kept & (np.arange(self.n_cells) != source))
            kept[extra[: kept.sum() - self.max_candidates_of(ue)]] = False
        self.prepared[ue] = kept
        if kept.any():
            cands = [int(c) for c in np.flatnonzero(kept)]
            self.attempt[ue] = self.ctx.new_attempt(t_s, ue, target, cands[0], self.name, self.effective_params(ue, target),
                                                    candidates=cands, origin="ltm_kept_candidates")

    def step(self, inp: StepInput) -> list[HoCommand]:
        self.manage_candidates(inp)
        cmds: list[HoCommand] = []
        U = np.arange(self.n_ues)
        serv = inp.serving
        conn = inp.connected

        # --- L1 report instant (all UEs aligned on multiples of the report period)
        k = inp.t_s / self.report_period_s
        if abs(k - round(k)) < 1e-6:
            rep = inp.l1_dBm
            for ue in np.flatnonzero(conn & self.prepared.any(axis=1)):
                self.ctx.count("l1_reports", int(ue))
            P = self.params
            cond = (self.prepared & conn[:, None]
                    & (rep > rep[U, serv][:, None] + self.pv("ltm_offset_dB", serv)[:, None]))
            self.cond_start = np.where(cond, np.where(np.isnan(self.cond_start), inp.t_s, self.cond_start), np.nan)
            held = cond & (inp.t_s - self.cond_start >= self.pv("ltm_time_to_trigger_ms", serv)[:, None] / 1000 - 1e-9)
            for ue in np.flatnonzero(held.any(axis=1) & (self.switch_target < 0) & ~self.executing):
                cand = np.flatnonzero(held[ue])
                tgt = int(cand[np.argmax(rep[ue, cand])])
                self.switch_target[ue] = tgt
                self.switch_due[ue] = inp.t_s + self.switch_delay_s
                self.ctx.log.add(inp.t_s, int(ue), "LTM_SWITCH", source=int(serv[ue]), target=tgt,
                                 attempt_id=int(self.attempt[ue]), mechanism=self.name)

        # --- deliver the cell switch command
        ready = conn & (self.switch_target >= 0) & (inp.t_s >= self.switch_due - 1e-9)
        if ready.any():
            ready &= self.command_deliverable(inp, self.switch_due)
        for ue in np.flatnonzero(ready):
            tgt = int(self.switch_target[ue])
            if not self.prepared[ue, tgt]:                  # candidate released meanwhile
                self.switch_target[ue], self.switch_due[ue] = -1, np.inf
                continue
            self.ctx.log.add(inp.t_s, int(ue), "HO_COMMAND", source=int(serv[ue]), target=tgt,
                             attempt_id=int(self.attempt[ue]), mechanism=self.name)
            self._kept[ue] = self.prepared[ue].copy()
            self.executing[ue] = True
            self._release_all(ue)
            self.switch_target[ue], self.switch_due[ue] = -1, np.inf
            cmds.append(HoCommand(int(ue), tgt, int(self.attempt[ue]), self.interruption_ms))
        return cmds

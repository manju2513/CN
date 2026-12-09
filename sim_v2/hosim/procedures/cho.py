"""Conditional Handover (CHO, 3GPP Rel-16; TS 38.300 §9.2.3.4, TS 38.331 §5.3.5.13).

* Preparation: candidate management in `candidates.py` with the "add" condition
  Mn - Hys_prep > Mp + prep_offset for prep_TTT (L3). Up to `max_candidates` prepared cells.
* Execution condition (evaluated by the UE on L3, no command needed once configured):
  Mn - Hys_exec > Mp + exec_offset for exec_TTT, per prepared candidate. When it fires the UE
  executes to the best fulfilling candidate at once. Interruption `cho.interruption_ms`.
* After execution (success or failure) all other candidates are released.
* Not modelled (option off by default): Rel-16 CHO recovery (attemptCondReconfig) after RLF/HOF.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg
from hosim.procedures.base import HoCommand, MechanismContext, StepInput
from hosim.procedures.candidates import CandidateMechanism


class ConditionalHandover(CandidateMechanism):
    name = "cho"
    PARAM_KINDS = {"prep_offset_dB": "dB", "prep_hysteresis_dB": "dB", "prep_time_to_trigger_ms": "ttt",
                   "exec_offset_dB": "dB", "exec_hysteresis_dB": "dB", "exec_time_to_trigger_ms": "ttt",
                   "release_offset_dB": "dB", "release_time_to_trigger_ms": "ttt"}
    ROLE = {"add_offset": "prep_offset_dB", "add_hys": "prep_hysteresis_dB", "add_ttt": "prep_time_to_trigger_ms",
            "release_offset": "release_offset_dB", "release_ttt": "release_time_to_trigger_ms"}

    def __init__(self, cfg: Cfg, n_ues: int, n_cells: int, ctx: MechanismContext):
        p = cfg.handover.cho
        super().__init__(cfg, n_ues, n_cells, ctx, p.max_candidates, p.preparation_delay_ms)
        if p.recovery_to_candidate:
            raise NotImplementedError("handover.cho.recovery_to_candidate (attemptCondReconfig) is not modelled")
        for k in self.PARAM_KINDS:
            self._init_param(k, p[k])
        self.interruption_ms = float(p.interruption_ms)
        self.exec_elapsed = np.zeros((n_ues, n_cells))

    def reset_ue(self, ue: int) -> None:
        super().reset_ue(ue)
        self.exec_elapsed[ue] = 0.0

    def step(self, inp: StepInput) -> list[HoCommand]:
        self.manage_candidates(inp)
        U = np.arange(self.n_ues)
        serv, l3 = inp.serving, inp.l3_dBm
        mp = l3[U, serv][:, None]
        P = self.params
        cond = (self.prepared & inp.connected[:, None] & ~self.executing[:, None]
                & (l3 - self.pv("exec_hysteresis_dB", serv)[:, None] > mp + self.pv("exec_offset_dB", serv)[:, None]))
        self.exec_elapsed = np.where(cond, self.exec_elapsed + self.dt_ms, 0.0)
        fire = cond & (self.exec_elapsed - self.dt_ms >= self.pv("exec_time_to_trigger_ms", serv)[:, None] - 1e-9)
        cmds = []
        for ue in np.flatnonzero(fire.any(axis=1)):
            cand = np.flatnonzero(fire[ue])
            tgt = int(cand[np.argmax(l3[ue, cand])])
            self.executing[ue] = True
            self._release_all(ue)            # other candidates released on execution
            cmds.append(HoCommand(int(ue), tgt, int(self.attempt[ue]), self.interruption_ms))
        return cmds

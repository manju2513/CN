"""Predictor + hand rule (corrected base-paper idea).

At every per-UE decision the frozen Phase 2 predictor gives class probabilities; the cost-optimal class
(Bayes decision with the Phase 2 cost matrix) selects a fixed change of the UE's parameters:
  TOO_LATE               offset - d, TTT - s   (hand over earlier)
  TOO_EARLY, PING_PONG   offset + d, TTT + s   (hand over later)
  WRONG_CELL             offset + d            (wait for a clearer target)
  SUCCESS                keep
Changes are clipped to the action ranges. The base paper's own rule (HCP_choose) moves the other way (after a
predicted ping-pong / too-early a high HOM is reset to 2.5 dB; after a predicted too-late a low HOM is raised to
7.5 dB); its HOM sign convention is not documented [TODO-VERIFY], so the MRO directions above are used.
"""

from __future__ import annotations

import numpy as np

from controller.predictors import CLASSES, load_predictor
from controller.simpath import ROOT


def _phase2_cost():
    from phase2.data import load_phase2_config
    from phase2.metrics import cost_matrix
    return cost_matrix(load_phase2_config(ROOT / "config" / "phase2_v2.yaml"), CLASSES)


class PredictorRulePolicy:
    kind = "params"
    needs_state = False

    def __init__(self, p3, mech: str, actions, offset_step_dB: float, ttt_steps: int):
        self.pred = load_predictor(p3)
        self.cost = _phase2_cost()
        self.off, self.ttt = actions.dims[0], actions.dims[1]
        self.d, self.s = float(offset_step_dB), int(ttt_steps)

    def act(self, states, reqs):
        if not reqs:
            return []
        P = self.pred.predict_proba_requests(reqs)
        cls = (P @ self.cost).argmin(axis=1)
        out = []
        for r, k in zip(reqs, cls):
            c = CLASSES[int(k)]
            sgn = {"TOO_LATE": -1, "TOO_EARLY": 1, "PING_PONG": 1, "WRONG_CELL": 1}.get(c, 0)
            if sgn == 0:
                out.append(None)
                continue
            p = r["params"]
            new = {self.off.param: float(np.clip(p[self.off.param] + sgn * self.d, self.off.low, self.off.high))}
            if self.s and c != "WRONG_CELL" and self.ttt.kind == "step":
                new[self.ttt.param] = self.ttt.apply(sgn * self.s, p[self.ttt.param])
            out.append(new)
        return out

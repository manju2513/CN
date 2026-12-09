"""Huang et al. (2023)-style CHO control: a recurrent model predicts radio link failure and the CHO margin is
adapted per UE (reproduced from the idea only; details are assumptions, see ASSUMPTIONS.md [TODO-VERIFY]).

Here the RNN is the frozen Phase 2 GRU sequence model (the torch predictor), used as an RLF / too-late risk
estimate: p_fail = P(TOO_LATE) at each CHO decision of a UE.
  p_fail >= threshold   exec offset - step_dB      (execute earlier: the link is predicted to fail)
  p_fail <  threshold   exec offset + step_dB, but never above the configured default (relax back)
Preparation offset and the number of candidates keep their configured values (only the margin is adapted,
as in the method's description). Threshold and step are tuned on the tuning seeds (baselines.huang.tune).
"""

from __future__ import annotations

import numpy as np

from controller.predictors import CLASSES, TorchPredictor


class HuangPolicy:
    kind = "params"
    needs_state = False

    def __init__(self, p3, mech: str, actions, threshold: float, step_dB: float):
        if mech != "cho":
            raise ValueError("the Huang et al. baseline is defined for CHO only")
        t = p3.predictors.torch
        self.pred = TorchPredictor.load(t.path, True)
        self.i_fail = CLASSES.index("TOO_LATE")
        self.dim = next(d for d in actions.dims if d.param == "exec_offset_dB")
        self.default = None
        self.th, self.step = float(threshold), float(step_dB)

    def act(self, states, reqs):
        if not reqs:
            return []
        p = self.pred.predict_proba_requests(reqs)[:, self.i_fail]
        out = []
        for r, pf in zip(reqs, p):
            cur = float(r["params"]["exec_offset_dB"])
            if self.default is None:
                self.default = cur                     # first decision: the cell's configured value
            new = cur - self.step if pf >= self.th else min(cur + self.step, self.default)
            new = float(np.clip(new, self.dim.low, self.dim.high))
            out.append(None if new == cur else {"exec_offset_dB": new})
        return out

"""Counter-based rule MRO, per cell (per_cell_periodic mode; the env asks every control.per_cell_periodic.period_s).

Every `period_s` each cell compares the outcomes of attempts out of it that became final in the period:
  late  = TOO_LATE (+ TOO_LATE_NO_HO RLFs in the cell)       -> hand over earlier: offset - step, TTT - ttt_steps
  early = TOO_EARLY + PING_PONG                               -> hand over later:   offset + step, TTT + ttt_steps
if |early - late| >= min_events; then the counters restart. WRONG_CELL is neighbour-specific (a CIO problem in
classic MRO) and is not counted, since CIOs are not controlled here. Changes are clipped to the action ranges.
"""

from __future__ import annotations

import numpy as np


class MroPolicy:
    kind = "params"
    needs_state = False

    def __init__(self, p3, mech: str, actions, period_s: float, offset_step_dB: float, ttt_steps: int,
                 min_events: int | None = None):
        self.dims = actions.dims[:2]                      # offset, TTT (A3 / LTM); CHO: exec offset, prep offset
        self.period_s, self.step, self.ttt_steps = float(period_s), float(offset_step_dB), int(ttt_steps)
        self.min_events = int(min_events if min_events is not None else p3.baselines.mro.min_events)
        self.label_poll_s = float(p3.control.per_cell_periodic.period_s) / 2
        self.mech = mech

    def reset_episode(self, seed: int) -> None:
        self.cell_of = {}
        self.late, self.early = {}, {}
        self.next_t = {}

    def observe(self, events) -> None:
        for e in events:
            if e["type"] == "defining":
                self.cell_of[e["attempt_id"]] = e["agent"]
            elif e["type"] == "rlf_no_attempt" and e["label"] == "TOO_LATE_NO_HO":
                self.late[e["agent"]] = self.late.get(e["agent"], 0) + 1
            elif e["type"] == "label":
                c = self.cell_of.pop(e["attempt_id"], None)
                if c is None:
                    continue
                if e["label"] == "TOO_LATE":
                    self.late[c] = self.late.get(c, 0) + 1
                elif e["label"] in ("TOO_EARLY", "PING_PONG"):
                    self.early[c] = self.early.get(c, 0) + 1

    def act(self, states, reqs):
        out = []
        for r in reqs:
            c, t = r["agent"], r["t_s"]
            if t < self.next_t.setdefault(c, t + self.period_s) - 1e-9:
                out.append(None)
                continue
            self.next_t[c] = t + self.period_s
            d = self.early.get(c, 0) - self.late.get(c, 0)
            self.early[c] = self.late[c] = 0
            if abs(d) < self.min_events:
                out.append(None)
                continue
            sgn = 1 if d > 0 else -1
            off, ttt = self.dims
            p = r["params"]
            new = {off.param: float(np.clip(p[off.param] + sgn * self.step, off.low, off.high))}
            if self.ttt_steps and ttt.kind == "step":
                new[ttt.param] = ttt.apply(sgn * self.ttt_steps, p[ttt.param])
            out.append(new)
        return out

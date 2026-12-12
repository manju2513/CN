"""Delayed credit assignment: each decision becomes a transition only when its outcomes are final.

A decision of agent g (a UE, or a cell in per-cell mode) at time t "owns" g until g's next decision (or the
end of the episode). Its reward is

  r = - sum(outcome costs of the attempts whose outcome was FIXED while it was in force)
      - sum(cost of RLFs without an attempt while it was in force)
      - sum(penalty_k * increase of counter k over its interval)        (interruption, signalling, reserved)
      + throughput_per_Mbit * Mbit delivered over its interval

"Fixed while in force" = the attempt's HO_EXEC, or the RLF that ended it, happened in the decision's interval
(the parameters then in force decided it). The attempt's label can arrive later (ping-pong after T_pp,
success after max(T_store, T_pp)); the transition waits for it. RLFs within T_store of a handover into the cell
are that handover's outcome (TOO_EARLY / WRONG_CELL label), so they are not charged twice.

A transition is emitted when (a) the agent has decided again (its next state is known) or the episode ended
(done), and (b) every attached attempt has a final label. Next state = the agent's state at its next decision,
so gamma discounts per decision of the same agent; gamma = 0 is a contextual bandit. At the end of the episode
the environment's tail lets labels resolve; anything still open is labelled UNRESOLVED (counted).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PENALTY_KEYS = ("interruption_per_s", None, "measurement_report", "preparation", "rrc_reconfiguration",
                "l1_report", "reserved_cell_s")          # aligned with hosim.env.ACC_KEYS (None = throughput)


@dataclass
class Transition:
    state: np.ndarray
    action: Any
    reward: float
    next_state: np.ndarray | None
    done: bool
    agent: int
    t_s: float
    outcomes: list = field(default_factory=list)          # labels charged to this decision
    raw: Any = None                                       # raw predictor inputs (Phase 4)
    outcome_dt_s: list = field(default_factory=list)      # per outcome: seconds from the decision to the event that fixed it


@dataclass
class _Decision:
    agent: int
    t_s: float
    state: np.ndarray
    action: Any
    acc0: np.ndarray
    raw: Any = None
    attempts: set = field(default_factory=set)
    labels: dict = field(default_factory=dict)            # attempt_id -> label
    extra: list = field(default_factory=list)             # labels of RLFs without attempt
    t_attempt: dict = field(default_factory=dict)         # attempt_id -> time of its defining event
    t_extra: list = field(default_factory=list)           # times of the RLFs in `extra`
    closed: bool = False
    next_state: np.ndarray | None = None
    acc1: np.ndarray | None = None
    done: bool = False


class DelayedCredit:
    def __init__(self, p3):
        r = p3.reward
        self.cost = {k: float(v) for k, v in r.outcome_cost.items()}
        pen = r.penalties
        self.w = np.array([0.0 if k is None else float(pen[k]) for k in PENALTY_KEYS])
        self.w_tp = float(r.throughput_per_Mbit)
        self.reset()

    def reset(self) -> None:
        self.open: dict[int, _Decision] = {}
        self.closed: list[_Decision] = []
        self.by_attempt: dict[int, _Decision] = {}
        self.n_unresolved = 0
        self.n_unknown_label = 0
        self.n_orphan = 0                         # outcome events of agents that had not decided yet

    # ---------------------------------------------------------------- inputs
    def decide(self, agent: int, t_s: float, state: np.ndarray, action, acc_now: np.ndarray, raw=None) -> None:
        prev = self.open.get(agent)
        if prev is not None:
            prev.closed, prev.next_state, prev.acc1 = True, state, acc_now
            self.closed.append(prev)
        self.open[agent] = _Decision(agent, t_s, state, action, acc_now, raw)

    def event(self, ev: dict) -> None:
        typ = ev["type"]
        if typ == "defining":
            d = self.open.get(ev["agent"])
            if d is None:                         # no decision yet for this agent: the event belongs to nobody
                self.n_orphan += 1
            else:
                d.attempts.add(ev["attempt_id"])
                d.t_attempt[ev["attempt_id"]] = float(ev.get("t_s", d.t_s))
                self.by_attempt[ev["attempt_id"]] = d
        elif typ == "label":
            d = self.by_attempt.pop(ev["attempt_id"], None)
            if d is not None:
                if ev["label"] not in self.cost:
                    self.n_unknown_label += 1
                d.labels[ev["attempt_id"]] = ev["label"]
                self.n_unresolved += ev["label"] == "UNRESOLVED"
        elif typ == "rlf_no_attempt":
            d = self.open.get(ev["agent"])
            if d is None:
                self.n_orphan += 1
            else:
                d.extra.append(ev["label"])
                d.t_extra.append(float(ev.get("t_s", d.t_s)))
        else:
            raise ValueError(typ)

    def end_episode(self, acc_final: np.ndarray) -> None:
        for agent, d in self.open.items():
            d.closed, d.next_state, d.acc1, d.done = True, None, acc_final[agent], True
            self.closed.append(d)
        self.open = {}
        for aid, d in list(self.by_attempt.items()):     # still unlabelled after the tail
            d.labels[aid] = "UNRESOLVED"
            self.n_unresolved += 1
        self.by_attempt = {}

    # ---------------------------------------------------------------- outputs
    def reward(self, d: _Decision) -> float:
        labels = list(d.labels.values()) + d.extra
        r = -sum(self.cost.get(l, 0.0) for l in labels)
        dacc = np.asarray(d.acc1) - np.asarray(d.acc0)
        r -= float(self.w @ dacc)
        r += self.w_tp * float(dacc[1]) / 1e6
        return float(r)

    def pop_ready(self) -> list[Transition]:
        ready, keep = [], []
        for d in self.closed:
            (ready if d.attempts <= set(d.labels) else keep).append(d)
        self.closed = keep
        return [Transition(d.state, d.action, self.reward(d), d.next_state, d.done, d.agent, d.t_s,
                           list(d.labels.values()) + d.extra, d.raw,
                           [d.t_attempt[i] - d.t_s for i in d.labels] + [t - d.t_s for t in d.t_extra])
                for d in ready]

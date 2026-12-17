"""Run one episode of a policy through the event-decision environment and collect finalised transitions.

A policy is any object with `act(states (N, D) or None, reqs) -> list of actions` and `kind`:
  "discrete"    actions are indices into the ActionSpace (changes, clipped)
  "continuous"  actions are vectors in [-1, 1]^d (absolute values)
  "params"      actions are parameter dicts (or None = keep), e.g. static or rule-based baselines
Optional policy attributes: `needs_state` (default True; False = no state is built), `initial_params` (global
values set before warm-up), `label_poll_s` (online labels, e.g. for MRO counters), `observe(events)` (called
with every batch of outcome events), `reset_episode(seed)`.
`run_episode` returns the transitions (rewards assigned with delayed credit) and the episode's KPIs
(hosim.metrics over the whole post-warm-up period), plus `total_cost_per_ue_min`: the Phase 2 outcome costs of
ALL attempts and RLFs without attempt after warm-up (independent of which decisions were taken).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from controller.actions import ActionSpace
from controller.config import sim_config
from controller.credit import DelayedCredit
from controller.state import StateBuilder
from hosim.env import EventDecisionEnv
from hosim.labeling import AVOIDABILITY_CLASSES


def make_env(p3, mechanism: str, mode: str, actions: ActionSpace, speed_kmh=None, isd_m=None,
             label_poll_s: float | None = None) -> EventDecisionEnv:
    c, e = p3.control, p3.control.episode
    return EventDecisionEnv(sim_config(p3, speed_kmh, isd_m), mechanism, mode, actions.watch_offset_dB(),
                            duration_s=float(e.duration_s), tail_s=float(e.tail_s),
                            redecide_period_s=float(c.per_ue_event.redecide_period_s),
                            period_s=float(c.per_cell_periodic.period_s),
                            label_poll_s=float(e.label_poll_s if label_poll_s is None else label_poll_s),
                            ho_count_window_s=float(p3.state.ho_count_window_s),
                            time_since_ho_cap_s=float(p3.state.time_since_ho_cap_s),
                            reset_params_on_handover=bool(c.per_ue_event.reset_params_on_handover))


class FixedPolicy:
    """Keep every parameter (the 'no change' action): the mechanism's configured parameters throughout."""
    kind = "discrete"

    def __init__(self, actions: ActionSpace):
        self.actions = actions

    def act(self, states, reqs):
        return [self.actions.noop_index(r.get("max_candidates") or None) for r in reqs]


class RandomPolicy:
    kind = "discrete"

    def __init__(self, actions: ActionSpace, seed: int):
        self.actions, self.rng = actions, np.random.default_rng(seed)

    def act(self, states, reqs):
        return [int(self.rng.integers(self.actions.n)) for _ in reqs]


def _apply(actions: ActionSpace, policy, reqs, acts) -> dict[int, dict]:
    out = {}
    for r, a in zip(reqs, acts):
        if a is None:
            continue
        if policy.kind == "params":
            out[r["agent"]] = dict(a)
        elif policy.kind == "discrete":
            out[r["agent"]] = actions.decode(int(a), r["params"], r.get("max_candidates", 0))
        else:
            out[r["agent"]] = actions.decode_continuous(a)
    return out


def run_episode(p3, policy, builder: StateBuilder, actions: ActionSpace, seed: int, mechanism: str,
                mode: str, speed_kmh=None, isd_m=None, normalise: bool = True, on_transition=None,
                store_raw_state: bool = False) -> dict:
    """normalise=False returns raw (unnormalised) states, used to fit the normaliser on training episodes.
    store_raw_state keeps each decision's unnormalised state in Transition.raw (diagnostics)."""
    env = make_env(p3, mechanism, mode, actions, speed_kmh, isd_m, getattr(policy, "label_poll_s", None))
    credit = DelayedCredit(p3)
    need_state = getattr(policy, "needs_state", True)
    if hasattr(policy, "reset_episode"):
        policy.reset_episode(seed)
    t0 = time.time()
    reqs, events, done = env.reset(seed, getattr(policy, "initial_params", None))
    transitions, n_dec, t_policy = [], 0, 0.0
    while True:
        for ev in events:
            credit.event(ev)
        if events and hasattr(policy, "observe"):
            policy.observe(events)
        if done:
            credit.end_episode(env.agent_acc())
        ready = credit.pop_ready()
        transitions += ready
        if on_transition is not None:
            for tr in ready:
                on_transition(tr)
        if done:
            break
        tp = time.perf_counter()
        if need_state:
            X = builder.raw(reqs, mode)
            S = builder.norm.transform(X) if normalise else X
        else:
            X = S = [None] * len(reqs)
        acts = policy.act(S if need_state else None, reqs)
        t_policy += time.perf_counter() - tp
        acc = env.agent_acc()
        for r, s, x, a in zip(reqs, S, X, acts):
            credit.decide(r["agent"], r["t_s"], s, a, acc[r["agent"]], raw=x if store_raw_state else None)
        n_dec += len(reqs)
        reqs, events, done = env.step(_apply(actions, policy, reqs, acts))
    _, att, rlfs, kpis = getattr(env, "final_results", None) or env.sim.results()
    k = kpis.loc["all"].to_dict()
    warm = float(env.cfg.sim.warmup_s)
    a = att[(att.t_trigger_s >= warm) & (att.label != "UNRESOLVED")]
    r = rlfs[(rlfs.t_s >= warm) & rlfs.label.isin(["TOO_LATE_NO_HO", "RLF_SAME_CELL"])] if len(rlfs) else rlfs
    tot = sum(credit.cost.get(l, 0.0) for l in a.label) + sum(credit.cost.get(l, 0.0) for l in (r.label if len(r) else []))
    obs_min = env.sim.n_ues * (env.sim.t_s - warm) / 60
    # [Phase 4, additive] RLFs per UE-minute by sim-v2b avoidability class (labeling.avoidability); analysis only
    rw = rlfs[rlfs.t_s >= warm] if len(rlfs) else rlfs
    av = rw["avoidability"].fillna("").replace("", "UNKNOWN") if len(rw) and "avoidability" in rw else pd.Series([], dtype=str)
    for c in AVOIDABILITY_CLASSES:
        k[f"rlf_av_{c.lower()}_per_ue_min"] = float((av == c).sum()) / obs_min
    outcome_cost = sum(credit.cost.get(l, 0.0) for tr in transitions for l in tr.outcomes)
    ue_min = env.sim.n_ues * float(p3.control.episode.duration_s) / 60
    return {"transitions": transitions, "kpis": k, "n_decisions": n_dec, "n_transitions": len(transitions),
            "unresolved": credit.n_unresolved, "orphan_events": credit.n_orphan,
            "unknown_labels": credit.n_unknown_label, "outcome_cost_per_ue_min": outcome_cost / ue_min,
            "total_cost_per_ue_min": tot / obs_min,
            "hof_per_ue_min": float(att[att.t_trigger_s >= warm].hof.sum()) / obs_min,
            "reward_sum": float(sum(tr.reward for tr in transitions)), "wall_s": time.time() - t0,
            "policy_ms_per_decision": 1000 * t_policy / max(n_dec, 1), "env": env}

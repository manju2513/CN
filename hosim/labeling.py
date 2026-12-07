"""3GPP MRO labels for handover attempts (TS 38.300 §15.5.2.2), computed from the event log.

Pure functions of the event table, so they can be tested on hand-made toy traces.

Attempt labels (exactly one per attempt):
  SUCCESS                  executed, no failure within T_store, no return to source within T_pp
  TOO_LATE                 RLF in the source while the attempt was in progress (triggered, not yet
                           executed); UE re-establishes in a cell other than the source
  TOO_EARLY                HOF, or RLF in the target within T_store after completion; UE re-establishes
                           in the source
  WRONG_CELL               as TOO_EARLY but the UE re-establishes in a third cell
  PING_PONG                successful, then a handover back to the source within T_pp (time of stay in
                           the target, measured from completion to the start of the return execution)
  RLF_SOURCE_REEST_SOURCE  RLF in the source during the attempt, re-establishment in the source again
                           (not an MRO class; usually a coverage problem)
  FAILURE_REEST_TARGET     HOF, or RLF within T_store after completion, with re-establishment in the
                           target itself (not an MRO class)
  PREV_HO_FAILURE          RLF in the source while this attempt was pending, but within T_store of the
                           handover into the source: the failure is attributed to that earlier handover
                           (TS 38.300: RLF shortly after a handover), not counted as too-late here
  PREP_RELEASED            CHO/LTM: all prepared candidates released without execution
  UNRESOLVED               outcome not known when the simulation ended (excluded from KPIs)

Precedence for an executed attempt: failure (HOF or RLF within T_store) > PING_PONG > SUCCESS.
The target of a CHO/LTM attempt is the candidate actually executed.

RLF table (every RLF event):
  POST_HO          within T_store after a completed handover into the failing cell (attributed to it)
  DURING_ATTEMPT   an attempt was in progress (TOO_LATE or RLF_SOURCE_REEST_SOURCE of that attempt)
  TOO_LATE_NO_HO   no handover involved; re-establishment in another cell
  RLF_SAME_CELL    no handover involved; re-establishment in the same cell
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATTEMPT_LABELS = ["SUCCESS", "TOO_LATE", "TOO_EARLY", "WRONG_CELL", "PING_PONG",
                  "RLF_SOURCE_REEST_SOURCE", "FAILURE_REEST_TARGET", "PREV_HO_FAILURE", "PREP_RELEASED",
                  "UNRESOLVED"]
RLF_LABELS = ["POST_HO", "DURING_ATTEMPT", "TOO_LATE_NO_HO", "RLF_SAME_CELL"]


def _failure_label(reest: int, source: int, target: int) -> str:
    if reest == source:
        return "TOO_EARLY"
    if reest == target:
        return "FAILURE_REEST_TARGET"
    return "WRONG_CELL"


def label_attempts(events: pd.DataFrame, t_store_s: float, t_pp_s: float, t_end_s: float,
                   attempt_ids=None) -> pd.DataFrame:
    """Label every attempt in `events` (or only `attempt_ids`) with the events known up to t_end_s.
    Any label other than UNRESOLVED is final: later events cannot change it."""
    cols = ["attempt_id", "ue", "t_trigger_s", "source", "target", "mechanism", "label", "t_end_s",
            "executed", "hof", "reest_cell"]
    if events.empty or not (events.event == "ATTEMPT").any():
        return pd.DataFrame(columns=cols)
    ev = events.reset_index(drop=True)
    out = []
    by_ue = {ue: g for ue, g in ev.groupby("ue", sort=False)}
    att = ev[ev.event == "ATTEMPT"]
    if attempt_ids is not None:
        att = att[att.attempt_id.isin(attempt_ids)]
    for _, a in att.iterrows():
        aid, ue, src, tgt = int(a.attempt_id), int(a.ue), int(a.source), int(a.target)
        g = by_ue[ue]
        mine = g[g.attempt_id == aid]
        rec = dict(attempt_id=aid, ue=ue, t_trigger_s=a.t_s, source=src, target=tgt, mechanism=a.mechanism,
                   label="UNRESOLVED", t_end_s=np.nan, executed=False, hof=False, reest_cell=-1)
        rlf = mine[mine.event == "RLF"]
        hof = mine[mine.event == "HOF"]
        done = mine[mine.event == "HO_COMPLETE"]
        released = mine[mine.event == "ATTEMPT_RELEASED"]
        execs = mine[mine.event == "HO_EXEC"]
        rec["executed"] = bool(len(execs))
        if len(execs):                                   # CHO/LTM: the executed candidate is the target
            tgt = int(execs.iloc[0].target)
            rec["target"] = tgt
        if len(rlf):
            r = rlf.iloc[0]
            # an RLF shortly after a completed handover into this source belongs to that handover
            prev = g[(g.index < r.name) & g.event.isin(["HO_COMPLETE", "REEST"])]
            last = prev.iloc[-1] if len(prev) else None
            post_ho = (last is not None and last.event == "HO_COMPLETE" and int(last.target) == src
                       and r.t_s - last.t_s <= t_store_s + 1e-9)
            rec.update(t_end_s=r.t_s, reest_cell=int(r.reest_cell))
            if post_ho:
                rec["label"] = "PREV_HO_FAILURE"
            else:
                rec["label"] = "RLF_SOURCE_REEST_SOURCE" if int(r.reest_cell) == src else "TOO_LATE"
        elif len(released) and not len(execs):
            rec.update(t_end_s=released.iloc[0].t_s, label="PREP_RELEASED")
        elif len(hof):
            h = hof.iloc[0]
            rec.update(t_end_s=h.t_s, hof=True, reest_cell=int(h.reest_cell),
                       label=_failure_label(int(h.reest_cell), src, tgt))
        elif len(done):
            tc = float(done.iloc[0].t_s)
            rec["t_end_s"] = tc
            after = g[g.t_s > tc]
            # failure in the target within T_store, before the UE leaves the target
            leave = after[after.event.isin(["HO_EXEC", "RLF"])]
            first = leave.iloc[0] if len(leave) else None
            if first is not None and first.event == "RLF" and first.t_s - tc <= t_store_s + 1e-9:
                rec.update(label=_failure_label(int(first.reest_cell), src, tgt), reest_cell=int(first.reest_cell))
            elif (first is not None and first.event == "HO_EXEC" and int(first.target) == src
                  and first.t_s - tc <= t_pp_s + 1e-9):
                rec["label"] = "PING_PONG"
            elif first is not None or t_end_s - tc >= max(t_store_s, t_pp_s) - 1e-9:
                # the UE left the target in a way that is neither failure nor ping-pong, or both
                # windows expired without incident
                rec["label"] = "SUCCESS"
        out.append(rec)
    return pd.DataFrame(out, columns=cols)


def label_rlfs(events: pd.DataFrame, t_store_s: float) -> pd.DataFrame:
    cols = ["ue", "t_s", "cell", "reest_cell", "attempt_id", "label", "attributed_attempt"]
    if events.empty or not (events.event == "RLF").any():
        return pd.DataFrame(columns=cols)
    out = []
    by_ue = {ue: g for ue, g in events.groupby("ue", sort=False)}
    for _, r in events[events.event == "RLF"].iterrows():
        g = by_ue[int(r.ue)]
        before = g[(g.t_s <= r.t_s) & g.event.isin(["HO_COMPLETE", "REEST"]) & (g.index < r.name)]
        last = before.iloc[-1] if len(before) else None
        rec = dict(ue=int(r.ue), t_s=r.t_s, cell=int(r.source), reest_cell=int(r.reest_cell),
                   attempt_id=int(r.attempt_id), attributed_attempt=-1)
        if (last is not None and last.event == "HO_COMPLETE" and int(last.target) == int(r.source)
                and r.t_s - last.t_s <= t_store_s + 1e-9):
            rec.update(label="POST_HO", attributed_attempt=int(last.attempt_id))
        elif int(r.attempt_id) >= 0:
            rec.update(label="DURING_ATTEMPT", attributed_attempt=int(r.attempt_id))
        else:
            rec["label"] = "TOO_LATE_NO_HO" if int(r.reest_cell) != int(r.source) else "RLF_SAME_CELL"
        out.append(rec)
    return pd.DataFrame(out, columns=cols)

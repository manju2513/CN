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

[sim-v2] additions (do not change any existing label):
  coverage_class on every RLF (and on TOO_LATE attempts as rlf_coverage_class), from the best-cell
  SINR tracked by the simulator over [T310 start - t_evaluate_out, RLF] (RLM-style 200 ms average,
  best over ALL cells, as if that cell were serving):
    UNAVOIDABLE  even the best cell never reached Qout in the window: no handover decision could
                 have kept the link (coverage / interference outage)
    AVOIDABLE    the best cell's average over the window was >= Qout: a timely handover to it
                 would have kept the UE in sync
    MARGINAL     in between (a usable cell existed only part of the time)
  trigger_lateness_s on TOO_LATE attempts: attempt trigger time - T310 start. > 0 means the
  handover was triggered only after the source link had already gone out of sync.
  label_mro_failures(): failure events (RLF and HOF) classed per TS 38.300 §15.5.2.2 MRO,
  independent of the attempt bookkeeping:
    TOO_LATE     RLF with no handover into the failing cell within T_store; re-est. in another cell
    TOO_EARLY    RLF within T_store after a handover into the failing cell, or HOF; re-est. in the
                 source of that handover
    WRONG_CELL   as TOO_EARLY but re-establishment in a third cell
    NO_MRO       re-establishment in the failing cell itself (coverage, not mobility)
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


def coverage_class(best_max_dB: float, best_mean_dB: float, qout_dB: float) -> str:
    """[sim-v2] Avoidable / unavoidable class of one RLF (see module docstring)."""
    if not np.isfinite(best_max_dB):
        return "UNKNOWN"
    if best_max_dB < qout_dB:
        return "UNAVOIDABLE"
    if best_mean_dB >= qout_dB:
        return "AVOIDABLE"
    return "MARGINAL"


def _rlf_extra(r, qout_dB: float) -> dict:
    def f(k):
        v = r.get(k, np.nan) if hasattr(r, "get") else np.nan
        return float(v) if v is not None else np.nan
    bm, be, ts = f("best_sinr_max_dB"), f("best_sinr_mean_dB"), f("t310_start_s")
    return dict(best_sinr_max_dB=bm, best_sinr_mean_dB=be, t310_start_s=ts,
                coverage=coverage_class(bm, be, qout_dB))


def label_attempts(events: pd.DataFrame, t_store_s: float, t_pp_s: float, t_end_s: float,
                   attempt_ids=None, qout_dB: float = -8.0) -> pd.DataFrame:
    """Label every attempt in `events` (or only `attempt_ids`) with the events known up to t_end_s.
    Any label other than UNRESOLVED is final: later events cannot change it."""
    cols = ["attempt_id", "ue", "t_trigger_s", "source", "target", "mechanism", "label", "t_end_s",
            "executed", "hof", "reest_cell", "rlf_coverage_class", "trigger_lateness_s", "origin"]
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
                   label="UNRESOLVED", t_end_s=np.nan, executed=False, hof=False, reest_cell=-1,
                   rlf_coverage_class="", trigger_lateness_s=np.nan,
                   origin=(a.get("origin", "trigger") if isinstance(a.get("origin", "trigger"), str) else "trigger"))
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
            x = _rlf_extra(r, qout_dB)
            rec["rlf_coverage_class"] = x["coverage"]
            rec["trigger_lateness_s"] = float(a.t_s) - x["t310_start_s"]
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


def label_rlfs(events: pd.DataFrame, t_store_s: float, qout_dB: float = -8.0) -> pd.DataFrame:
    cols = ["ue", "t_s", "cell", "reest_cell", "attempt_id", "label", "attributed_attempt",
            "coverage_class", "best_sinr_max_dB", "best_sinr_mean_dB"]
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
        x = _rlf_extra(r, qout_dB)
        rec.update(coverage_class=x["coverage"], best_sinr_max_dB=x["best_sinr_max_dB"],
                   best_sinr_mean_dB=x["best_sinr_mean_dB"])
        if (last is not None and last.event == "HO_COMPLETE" and int(last.target) == int(r.source)
                and r.t_s - last.t_s <= t_store_s + 1e-9):
            rec.update(label="POST_HO", attributed_attempt=int(last.attempt_id))
        elif int(r.attempt_id) >= 0:
            rec.update(label="DURING_ATTEMPT", attributed_attempt=int(r.attempt_id))
        else:
            rec["label"] = "TOO_LATE_NO_HO" if int(r.reest_cell) != int(r.source) else "RLF_SAME_CELL"
        out.append(rec)
    return pd.DataFrame(out, columns=cols)


def label_mro_failures(events: pd.DataFrame, t_store_s: float) -> pd.DataFrame:
    """[sim-v2] Every RLF and HOF event classed per TS 38.300 §15.5.2.2 (see module docstring)."""
    cols = ["ue", "t_s", "event", "cell", "reest_cell", "mro_class"]
    if events.empty or not events.event.isin(["RLF", "HOF"]).any():
        return pd.DataFrame(columns=cols)
    out = []
    by_ue = {ue: g for ue, g in events.groupby("ue", sort=False)}
    for _, r in events[events.event.isin(["RLF", "HOF"])].iterrows():
        g = by_ue[int(r.ue)]
        reest = int(r.reest_cell)
        if r.event == "HOF":
            src, cell = int(r.source), int(r.target)
            cls = "TOO_EARLY" if reest == src else ("NO_MRO" if reest == cell else "WRONG_CELL")
        else:
            cell = int(r.source)
            before = g[(g.index < r.name) & g.event.isin(["HO_COMPLETE", "REEST"])]
            last = before.iloc[-1] if len(before) else None
            recent = (last is not None and last.event == "HO_COMPLETE" and int(last.target) == cell
                      and r.t_s - last.t_s <= t_store_s + 1e-9)
            if reest == cell:
                cls = "NO_MRO"
            elif recent:
                cls = "TOO_EARLY" if reest == int(last.source) else "WRONG_CELL"
            else:
                cls = "TOO_LATE"
        out.append(dict(ue=int(r.ue), t_s=float(r.t_s), event=r.event, cell=cell, reest_cell=reest, mro_class=cls))
    return pd.DataFrame(out, columns=cols)

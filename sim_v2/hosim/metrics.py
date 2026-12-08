"""Per-run KPIs, overall and per speed class.

Definitions (all over the post-warm-up period; attempts triggered during warm-up and
UNRESOLVED attempts are excluded):
  ho_per_ue_s          completed handovers per UE-second
  attempts             resolved handover attempts (decision points that led to a preparation)
  <label>_ratio        attempts with that label / resolved attempts (PPHO, TLHO, TEHO, wrong cell, ...)
  hof_ratio            HOF events / executed handovers
  rlf_per_ue_min       RLF events per UE-minute (all RLFs, with or without handover involvement)
  rlf_no_ho_per_ue_min RLFs without handover involvement (TOO_LATE_NO_HO + RLF_SAME_CELL)
  mean_tos_s           mean time of stay: time between consecutive serving-cell changes (HO or re-est.)
  mean_sinr_dB         time-average serving-cell SINR (dB) while connected
  mean_throughput_Mbps attenuated/truncated Shannon (TR 36.942 Annex A), 0 during interruption/outage;
                       a single-user link rate, not a scheduled cell throughput
  interruption_ms_per_ue_s  HO execution interruption per UE-second; outage_ms_per_ue_s likewise for RLF/HOF
  mr_per_ue_s, prep_per_ue_s  signalling: measurement reports and handover preparations per UE-second
  reserved_cells_avg   CHO/LTM reserved resources: prepared (or preparing) candidate cells x time,
                       per UE-second = average number of reserved target cells per UE; 0 for A3
  rrc_reconfig_per_ue_s, l1_reports_per_ue_s  CHO/LTM configuration deliveries and LTM L1 reports
  prep_released_ratio  CHO/LTM attempts whose candidates were all released without execution
  total_interruption_ms_per_ue_s  HO interruption + RLF/HOF outage

[sim-v2] rates per UE-minute (immune to the denominator effect of the *_ratio KPIs):
  attempts_per_ue_min, <label>_per_ue_min
  rlf_{avoidable,marginal,unavoidable}_per_ue_min     RLFs by coverage class (labeling.coverage_class)
  too_late_{avoidable,marginal,unavoidable}_per_ue_min TOO_LATE attempts by the coverage class of their RLF
  mro_{too_late,too_early,wrong_cell,no_mro}_per_ue_min  RLF+HOF classed per TS 38.300 MRO
  too_late_lateness_median_s   median (attempt trigger - T310 start) over TOO_LATE attempts
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hosim.labeling import ATTEMPT_LABELS


def speed_class_names(edges: list[float]) -> list[str]:
    return [f"{edges[i]:g}-{edges[i + 1]:g} km/h" if i + 1 < len(edges) - 1 else f">{edges[i]:g} km/h"
            for i in range(len(edges) - 1)]


def _kpis_for(ues: np.ndarray, sim, ev: pd.DataFrame, att: pd.DataFrame, rlf: pd.DataFrame) -> dict:
    w = sim.warmup_s
    acc = sim.acc
    obs = acc.observed_s[ues].sum()
    k: dict = {"n_ues": int(len(ues)), "ue_seconds": float(obs)}
    if obs <= 0:
        return k
    e = ev[ev.ue.isin(ues) & (ev.t_s >= w)]
    a = att[att.ue.isin(ues) & (att.t_trigger_s >= w) & (att.label != "UNRESOLVED")]
    r = rlf[rlf.ue.isin(ues) & (rlf.t_s >= w)]
    n_att = len(a)
    k["attempts"] = n_att
    k["ho_per_ue_s"] = (e.event == "HO_COMPLETE").sum() / obs
    for lab in [x for x in ATTEMPT_LABELS if x not in ("UNRESOLVED", "PREP_RELEASED")]:
        k[f"{lab.lower()}_ratio"] = float((a.label == lab).sum() / n_att) if n_att else np.nan
    n_exec = (e.event == "HO_EXEC").sum()
    k["hof_ratio"] = float((e.event == "HOF").sum() / n_exec) if n_exec else np.nan
    k["rlf_per_ue_min"] = len(r) / (obs / 60)
    k["rlf_no_ho_per_ue_min"] = r.label.isin(["TOO_LATE_NO_HO", "RLF_SAME_CELL"]).sum() / (obs / 60)

    stays = []
    for _, g in ev[ev.ue.isin(ues) & ev.event.isin(["HO_COMPLETE", "REEST"])].groupby("ue"):
        t = g.t_s.to_numpy()
        t = t[t >= w]
        stays.extend(np.diff(t).tolist())
    k["mean_tos_s"] = float(np.mean(stays)) if stays else np.nan
    conn = acc.connected_s[ues].sum()
    k["mean_sinr_dB"] = float(acc.sinr_dB_sum[ues].sum() / conn) if conn else np.nan
    k["mean_throughput_Mbps"] = float(acc.throughput_bit[ues].sum() / obs / 1e6)
    k["interruption_ms_per_ue_s"] = float(acc.interruption_s[ues].sum() * 1e3 / obs)
    k["outage_ms_per_ue_s"] = float(acc.outage_s[ues].sum() * 1e3 / obs)
    c = sim.ctx.counters
    k["mr_per_ue_s"] = float(c["measurement_reports"][ues].sum() / obs) if "measurement_reports" in c else 0.0
    k["prep_per_ue_s"] = float(c["preparations"][ues].sum() / obs) if "preparations" in c else 0.0
    k["reserved_cells_avg"] = float(sim.mechanism.reserved_cell_s()[ues].sum() / obs)   # mean prepared cells per UE
    k["rrc_reconfig_per_ue_s"] = float(c["rrc_reconfigurations"][ues].sum() / obs) if "rrc_reconfigurations" in c else 0.0
    k["l1_reports_per_ue_s"] = float(c["l1_reports"][ues].sum() / obs) if "l1_reports" in c else 0.0
    k["prep_released_ratio"] = float((a.label == "PREP_RELEASED").sum() / n_att) if n_att else np.nan
    k["total_interruption_ms_per_ue_s"] = k["interruption_ms_per_ue_s"] + k["outage_ms_per_ue_s"]

    # [sim-v2] per-UE-minute rates and failure classes
    mins = obs / 60
    k["attempts_per_ue_min"] = n_att / mins
    for lab in [x for x in ATTEMPT_LABELS if x != "UNRESOLVED"]:
        k[f"{lab.lower()}_per_ue_min"] = float((a.label == lab).sum() / mins)
    if "coverage_class" in r:
        for c in ("AVOIDABLE", "MARGINAL", "UNAVOIDABLE"):
            k[f"rlf_{c.lower()}_per_ue_min"] = float((r.coverage_class == c).sum() / mins)
    if "rlf_coverage_class" in a:
        tl = a[a.label == "TOO_LATE"]
        for c in ("AVOIDABLE", "MARGINAL", "UNAVOIDABLE"):
            k[f"too_late_{c.lower()}_per_ue_min"] = float((tl.rlf_coverage_class == c).sum() / mins)
        k["too_late_lateness_median_s"] = float(tl.trigger_lateness_s.median()) if len(tl) else np.nan
    if "origin" in a:
        k["ltm_auto_attempt_share"] = float((a.origin == "ltm_kept_candidates").mean()) if n_att else np.nan
        tl = a[a.label == "TOO_LATE"]
        k["too_late_from_auto_attempt_per_ue_min"] = float((tl.origin == "ltm_kept_candidates").sum() / mins)
    mro = getattr(sim, "_mro_table", None)
    if mro is not None:
        m = mro[mro.ue.isin(ues) & (mro.t_s >= w)]
        for c in ("TOO_LATE", "TOO_EARLY", "WRONG_CELL", "NO_MRO"):
            k[f"mro_{c.lower()}_per_ue_min"] = float((m.mro_class == c).sum() / mins)
    return k


def compute_kpis(sim, ev: pd.DataFrame, att: pd.DataFrame, rlf: pd.DataFrame) -> pd.DataFrame:
    """One row 'all' plus one row per speed class."""
    edges = list(sim.cfg.metrics.speed_class_edges_kmh)
    names = speed_class_names(edges)
    speed = sim.scene.mobility.speed_kmh
    rows = {"all": _kpis_for(np.arange(sim.n_ues), sim, ev, att, rlf)}
    cls = np.digitize(speed, edges[1:-1])
    for i, name in enumerate(names):
        ues = np.flatnonzero(cls == i)
        if ues.size:
            rows[name] = _kpis_for(ues, sim, ev, att, rlf)
    return pd.DataFrame(rows).T

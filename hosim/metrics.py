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
  reserved_cell_s      CHO reserved resources (prepared candidates x time), 0 for A3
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
    for lab in ATTEMPT_LABELS[:-1]:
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
    k["reserved_cell_s"] = float(sim.mechanism.resource_cost_cell_s())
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

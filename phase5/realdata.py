"""Phase 5 M3: labels and predictor features from real NUWiNS drive-test traces.

Labels follow the mapping the user approved on 20 Dec 2026 (results/phase5/m3/TRIP2_LABEL_PROPOSAL.md), with the
simulator's own windows (t_store, t_pingpong). Features rebuild the Phase 2 history features (phase2/features.py)
from the real 5G KPIs: 2 s window ending at the decision instant, serving + ranked neighbours, statistics
last/mean/min/max/std/slope/slope_recent. Real-data substitutions:
  l3 RSRP   <- serving / neighbour SS-RSRP (UE-reported, already filtered)
  l1 RSRP   <- the same SS-RSRP (no beam-level value in the extracted table), so l1 features equal l3 ones
  SINR      <- serving SS-SINR; neighbours: not logged (NaN -> training mean after the scaler)
  nb3, nb4  <- not logged (only the top-2 neighbours are reported)
  context   <- mechanism A3; operator parameters not used (NaN -> training mean)
Time stamps are real (KPIs every ~0.2 s), so slopes are least-squares per second over the actual sample times.
"""

from __future__ import annotations

import ast
import math

import numpy as np
import pandas as pd

CLASSES = ["SUCCESS", "PING_PONG", "TOO_LATE", "TOO_EARLY", "WRONG_CELL"]
EXCLUDED = ["FAIL_RECONNECT_TARGET", "FAIL_RECONNECT_UNKNOWN", "FAIL_NO_STRONGER_NEIGHBOUR"]

C_EV = "Event 5G-NR/LTE Events"
C_SRV_PCI, C_SRV, C_SRV_SINR = ("5G KPI PCell RF Serving PCI", "5G KPI PCell RF Serving SS-RSRP [dBm]",
                                "5G KPI PCell RF Serving SS-SINR [dB]")
C_SRV_L1 = C_SRV                # no beam-level RSRP in the extracted table: L1 = reported SS-RSRP
C_NB = [("5G KPI PCell RF Neighbor Top1 PCI", "5G KPI PCell RF Neighbor Top1 SS-RSRP [dBm]"),
        ("5G KPI PCell RF Neighbor Top2 PCI", "5G KPI PCell RF Neighbor Top2 SS-RSRP [dBm]")]


def _pci(v) -> int | None:
    s = str(v).split(" ")[0].strip()
    return int(s) if s.isdigit() else None


def parse_handovers(df: pd.DataFrame) -> pd.DataFrame:
    """Cell-changing 5G handovers: (run, t, src, dst). Rows with unknown source (SCG additions) or src == dst
    (reconfiguration without a cell change) are not handovers and are dropped; their counts are returned in attrs."""
    rows, n_unknown, n_same = [], 0, 0
    s = df[["run", "Timestamp", "Handover_5G"]].dropna(subset=["Handover_5G"])
    for run, t, v in s.itertuples(index=False):
        try:
            a, b = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            n_unknown += 1
            continue
        a, b = _pci(a), _pci(b)
        if a is None or b is None:
            n_unknown += 1
        elif a == b:
            n_same += 1
        else:
            rows.append((int(run), float(t), a, b))
    ho = pd.DataFrame(rows, columns=["run", "t", "src", "dst"]).sort_values(["run", "t"]).reset_index(drop=True)
    ho.attrs.update(n_unknown_source=n_unknown, n_same_cell=n_same)
    return ho


def parse_failures(df: pd.DataFrame, events: list[str], merge_s: float) -> pd.DataFrame:
    """Failure instants per run; events closer than merge_s are one failure (first event kept)."""
    e = df[["run", "Timestamp", C_EV]].dropna(subset=[C_EV])
    e = e[e[C_EV].str.strip().isin(set(events))].sort_values(["run", "Timestamp"])
    out = []
    for run, g in e.groupby("run"):
        last = -math.inf
        for t, name in zip(g.Timestamp.to_numpy(), g[C_EV].str.strip()):
            if t - last > merge_s:
                out.append((int(run), float(t), name))
            last = t
    return pd.DataFrame(out, columns=["run", "t", "event"])


def kpi_table(df: pd.DataFrame) -> pd.DataFrame:
    k = df[["run", "Timestamp", C_SRV_PCI, C_SRV, C_SRV_SINR] + [c for p in C_NB for c in p]]
    k = k.dropna(subset=[C_SRV]).sort_values(["run", "Timestamp"]).reset_index(drop=True)
    return k


def label_samples(ho: pd.DataFrame, fail: pd.DataFrame, kpi: pd.DataFrame, lc) -> pd.DataFrame:
    """One row per handover (decision instant = handover time) plus one per TOO_LATE failure.
    Columns: run, t, src, dst, label, kind ('ho' | 'too_late'), fail_event."""
    t_store, t_pp, horizon, look = (float(lc.t_store_s), float(lc.t_pingpong_s), float(lc.reconnect_horizon_s),
                                    float(lc.too_late_lookback_s))
    kpi_by_run = {r: g for r, g in kpi.groupby("run")}
    fail_by_run = {r: g.t.to_numpy() for r, g in fail.groupby("run")}
    fail_ev = {r: g.event.to_numpy() for r, g in fail.groupby("run")}
    out = []
    for run, g in ho.groupby("run"):
        g = g.reset_index(drop=True)
        ft = fail_by_run.get(run, np.zeros(0))
        k = kpi_by_run.get(run)
        for i, h in g.iterrows():
            lab, fev = "SUCCESS", None
            j = np.flatnonzero((ft > h.t) & (ft <= h.t + t_store))
            if len(j):
                f = ft[j[0]]
                fev = fail_ev[run][j[0]]
                nxt = None
                if k is not None:
                    m = k[(k.Timestamp > f) & (k.Timestamp <= f + horizon)][C_SRV_PCI].dropna()
                    nxt = int(m.iloc[0]) if len(m) else None
                if nxt is None:
                    lab = "FAIL_RECONNECT_UNKNOWN"
                elif nxt == h.src:
                    lab = "TOO_EARLY"
                elif nxt == h.dst:
                    lab = "FAIL_RECONNECT_TARGET"
                else:
                    lab = "WRONG_CELL"
            elif i + 1 < len(g):
                n = g.iloc[i + 1]
                if n.t - h.t <= t_pp and n.src == h.dst and n.dst == h.src:
                    lab = "PING_PONG"
            out.append((run, h.t, h.src, h.dst, lab, "ho", fev))
    # TOO_LATE: a failure with no handover in the t_store before it, while a neighbour was stronger
    ho_t = {r: g.t.to_numpy() for r, g in ho.groupby("run")}
    for run, f, ev in fail.itertuples(index=False):
        h = ho_t.get(run, np.zeros(0))
        if np.any((h >= f - t_store) & (h <= f)):
            continue
        k = kpi_by_run.get(run)
        if k is None:
            continue
        m = k[(k.Timestamp < f) & (k.Timestamp >= f - look)]
        if not len(m):
            continue
        last = m.iloc[-1]
        nb_pci, nb_rsrp = last[C_NB[0][0]], last[C_NB[0][1]]
        srv_pci = last[C_SRV_PCI]
        if pd.notna(nb_rsrp) and nb_rsrp > last[C_SRV] and pd.notna(nb_pci) and pd.notna(srv_pci):
            out.append((run, float(last.Timestamp) + 1e-6, int(srv_pci), int(nb_pci), "TOO_LATE", "too_late", ev))
        else:
            out.append((run, float(last.Timestamp) + 1e-6, None if pd.isna(srv_pci) else int(srv_pci), None,
                        "FAIL_NO_STRONGER_NEIGHBOUR", "too_late", ev))
    s = pd.DataFrame(out, columns=["run", "t", "src", "dst", "label", "kind", "fail_event"])
    return s.sort_values(["run", "t"]).reset_index(drop=True)


# ------------------------------------------------------------------ features
def _stats(t: np.ndarray, y: np.ndarray, prefix: str, recent_s: float, t0: float) -> dict:
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    nan = float("nan")
    if not len(y):
        return {f"{prefix}_{s}": nan for s in ("last", "mean", "min", "max", "std", "slope", "slope_recent")}

    def slope(tt, yy):
        if len(yy) < 2 or np.ptp(tt) == 0:
            return nan
        tc = tt - tt.mean()
        return float(np.sum(tc * (yy - yy.mean())) / np.sum(tc * tc))
    r = t >= t0 - recent_s
    return {f"{prefix}_last": float(y[-1]), f"{prefix}_mean": float(y.mean()), f"{prefix}_min": float(y.min()),
            f"{prefix}_max": float(y.max()), f"{prefix}_std": float(y.std()), f"{prefix}_slope": slope(t, y),
            f"{prefix}_slope_recent": slope(t[r], y[r])}


def _heading(pos: pd.DataFrame) -> tuple[float, float]:
    pos = pos.dropna()
    if len(pos) < 2:
        return float("nan"), float("nan")
    (la0, lo0), (la1, lo1) = pos.iloc[0].to_numpy(), pos.iloc[-1].to_numpy()
    dy = la1 - la0
    dx = (lo1 - lo0) * math.cos(math.radians((la0 + la1) / 2))
    if dx == 0 and dy == 0:
        return float("nan"), float("nan")
    a = math.atan2(dy, dx)
    return math.sin(a), math.cos(a)


def build_features(samples: pd.DataFrame, df: pd.DataFrame, kpi: pd.DataFrame, ho: pd.DataFrame, fc,
                   columns: list[str]) -> pd.DataFrame:
    """Feature matrix in the reference predictor's column order (NaN where the real data has no counterpart)."""
    win, recent = float(fc.window_s), float(fc.slope_recent_s)
    cap, cwin, sp_look = float(fc.time_since_ho_cap_s), float(fc.ho_count_window_s), float(fc.speed_lookback_s)
    kpi_by_run = {r: g for r, g in kpi.groupby("run")}
    ho_t = {r: g.t.to_numpy() for r, g in ho.groupby("run")}
    gps = df[["run", "Timestamp", "GPS Speed (km/h)", "Lat", "Lon"]]
    gps_by_run = {r: g for r, g in gps.groupby("run")}
    rows = []
    for s in samples.itertuples(index=False):
        d: dict[str, float] = {}
        k = kpi_by_run.get(s.run)
        w = k[(k.Timestamp < s.t) & (k.Timestamp >= s.t - win)] if k is not None else None
        if w is not None and len(w):
            t = w.Timestamp.to_numpy(float)
            srv = {"l1": w[C_SRV_L1].to_numpy(float), "l3": w[C_SRV].to_numpy(float),
                   "sinr": w[C_SRV_SINR].to_numpy(float)}
            # neighbour series per PCI, ranked by the last reported RSRP (as the simulator ranks at the decision)
            series: dict[int, np.ndarray] = {}
            for pc, rc in C_NB:
                for idx, (p, v) in enumerate(zip(w[pc].to_numpy(), w[rc].to_numpy(float))):
                    if pd.notna(p) and not np.isnan(v):
                        series.setdefault(int(p), np.full(len(w), np.nan))[idx] = v
            last = {p: v[~np.isnan(v)][-1] for p, v in series.items()}
            ranked = sorted(series, key=lambda p: -last[p])
            for fn, y in srv.items():
                d.update(_stats(t, y, f"srv_{fn}", recent, s.t))
            for r in range(1, 5):
                y = series[ranked[r - 1]] if r <= len(ranked) else np.full(len(w), np.nan)
                d.update(_stats(t, y, f"nb{r}_l1", recent, s.t))
                d.update(_stats(t, y, f"nb{r}_l3", recent, s.t))
                d.update(_stats(t, np.full(len(w), np.nan), f"nb{r}_sinr", recent, s.t))
            tg = series.get(int(s.dst)) if s.dst is not None and not pd.isna(s.dst) else None
            tgy = tg if tg is not None else np.full(len(w), np.nan)
            d.update(_stats(t, tgy, "tgt_l1", recent, s.t))
            d.update(_stats(t, tgy, "tgt_l3", recent, s.t))
            d.update(_stats(t, np.full(len(w), np.nan), "tgt_sinr", recent, s.t))
            d.update(_stats(t, tgy - srv["l1"], "tgt_minus_srv_l1", recent, s.t))
            d.update(_stats(t, tgy - srv["l3"], "tgt_minus_srv_l3", recent, s.t))
            d.update(_stats(t, np.full(len(w), np.nan), "tgt_minus_srv_sinr", recent, s.t))
            if series:
                with np.errstate(all="ignore"):
                    best = np.nanmax(np.stack(list(series.values())), axis=0) - srv["l3"]
            else:
                best = np.full(len(w), np.nan)
            d.update(_stats(t, best, "best_margin_l3", recent, s.t))
            d["tgt_rank"] = float(ranked.index(int(s.dst)) + 1) if tg is not None else -1.0
        h = ho_t.get(s.run, np.zeros(0))
        prev = h[h < s.t - 1e-9]
        d["time_since_ho_s"] = min(s.t - prev[-1], cap) if len(prev) else cap
        d["n_ho_last_T"] = float(np.sum(prev >= s.t - cwin))
        g = gps_by_run.get(s.run)
        gw = g[(g.Timestamp <= s.t) & (g.Timestamp >= s.t - sp_look)] if g is not None else None
        sp = gw["GPS Speed (km/h)"].dropna() if gw is not None else pd.Series(dtype=float)
        d["speed_kmh"] = float(sp.iloc[-1]) if len(sp) else float("nan")
        d["heading_sin"], d["heading_cos"] = _heading(gw[["Lat", "Lon"]]) if gw is not None else (np.nan, np.nan)
        rows.append(d)
    F = pd.DataFrame(rows, index=samples.index)
    rename = {c: f"hist__{c}" for c in F.columns if c not in ("speed_kmh", "heading_sin", "heading_cos")}
    rename.update(speed_kmh="ue__speed_kmh", heading_sin="ue__heading_sin", heading_cos="ue__heading_cos")
    F = F.rename(columns=rename)
    F["ctx__mech_a3"], F["ctx__mech_cho"], F["ctx__mech_ltm"] = 1.0, 0.0, 0.0
    return F.reindex(columns=columns).astype(float)

"""Feature builders: Sun et al. snapshot, hand-made history statistics, handover history, context.

Window layout: W (N, T, 1+K, F) with cell 0 = serving, cells 1..K = strongest neighbours by L3 at the
decision instant; F = [L1 RSRP, L3 RSRP, SINR]; the last step is the decision instant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hosim.config import Cfg

F_NAMES = ("l1", "l3", "sinr")
L1, L3, SINR = 0, 1, 2
DT_S = 0.01                 # window sampling period (Phase-1 sim.time_step_ms)
CHUNK = 8192


def target_position(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Column of the handover target inside each window (-1 if it is not among the recorded cells)."""
    m = C == np.asarray(target)[:, None]
    pos = np.where(m.any(1), m.argmax(1), -1)
    return pos


def _gather(W: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """(N, T, F) series of the cell at column pos (NaN where pos == -1)."""
    out = np.take_along_axis(W, np.maximum(pos, 0)[:, None, None, None], axis=2)[:, :, 0, :].astype(np.float32)
    out[pos < 0] = np.nan
    return out


# ----------------------------------------------------------------------------- snapshot (Sun et al.)
def snapshot_features(W: np.ndarray, C: np.ndarray, s: pd.DataFrame, with_cell_ids: bool = False) -> pd.DataFrame:
    """The base paper's 9 feature types at the decision instant: serving/target RSRP and SINR, speed,
    direction (+ cell ids optionally). HO_start_distance is not available (positions are not recorded)."""
    pos = target_position(C, s.target.to_numpy())
    last = W[:, -1].astype(np.float32)                       # (N, 1+K, F)
    tgt = _gather(W[:, -1:], pos)[:, 0]                     # (N, F)
    f = pd.DataFrame({
        "S_RSRP": last[:, 0, L3], "T_RSRP": tgt[:, L3],
        "S_SINR": last[:, 0, SINR], "T_SINR": tgt[:, SINR],
        "V": s.speed_kmh.to_numpy(), "dir": np.degrees(s.heading_rad.to_numpy()) % 360,
    }, index=s.index)
    if with_cell_ids:
        f["connect_BS"] = s.serving.to_numpy()
        f["target_BS"] = s.target.to_numpy()
    return f


# ----------------------------------------------------------------------------- history statistics
def _slope(y: np.ndarray, axis: int = 1) -> np.ndarray:
    """Least-squares slope per second along `axis` (time); NaN-safe for all-NaN series."""
    n = y.shape[axis]
    t = (np.arange(n) - (n - 1) / 2) * DT_S
    shape = [1] * y.ndim
    shape[axis] = n
    t = t.reshape(shape)
    ym = np.nanmean(y, axis=axis, keepdims=True)
    return np.nansum(t * (y - ym), axis=axis) / np.sum(t * t)


def _stats(y: np.ndarray, prefix: str, n_last: int) -> dict[str, np.ndarray]:
    """y (N, T): last, mean, min, max, std, slope (full), slope (last n_last steps)."""
    with np.errstate(all="ignore"):
        return {f"{prefix}_last": y[:, -1], f"{prefix}_mean": np.nanmean(y, 1), f"{prefix}_min": np.nanmin(y, 1),
                f"{prefix}_max": np.nanmax(y, 1), f"{prefix}_std": np.nanstd(y, 1),
                f"{prefix}_slope": _slope(y), f"{prefix}_slope_recent": _slope(y[:, -n_last:])}


def history_features(W: np.ndarray, C: np.ndarray, s: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    hc = cfg.history_features
    n_last = int(round(min(hc.slope_windows_s) / DT_S))
    pos = target_position(C, s.target.to_numpy())
    parts = []
    for a in range(0, len(W), CHUNK):
        w = W[a:a + CHUNK].astype(np.float32)
        p = pos[a:a + CHUNK]
        d: dict[str, np.ndarray] = {}
        for k in range(w.shape[2]):                          # serving + ranked neighbours
            name = "srv" if k == 0 else f"nb{k}"
            for fi, fn in enumerate(F_NAMES):
                d.update(_stats(w[:, :, k, fi], f"{name}_{fn}", n_last))
        tg = _gather(w, p)
        for fi, fn in enumerate(F_NAMES):
            d.update(_stats(tg[:, :, fi], f"tgt_{fn}", n_last))
        for fi, fn in ((L1, "l1"), (L3, "l3"), (SINR, "sinr")):     # target - serving trends
            d.update(_stats(tg[:, :, fi] - w[:, :, 0, fi], f"tgt_minus_srv_{fn}", n_last))
        best = np.max(w[:, :, 1:, L3], axis=2) - w[:, :, 0, L3]     # best-neighbour margin (L3)
        d.update(_stats(best, "best_margin_l3", n_last))
        d["tgt_rank"] = p.astype(float)
        parts.append(pd.DataFrame(d))
    out = pd.concat(parts, ignore_index=True)
    out.index = s.index
    return out


def ho_history_features(s: pd.DataFrame, raw: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """Time since this UE's last handover execution and the number of executions in the last T s,
    using only events strictly before the decision instant."""
    hc = cfg.history_features
    cap, win = float(hc.time_since_ho_cap_s), float(hc.ho_count_window_s)
    ho = raw[raw.event == "HO_EXEC"]
    key = lambda df: df.source + ":" + df.episode_id.astype(str) + ":" + df.ue.astype(str)
    times = {k: np.sort(g.t_s.to_numpy()) for k, g in ho.groupby(key(ho))}
    since = np.full(len(s), cap)
    count = np.zeros(len(s))
    for i, (k, t) in enumerate(zip(key(s), s.t_s.to_numpy())):
        h = times.get(k)
        if h is None:
            continue
        j = np.searchsorted(h, t - 1e-9)                    # events strictly before t
        if j:
            since[i] = min(t - h[j - 1], cap)
            count[i] = j - np.searchsorted(h, t - win - 1e-9)
    return pd.DataFrame({"time_since_ho_s": since, "n_ho_last_T": count}, index=s.index)


# ----------------------------------------------------------------------------- context
def context_features(s: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Mechanism one-hot + all mechanism parameters (0 where the parameter belongs to another mechanism).
    Pass the training columns to get the same layout for other splits."""
    f = pd.get_dummies(s.mechanism, prefix="mech").astype(float)
    for c in [c for c in s.columns if c.startswith("p_")]:
        f[c] = s[c].fillna(0.0).to_numpy()
    if columns is not None:
        f = f.reindex(columns=columns, fill_value=0.0)
    return f


def drop_constant(train: pd.DataFrame) -> list[str]:
    return [c for c in train.columns if train[c].nunique(dropna=False) > 1]

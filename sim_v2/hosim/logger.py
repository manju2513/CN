"""Event log, measurement history and decision-point windows.

Event types (one row each: time, UE, event, optional fields):

  ATTEMPT      decision point: handover procedure starts (A3: measurement report; CHO/LTM: first
               candidate preparation). Fields: source, target, attempt_id, mechanism, params, candidates
  PREP         CHO/LTM: another candidate prepared within an open attempt (decision point)
  LTM_SWITCH   LTM: network cell-switch decision (decision point)
  HO_COMMAND   command delivered to the UE (attempt_id)
  HO_EXEC      UE starts execution (detaches from source; interruption starts) (decision point)
  HO_COMPLETE  execution succeeded; serving := target
  HOF          execution failed (target SINR below threshold); fields: reest_cell
  RLF          radio link failure in the serving cell; fields: attempt_id (attempt in progress
               or -1), reest_cell (also recorded as a dataset sample)
  REEST        re-establishment complete; serving := reest_cell
  ATTEMPT_RELEASED  CHO/LTM: last candidate released without execution

`HistoryBuffer` keeps the last `history_window_s` of L1 / L3 RSRP and SINR for every (UE, cell).
`DecisionRecorder` snapshots, at every decision event, the window of the serving cell and the
top-K neighbours (by current L3) together with UE kinematics and mechanism parameters. Labels
are attached after the run (`attach_labels`).

Optional periodic snapshots (logging.periodic.interval_s, off by default; Phase-2 Task B): every
interval, for every connected UE with ue % ue_stride == 0, the same window, average-pooled in time by
`downsample` (blocks end at the snapshot instant). They do not change the simulation or the decision
samples; `periodic_labels` attaches the time of the UE's next link failure (RLF or HOF).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

EVENT_COLUMNS = ["t_s", "ue", "event", "source", "target", "attempt_id", "reest_cell", "mechanism"]
FEATURES = ("l1_rsrp_dBm", "l3_rsrp_dBm", "sinr_dB")


class EventLog:
    def __init__(self):
        self.rows: list[dict[str, Any]] = []

    def add(self, t_s: float, ue: int, event: str, **fields: Any) -> None:
        row = {"t_s": float(t_s), "ue": int(ue), "event": event, "source": -1, "target": -1,
               "attempt_id": -1, "reest_cell": -1, "mechanism": ""}
        row.update(fields)
        self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=EVENT_COLUMNS)
        df = pd.DataFrame(self.rows)
        for c in ("ue", "source", "target", "attempt_id", "reest_cell"):
            df[c] = df[c].astype(int)
        return df

    def __len__(self) -> int:
        return len(self.rows)


class HistoryBuffer:
    """Ring buffer (n_steps, n_features, U, B) of the most recent measurements."""

    def __init__(self, n_steps: int, n_ues: int, n_cells: int):
        self.n = int(n_steps)
        self.buf = np.full((self.n, len(FEATURES), n_ues, n_cells), np.nan, np.float32)
        self.idx = 0          # next write position
        self.count = 0

    def push(self, l1: np.ndarray, l3: np.ndarray, sinr: np.ndarray) -> None:
        self.buf[self.idx, 0], self.buf[self.idx, 1], self.buf[self.idx, 2] = l1, l3, sinr
        self.idx = (self.idx + 1) % self.n
        self.count = min(self.count + 1, self.n)

    def window(self, ue: int, cells: np.ndarray) -> np.ndarray:
        """Chronological window (n_steps, len(cells), n_features); NaN where not yet filled."""
        w = self.buf[:, :, ue, :][:, :, cells]                  # (T, F, C), ring order
        w = np.roll(w, -self.idx, axis=0)                       # oldest first
        return np.transpose(w, (0, 2, 1))


class DecisionRecorder:
    def __init__(self, cfg, n_ues: int, n_cells: int, dt_s: float):
        lg = cfg.logging
        self.decision_events = set(lg.decision_events)
        self.k = int(lg.top_k_neighbours)
        self.n_steps = int(round(float(lg.history_window_s) / dt_s))
        self.dtype = np.dtype(lg.window_dtype)
        self.history = HistoryBuffer(self.n_steps, n_ues, n_cells)
        self.rows: list[dict[str, Any]] = []
        self.windows: list[np.ndarray] = []
        self.cells: list[np.ndarray] = []
        self._seen = 0
        pc = lg.get("periodic") or {}
        self.p_interval = pc.get("interval_s")
        self.p_stride = int(pc.get("ue_stride", 1) or 1)
        self.p_down = int(pc.get("downsample", 1) or 1)
        self.p_from = float(pc.get("start_s", 0.0) or 0.0)
        self.p_next = self.p_from
        self.p_rows: list[dict[str, Any]] = []
        self.p_windows: list[np.ndarray] = []
        self.p_cells: list[np.ndarray] = []

    def _cells(self, l3_ue: np.ndarray, serving: int) -> np.ndarray:
        order = np.argsort(-l3_ue)
        nbrs = order[order != serving][: self.k]
        return np.concatenate([[serving], nbrs]).astype(np.int16)

    def _capture_periodic(self, sim) -> None:
        t = sim.t_s
        if self.p_interval is None or t < self.p_next - 1e-9:
            return
        self.p_next = round(t + float(self.p_interval), 9)
        mob = sim.scene.mobility
        l3 = sim.scene.meas.l3_dBm
        conn = sim.connected
        T = self.n_steps - self.n_steps % self.p_down
        for ue in range(0, sim.n_ues, self.p_stride):
            if not conn[ue]:
                continue
            serving = int(sim.serving[ue])
            cells = self._cells(l3[ue], serving)
            w = self.history.window(ue, cells)[-T:]
            w = w.reshape(T // self.p_down, self.p_down, *w.shape[1:]).mean(axis=1)
            self.p_windows.append(w.astype(self.dtype))
            self.p_cells.append(cells)
            params = sim.mechanism.get_params(serving)
            self.p_rows.append({
                "t_s": t, "ue": ue, "mechanism": sim.mechanism.name, "serving": serving,
                "speed_kmh": float(mob.speed_kmh[ue]), "heading_rad": float(mob.heading[ue]),
                "mobility_model": int(mob.model[ue]), "window_valid_steps": int(self.history.count),
                "t310_running": bool(sim.rlm.t310_running[ue]),
                **{f"p_{k}": float(v) for k, v in params.items()},
            })

    def capture(self, sim) -> None:
        """Snapshot windows for the decision events logged since the last call."""
        rows = sim.log.rows
        mob = sim.scene.mobility
        l3 = sim.scene.meas.l3_dBm
        for ev in rows[self._seen:]:
            if ev["event"] not in self.decision_events:
                continue
            ue = ev["ue"]
            serving = ev["source"] if ev["source"] >= 0 else int(sim.serving[ue])
            cells = self._cells(l3[ue], serving)
            self.windows.append(self.history.window(ue, cells).astype(self.dtype))
            self.cells.append(cells)
            params = ev.get("params") or sim.mechanism.get_params(serving)
            self.rows.append({
                "t_s": ev["t_s"], "ue": ue, "event": ev["event"], "mechanism": sim.mechanism.name,
                "attempt_id": ev["attempt_id"], "serving": serving, "target": ev["target"],
                "candidates": json.dumps([int(c) for c in (ev.get("candidates") or [])]),
                "speed_kmh": float(mob.speed_kmh[ue]), "speed_now_mps": float(mob.speed_mps[ue]),
                "heading_rad": float(mob.heading[ue]), "mobility_model": int(mob.model[ue]),
                "window_valid_steps": int(self.history.count),
                **{f"p_{k}": float(v) for k, v in params.items()},
            })
        self._seen = len(rows)
        self._capture_periodic(sim)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        n_c = self.k + 1
        if not self.windows:
            return (np.zeros((0, self.n_steps, n_c, len(FEATURES)), self.dtype), np.zeros((0, n_c), np.int16))
        cells = [np.pad(c, (0, n_c - len(c)), constant_values=-1) for c in self.cells]
        wins = [np.pad(w, ((0, 0), (0, n_c - w.shape[1]), (0, 0)), constant_values=np.nan) for w in self.windows]
        return np.stack(wins), np.stack(cells)

    def periodic_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.p_rows)

    def periodic_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        n_c = self.k + 1
        if not self.p_windows:
            T = self.n_steps // self.p_down
            return np.zeros((0, T, n_c, len(FEATURES)), self.dtype), np.zeros((0, n_c), np.int16)
        cells = [np.pad(c, (0, n_c - len(c)), constant_values=-1) for c in self.p_cells]
        wins = [np.pad(w, ((0, 0), (0, n_c - w.shape[1]), (0, 0)), constant_values=np.nan) for w in self.p_windows]
        return np.stack(wins), np.stack(cells)


def periodic_labels(samples: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Next link failure (RLF or HOF) of the same UE strictly after each periodic snapshot:
    next_failure_t_s (NaN if none before the end of the episode), next_failure_event, next_failure_attempt."""
    out = samples.copy()
    out["next_failure_t_s"] = np.nan
    out["next_failure_event"] = ""
    out["next_failure_attempt"] = -1
    if not len(samples):
        return out
    fail = events[events.event.isin(["RLF", "HOF"])].sort_values("t_s")
    for ue, g in fail.groupby("ue"):
        rows = np.flatnonzero(out.ue.to_numpy() == ue)
        if not rows.size:
            continue
        ts = g.t_s.to_numpy()
        j = np.searchsorted(ts, out.t_s.to_numpy()[rows] + 1e-9)      # strictly after the snapshot
        ok = j < len(ts)
        r, jj = rows[ok], j[ok]
        out.iloc[r, out.columns.get_loc("next_failure_t_s")] = ts[jj]
        out.iloc[r, out.columns.get_loc("next_failure_event")] = g.event.to_numpy()[jj]
        out.iloc[r, out.columns.get_loc("next_failure_attempt")] = g.attempt_id.to_numpy()[jj]
    return out


def attach_labels(samples: pd.DataFrame, attempts: pd.DataFrame, rlfs: pd.DataFrame) -> pd.DataFrame:
    """Attach outcomes after the run.

    attempt_label: MRO label of the sample's attempt ("NONE" if it belongs to no attempt)
    rlf_label:     RLF class (labeling.label_rlfs) for RLF samples, "" otherwise
    label:         attempt_label for decision events, rlf_label for RLF samples
    """
    s = samples.copy()
    if not len(s):
        return s.assign(attempt_label=[], rlf_label=[], label=[])
    lab = attempts.set_index("attempt_id").label if len(attempts) else pd.Series(dtype=object)
    s["attempt_label"] = s.attempt_id.map(lab).fillna("NONE")
    s["rlf_label"] = ""
    m = (s.event == "RLF").to_numpy()
    if len(rlfs) and m.any():
        key = rlfs.set_index(["ue", "t_s"]).label.to_dict()
        s.loc[m, "rlf_label"] = [key.get((u, t), "NONE") for u, t in zip(s.ue[m], s.t_s[m])]
    s["label"] = np.where(m, s.rlf_label, s.attempt_label)
    # [sim-v2] extra outcome columns (existing columns unchanged):
    #   attempt_coverage  AVOIDABLE / MARGINAL / UNAVOIDABLE for TOO_LATE-type attempts, "" otherwise
    #   attempt_origin    "trigger" (real decision point) or "ltm_kept_candidates" (auto-opened after an LTM switch)
    #   rlf_coverage      coverage class of the RLF for RLF samples, "" otherwise
    if len(attempts) and "rlf_coverage_class" in attempts:
        a = attempts.set_index("attempt_id")
        s["attempt_coverage"] = s.attempt_id.map(a.rlf_coverage_class).fillna("")
        s["attempt_origin"] = s.attempt_id.map(a.origin).fillna("")
    else:
        s["attempt_coverage"], s["attempt_origin"] = "", ""
    s["rlf_coverage"] = ""
    if len(rlfs) and m.any() and "coverage_class" in rlfs:
        key = rlfs.set_index(["ue", "t_s"]).coverage_class.to_dict()
        s.loc[m, "rlf_coverage"] = [key.get((u, t), "") for u, t in zip(s.ue[m], s.t_s[m])]
    return s

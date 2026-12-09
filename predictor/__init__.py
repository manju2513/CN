"""Calibrated handover failure-type predictor (Phase 2, Task A), independent of the training code.

    from predictor import load
    p = load("models/phase2_predictor")
    proba = p.predict_proba(window, context)          # one sample  -> (5,)
    proba = p.predict_proba(windows, contexts)        # a batch     -> (N, 5)
    p.classes                                         # SUCCESS, PING_PONG, TOO_LATE, TOO_EARLY, WRONG_CELL
    p.decide(proba)                                   # cost-optimal class index (Bayes decision)

window: (T, 1+K, 3) float array or (N, T, 1+K, 3) with T >= the model's window (last steps used), sampled
every 10 ms, the last step being the decision instant; cell 0 = serving cell, cells 1..K = strongest
neighbours by L3 RSRP at the decision instant (K = 4); features [L1 RSRP dBm, L3 RSRP dBm, SINR dB].
NaN marks a missing measurement.

context: a dict (one sample) or a list of dicts / a pandas DataFrame (batch) with
  mechanism          "a3" | "cho" | "ltm"
  target_col         column of the handover target inside the window (-1 if it is not among the cells)
  speed_kmh, heading_rad
  p_<name>           the mechanism's parameters (as in the dataset: p_a3_offset_dB, p_time_to_trigger_ms, ...);
                     parameters of other mechanisms may be omitted (treated as 0, as in training)
  time_since_ho_s    optional: time since the UE's last handover execution (default: cap = no recent handover)
  n_ho_last_T        optional: handover executions in the last T s (default 0)
  attempt_origin     optional: "trigger" (default; opened by a measurement event) or "ltm_kept_candidates"
                     (opened automatically after an LTM switch); used only by models with the ctx__ltm_kept input
Requires numpy and xgboost only.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["load", "Predictor"]

_F_NAMES = ("l1", "l3", "sinr")
_L1, _L3, _SINR = 0, 1, 2


def _num(v) -> float:
    """Missing / None / NaN parameter -> 0 (a parameter of another mechanism, as in training)."""
    return 0.0 if v is None or v != v else float(v)


def _opt(v, default: float) -> float:
    """Optional input: missing / None / NaN (e.g. an empty DataFrame cell) -> default."""
    return default if v is None or v != v else float(v)


def _slope(y: np.ndarray, dt: float) -> np.ndarray:
    n = y.shape[1]
    t = ((np.arange(n) - (n - 1) / 2) * dt)[None, :]
    ym = np.nanmean(y, axis=1, keepdims=True)
    return np.nansum(t * (y - ym), axis=1) / np.sum(t * t)


def _stats(y: np.ndarray, prefix: str, n_last: int, dt: float, d: dict) -> None:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN series (target not reported)
        d[f"{prefix}_last"] = y[:, -1]
        d[f"{prefix}_mean"] = np.nanmean(y, 1)
        d[f"{prefix}_min"] = np.nanmin(y, 1)
        d[f"{prefix}_max"] = np.nanmax(y, 1)
        d[f"{prefix}_std"] = np.nanstd(y, 1)
        d[f"{prefix}_slope"] = _slope(y, dt)
        d[f"{prefix}_slope_recent"] = _slope(y[:, -n_last:], dt)


def history_features(W: np.ndarray, target_col: np.ndarray, n_last: int, dt: float) -> dict[str, np.ndarray]:
    """Per-cell / target / margin statistics over the window (same definitions as the training features)."""
    W = W.astype(np.float32)
    d: dict[str, np.ndarray] = {}
    for k in range(W.shape[2]):
        name = "srv" if k == 0 else f"nb{k}"
        for fi, fn in enumerate(_F_NAMES):
            _stats(W[:, :, k, fi], f"{name}_{fn}", n_last, dt, d)
    pos = np.asarray(target_col, int)
    tg = np.take_along_axis(W, np.maximum(pos, 0)[:, None, None, None], axis=2)[:, :, 0, :].copy()
    tg[pos < 0] = np.nan
    for fi, fn in enumerate(_F_NAMES):
        _stats(tg[:, :, fi], f"tgt_{fn}", n_last, dt, d)
    for fi, fn in ((_L1, "l1"), (_L3, "l3"), (_SINR, "sinr")):
        _stats(tg[:, :, fi] - W[:, :, 0, fi], f"tgt_minus_srv_{fn}", n_last, dt, d)
    with np.errstate(all="ignore"):
        best = np.max(W[:, :, 1:, _L3], axis=2) - W[:, :, 0, _L3]
    _stats(best, "best_margin_l3", n_last, dt, d)
    d["tgt_rank"] = pos.astype(float)
    return d


class Predictor:
    def __init__(self, spec: dict[str, Any], booster):
        self.spec = spec
        self.classes: list[str] = list(spec["classes"])
        self.columns: list[str] = list(spec["feature_columns"])
        self.cost = np.asarray(spec["cost_matrix"], float)
        cal = spec["calibration"]
        self._T = float(cal["T"])
        self._b = np.asarray(cal["b"], float)
        fc = spec["features"]
        self._steps = int(fc["window_steps"])
        self._n_last = int(fc["n_last_steps"])
        self._dt = float(fc["dt_s"])
        self._n_cells = int(fc["n_cells"])
        self._ho_cap = float(fc["time_since_ho_cap_s"])
        self._booster = booster
        self._n_trees_rounds = int(spec["best_iteration"]) + 1       # early-stopped model: rounds 0..best

    # ------------------------------------------------------------------ inputs
    def _contexts(self, context) -> list[Mapping[str, Any]]:
        if isinstance(context, Mapping):
            return [context]
        if hasattr(context, "to_dict") and hasattr(context, "columns"):       # pandas DataFrame
            return context.to_dict("records")
        return list(context)

    def features(self, windows: np.ndarray, context) -> np.ndarray:
        W = np.asarray(windows, np.float32)
        single = W.ndim == 3
        if single:
            W = W[None]
        if W.ndim != 4 or W.shape[3] != 3:
            raise ValueError(f"windows must be (T, cells, 3) or (N, T, cells, 3), got {np.shape(windows)}")
        if W.shape[1] < self._steps:
            raise ValueError(f"window has {W.shape[1]} steps, the model needs {self._steps}")
        if W.shape[2] != self._n_cells:
            raise ValueError(f"window has {W.shape[2]} cells, the model needs {self._n_cells} (serving + top-K)")
        W = W[:, -self._steps:]
        ctx = self._contexts(context)
        if len(ctx) != len(W):
            raise ValueError(f"{len(W)} windows but {len(ctx)} contexts")
        d = history_features(W, np.array([int(c["target_col"]) for c in ctx]), self._n_last, self._dt)
        cols = {f"hist__{k}": v for k, v in d.items()}
        cols["hist__time_since_ho_s"] = np.array([_opt(c.get("time_since_ho_s"), self._ho_cap) for c in ctx])
        cols["hist__n_ho_last_T"] = np.array([_opt(c.get("n_ho_last_T"), 0.0) for c in ctx])
        cols["ue__speed_kmh"] = np.array([float(c["speed_kmh"]) for c in ctx])
        hd = np.array([float(c["heading_rad"]) for c in ctx])
        cols["ue__heading_sin"], cols["ue__heading_cos"] = np.sin(hd), np.cos(hd)
        mechs = {c["mechanism"] for c in ctx}
        unknown = mechs - set(self.spec["mechanisms"])
        if unknown:
            raise ValueError(f"unknown mechanism(s) {sorted(unknown)}")
        X = np.empty((len(W), len(self.columns)), np.float32)
        for j, name in enumerate(self.columns):
            if name in cols:
                X[:, j] = cols[name]
            elif name.startswith("ctx__mech_"):
                X[:, j] = [float(c["mechanism"] == name[len("ctx__mech_"):]) for c in ctx]
            elif name.startswith("ctx__p_"):
                key = name[len("ctx__"):]
                X[:, j] = [_num(c.get(key)) for c in ctx]
            elif name == "ctx__ltm_kept":
                X[:, j] = [float(c.get("attempt_origin") == "ltm_kept_candidates") for c in ctx]
            else:
                raise KeyError(f"no input for feature {name}")
        return X

    # ------------------------------------------------------------------ outputs
    def predict_proba(self, windows: np.ndarray, context) -> np.ndarray:
        """Calibrated class probabilities, (n_classes,) for one sample or (N, n_classes) for a batch."""
        single = np.asarray(windows).ndim == 3
        X = self.features(windows, context)
        p = self._booster.inplace_predict(X, iteration_range=(0, self._n_trees_rounds))
        z = np.log(np.clip(p, 1e-12, 1.0)) / self._T + self._b
        z -= z.max(axis=1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(axis=1, keepdims=True)
        return q[0] if single else q

    def decide(self, proba: np.ndarray) -> np.ndarray:
        """Class index minimising the expected cost (rows of the cost matrix = true class)."""
        return np.argmin(np.asarray(proba) @ self.cost, axis=-1)


def load(path: str | pathlib.Path) -> Predictor:
    """Load a predictor directory written by scripts/phase2_export_predictor.py (predictor.json + model file)."""
    import xgboost as xgb
    path = pathlib.Path(path)
    spec = json.loads((path / "predictor.json").read_text(encoding="utf-8"))
    booster = xgb.Booster()
    booster.load_model(str(path / spec["model_file"]))
    booster.set_param({"nthread": 1})
    return Predictor(spec, booster)

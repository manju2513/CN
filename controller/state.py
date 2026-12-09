"""State builder: predictor probabilities + measurement summary + context, standardised with training stats.

Per-UE state (one decision request), in this order (names in `StateBuilder.names`):
  p_SUCCESS .. p_WRONG_CELL          calibrated predictor probabilities (omitted when use_predictor = false)
  serv_l3, nb_l3, serv_sinr, nb_sinr serving and best-neighbour (column 1) L3 RSRP / SINR at the decision instant
  d_serv_l3 .. d_margin              least-squares slope (per s) over the last trend_window_s of serving L3,
                                     neighbour L3, serving SINR, and margin (neighbour L3 - serving L3)
  speed_kmh, time_since_ho_s, n_ho_window
  mech_a3, mech_cho, mech_ltm        mechanism one-hot
  param_*                            current values of the controlled parameters, scaled to [0, 1] on their ranges
  load                               UEs connected to the serving cell / all UEs (cell-load indicator)
Per-cell state: the mean of the per-UE states of the cell's connected UEs (zeros if none), with load = the
cell's share of UEs and the cell's own parameters.

Normaliser: mean / std fitted ONCE on states from training-side episodes, then frozen; transform() before
fit() raises, and later batches never change the statistics.
"""

from __future__ import annotations

import numpy as np
import torch

from controller.actions import ActionSpace
from controller.predictors import CLASSES

MECHS = ["a3", "cho", "ltm"]


class Normalizer:
    def __init__(self, std_floor: float):
        self.std_floor = float(std_floor)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @property
    def fitted(self) -> bool:
        return self.mean is not None

    def fit(self, X: np.ndarray) -> "Normalizer":
        if self.fitted:
            raise RuntimeError("normaliser already fitted (statistics are frozen)")
        X = np.asarray(X, np.float64)
        self.mean = X.mean(axis=0).astype(np.float32)
        self.std = np.maximum(X.std(axis=0), self.std_floor).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("normaliser not fitted: fit it on training-side states first")
        return ((np.asarray(X, np.float32) - self.mean) / self.std).astype(np.float32)

    def transform_torch(self, X: torch.Tensor) -> torch.Tensor:
        return (X - torch.from_numpy(self.mean)) / torch.from_numpy(self.std)

    def to_dict(self) -> dict:
        return {"std_floor": self.std_floor, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        n = cls(d["std_floor"])
        n.mean, n.std = np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32)
        return n


def _slope(y: np.ndarray, dt: float) -> float:
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return 0.0
    t = np.arange(len(y))[ok] * dt
    yy = y[ok]
    tc = t - t.mean()
    return float((tc * (yy - yy.mean())).sum() / max((tc * tc).sum(), 1e-12))


class StateBuilder:
    def __init__(self, p3, actions: ActionSpace, predictor=None, dt_s: float = 0.01, shape_only: bool = False):
        """shape_only: names / dim only (no predictor loaded); building states then fails."""
        st = p3.state
        self.use_predictor = bool(st.use_predictor)
        self.predictor = predictor if self.use_predictor else None
        if self.use_predictor and predictor is None and not shape_only:
            raise ValueError("use_predictor is true but no predictor was given")
        self.actions = actions
        self.n_trend = max(2, int(round(float(st.trend_window_s) / dt_s)))
        self.dt = dt_s
        self.tsh_cap = float(st.time_since_ho_cap_s)
        self.norm = Normalizer(float(st.normalizer.std_floor))
        self.names = (([f"p_{c}" for c in CLASSES] if self.use_predictor else [])
                      + ["serv_l3", "nb_l3", "serv_sinr", "nb_sinr", "d_serv_l3", "d_nb_l3", "d_serv_sinr",
                         "d_margin", "speed_kmh", "time_since_ho_s", "n_ho_window"]
                      + [f"mech_{m}" for m in MECHS] + [f"param_{p}" for p in actions.params] + ["load"])
        self.dim = len(self.names)

    # ---------------------------------------------------------------- raw (unnormalised) features
    def _other(self, r: dict) -> np.ndarray:
        W = np.asarray(r["window"], np.float64)
        last = W[-1]
        tr = W[-self.n_trend:]
        serv_l3, nb_l3 = tr[:, 0, 1], tr[:, 1, 1]
        f = [last[0, 1], last[1, 1], last[0, 2], last[1, 2],
             _slope(serv_l3, self.dt), _slope(nb_l3, self.dt), _slope(tr[:, 0, 2], self.dt),
             _slope(nb_l3 - serv_l3, self.dt),
             r["speed_kmh"], min(r["time_since_ho_s"], self.tsh_cap), r["n_ho_window"]]
        f += [float(r["mechanism"] == m) for m in MECHS]
        f += list(self.actions.normalised(r["params"], r.get("max_candidates", 0)))
        f.append(r["n_ues_cell"] / max(r["n_ues"], 1))
        return np.nan_to_num(np.asarray(f, np.float32), nan=0.0)

    def raw_ue(self, reqs: list[dict], probs: np.ndarray | None = None) -> np.ndarray:
        if not reqs:
            return np.zeros((0, self.dim), np.float32)
        other = np.stack([self._other(r) for r in reqs])
        if not self.use_predictor:
            return other
        if probs is None:
            probs = self.predictor.predict_proba_requests(reqs)
        return np.concatenate([np.asarray(probs, np.float32), other], axis=1)

    def raw_cell(self, reqs: list[dict]) -> np.ndarray:
        """Per-cell requests (each with its UEs' sub-requests) -> (n_cells, dim)."""
        all_ues = [u for r in reqs for u in r["ues"]]
        X = self.raw_ue(all_ues)
        out, i = np.zeros((len(reqs), self.dim), np.float32), 0
        for j, r in enumerate(reqs):
            n = len(r["ues"])
            if n:
                out[j] = X[i:i + n].mean(axis=0)
            i += n
            p0 = len(CLASSES) if self.use_predictor else 0
            out[j, p0 + 11:p0 + 14] = [float(r["mechanism"] == m) for m in MECHS]
            k = p0 + 14
            out[j, k:k + self.actions.dim] = self.actions.normalised(r["params"], 0)
            out[j, -1] = r["n_ues_cell"] / max(r["n_ues"], 1)
        return out

    def raw(self, reqs: list[dict], mode: str) -> np.ndarray:
        return self.raw_ue(reqs) if mode == "per_ue_event" else self.raw_cell(reqs)

    # ---------------------------------------------------------------- normalised
    def __call__(self, reqs: list[dict], mode: str = "per_ue_event") -> np.ndarray:
        return self.norm.transform(self.raw(reqs, mode))

    def torch_state(self, reqs: list[dict]) -> torch.Tensor:
        """Per-UE state as a tensor with the predictor in the graph (Phase 4: gradients reach the predictor
        when it is unfrozen). Same values as __call__ for a frozen predictor."""
        other = torch.from_numpy(np.stack([self._other(r) for r in reqs]))
        if self.use_predictor:
            from controller.predictors import _ctx_dict
            x, c = self.predictor.prepare(np.stack([r["window"] for r in reqs]), [_ctx_dict(r) for r in reqs])
            probs = self.predictor(x, c).exp()
            other = torch.cat([probs.float(), other], dim=1)
        return self.norm.transform_torch(other)

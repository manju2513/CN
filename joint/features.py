"""Predictor inputs <-> controller states.

1. `FeatureStateBuilder` (rollout workers): the Phase 3 state builder, but `raw()` also returns the scaled predictor
   inputs (the MLP's 181 features after its scaler) after the state columns, and its normaliser transforms the
   state columns only. With `run_episode(..., store_raw_state=True)` every Transition.raw then holds
   [raw state | predictor inputs], so the learner can recompute the predictor's probabilities, with gradients,
   for any replayed transition (E2E) instead of using the probabilities stored at collection time.
2. `states_from_rows` (DW / ALT): controller states for Phase 2 labelled rows. Every non-predictor state feature
   is one of the predictor's own history / context features (same windows, same definitions; checked against
   StateBuilder in tests_phase4/test_joint_features.py), except the cell load, which Phase 2 rows do not have
   (config joint.load_feature).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from controller.predictors import CLASSES, _ctx_dict
from controller.state import MECHS, StateBuilder

P = len(CLASSES)

# StateBuilder "other" features (in order) -> the predictor feature that holds the same value
OTHER_FROM_FEATURES = [
    ("serv_l3", "hist__srv_l3_last"), ("nb_l3", "hist__nb1_l3_last"),
    ("serv_sinr", "hist__srv_sinr_last"), ("nb_sinr", "hist__nb1_sinr_last"),
    ("d_serv_l3", "hist__srv_l3_slope_recent"), ("d_nb_l3", "hist__nb1_l3_slope_recent"),
    ("d_serv_sinr", "hist__srv_sinr_slope_recent"),
    ("d_margin", ("hist__nb1_l3_slope_recent", "hist__srv_l3_slope_recent")),   # slope is linear: nb1 - serving
    ("speed_kmh", "ue__speed_kmh"), ("time_since_ho_s", "hist__time_since_ho_s"),
    ("n_ho_window", "hist__n_ho_last_T"),
]


class HeadNormalizer:
    """Wraps a fitted Normalizer: transform() uses the first `dim` columns (the state) and drops the rest."""

    def __init__(self, inner, dim: int):
        self.inner, self.dim = inner, int(dim)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.inner.transform(np.asarray(X)[:, : self.dim])

    def transform_torch(self, X: torch.Tensor) -> torch.Tensor:
        return self.inner.transform_torch(X[:, : self.dim])

    def __getattr__(self, k):
        return getattr(self.inner, k)


class FeatureStateBuilder(StateBuilder):
    """raw() -> [raw state (dim) | scaled predictor inputs (n_features)]; probabilities come from those inputs."""

    def __init__(self, p3, actions, predictor):
        super().__init__(p3, actions, predictor)
        assert self.use_predictor and predictor is not None
        self.n_features = len(predictor.scaler.mean)

    def set_normalizer(self, norm) -> None:
        self.norm = HeadNormalizer(norm, self.dim)

    def raw_ue(self, reqs: list[dict], probs=None) -> np.ndarray:
        if not reqs:
            return np.zeros((0, self.dim + self.n_features), np.float32)
        other = np.stack([self._other(r) for r in reqs])
        x, _ = self.predictor.prepare(np.stack([r["window"] for r in reqs]), [_ctx_dict(r) for r in reqs])
        with torch.no_grad():
            p = self.predictor(x).exp().numpy().astype(np.float32)
        return np.concatenate([p, other, x.numpy()], axis=1)

    def raw(self, reqs: list[dict], mode: str) -> np.ndarray:
        if mode != "per_ue_event":
            raise ValueError("joint training supports per_ue_event control only")
        return self.raw_ue(reqs)


def other_from_rows(F: pd.DataFrame, actions, load_value: float, max_candidates: int = 0) -> np.ndarray:
    """Raw (unnormalised) non-predictor state columns for Phase 2 rows (predictor features, raw scale).
    max_candidates: the CHO / LTM max-candidates value of the rows (not a predictor feature; config
    joint.rows_max_candidates: Phase 2 never randomised it, so every row ran the simulator default)."""
    def col(c):
        if isinstance(c, tuple):
            return F[c[0]].to_numpy(np.float64) - F[c[1]].to_numpy(np.float64)
        return F[c].to_numpy(np.float64)
    cols = [np.nan_to_num(col(c), nan=0.0) for _, c in OTHER_FROM_FEATURES]
    cols += [F[f"ctx__mech_{m}"].to_numpy(np.float64) for m in MECHS]
    cols_p = [p for p in actions.params if p != "max_candidates"]
    params = [{p: float(v) for p, v in zip(cols_p, vals)}
              for vals in F[[f"ctx__p_{p}" for p in cols_p]].to_numpy(np.float64)]
    pn = (np.stack([actions.normalised(d, int(max_candidates)) for d in params]) if params
          else np.zeros((0, actions.dim)))
    out = np.column_stack(cols + [pn, np.full(len(F), float(load_value))])
    return out.astype(np.float32)


def states_from_rows(probs: torch.Tensor, other_raw: np.ndarray, norm) -> torch.Tensor:
    """Normalised controller states [probs | other] (probs may carry gradients)."""
    return norm.transform_torch(torch.cat([probs.float(), torch.from_numpy(other_raw)], dim=1))


def load_column(norm_dict: dict) -> float:
    """Raw cell-load value used for Phase 2 rows: the controller normaliser's mean of the load column (-> 0)."""
    return float(norm_dict["mean"][-1])

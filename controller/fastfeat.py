"""Faster, bit-identical computation of the Phase 2 predictor's history features (predictor.history_features).

The original computes 7 NaN-aware statistics separately for each of ~35 series per call; at Phase 3 decision
points a call holds only a few requests, so the Python / numpy call overhead dominates (~20 % of an episode).
Here all series are stacked and each statistic is computed once. The arithmetic is the same element-wise
operations along the same time axis (each series is made contiguous, as the original's slices are reduced
along their own axis), and tests_phase3 checks the outputs are identical to the original on real windows.
Phase 2's code and model files are not modified: controller.predictors installs this function into the
`predictor` module of the running process only (see `install`).
"""

from __future__ import annotations

import warnings

import numpy as np

import predictor as _p2


def _series(W: np.ndarray, target_col) -> tuple[list[str], np.ndarray, np.ndarray]:
    names, cols = [], []
    for k in range(W.shape[2]):
        name = "srv" if k == 0 else f"nb{k}"
        for fi, fn in enumerate(_p2._F_NAMES):
            names.append(f"{name}_{fn}")
            cols.append(W[:, :, k, fi])
    pos = np.asarray(target_col, int)
    tg = np.take_along_axis(W, np.maximum(pos, 0)[:, None, None, None], axis=2)[:, :, 0, :].copy()
    tg[pos < 0] = np.nan
    for fi, fn in enumerate(_p2._F_NAMES):
        names.append(f"tgt_{fn}")
        cols.append(tg[:, :, fi])
    for fi, fn in ((_p2._L1, "l1"), (_p2._L3, "l3"), (_p2._SINR, "sinr")):
        names.append(f"tgt_minus_srv_{fn}")
        cols.append(tg[:, :, fi] - W[:, :, 0, fi])
    with np.errstate(all="ignore"):
        best = np.max(W[:, :, 1:, _p2._L3], axis=2) - W[:, :, 0, _p2._L3]
    names.append("best_margin_l3")
    cols.append(best)
    return names, np.stack(cols, axis=1), pos                        # Y: (N, S, T), contiguous in T


def _slope(y: np.ndarray, dt: float) -> np.ndarray:
    n = y.shape[-1]
    t = (np.arange(n) - (n - 1) / 2) * dt
    ym = np.nanmean(y, axis=-1, keepdims=True)
    return np.nansum(t * (y - ym), axis=-1) / np.sum(t * t)


def history_features(W: np.ndarray, target_col: np.ndarray, n_last: int, dt: float) -> dict[str, np.ndarray]:
    W = W.astype(np.float32)
    names, Y, pos = _series(W, target_col)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st = {"last": Y[:, :, -1], "mean": np.nanmean(Y, -1), "min": np.nanmin(Y, -1), "max": np.nanmax(Y, -1),
              "std": np.nanstd(Y, -1), "slope": _slope(Y, dt),
              "slope_recent": _slope(np.ascontiguousarray(Y[:, :, -n_last:]), dt)}
    d: dict[str, np.ndarray] = {}
    for j, nm in enumerate(names):
        for s in ("last", "mean", "min", "max", "std", "slope", "slope_recent"):
            d[f"{nm}_{s}"] = st[s][:, j]
    d["tgt_rank"] = pos.astype(float)
    return d


ORIGINAL = _p2.history_features


def install() -> None:
    _p2.history_features = history_features

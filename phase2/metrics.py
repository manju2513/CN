"""Evaluation metrics: macro-F1 (primary), balanced accuracy, per-class P/R/F1 and PR-AUC, confusion
matrix, expected calibration error, cost-weighted error, merged 3-class scores, CIs over seeds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def cost_matrix(cfg, classes: list[str]) -> np.ndarray:
    cm = cfg.metrics.cost_matrix
    return np.array([[float(cm[t][p]) for p in classes] for t in classes])


def ece(y: np.ndarray, proba: np.ndarray, n_bins: int) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability(y: np.ndarray, proba: np.ndarray, n_bins: int) -> pd.DataFrame:
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "conf": conf, "acc": correct})
    return df.groupby("bin").agg(confidence=("conf", "mean"), accuracy=("acc", "mean"), n=("acc", "size"))


def evaluate(y: np.ndarray, proba: np.ndarray, classes: list[str], cost: np.ndarray, n_bins: int,
             merge: list[int] | None = None) -> dict[str, float]:
    """All scalar metrics for one prediction set. `merge`: class indices collapsed into one FAILURE class
    (probabilities summed) for the 3-class variant."""
    k = len(classes)
    pred = proba.argmax(1)
    labels = np.arange(k)
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {"macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
           "balanced_acc": balanced_accuracy_score(y, pred),
           "accuracy": float((pred == y).mean()),
           "ece": ece(y, proba, n_bins),
           "cost_per_sample": float(cost[y, pred].mean()),
           "nll": float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1))))}
    pr_auc = []
    for i, c in enumerate(classes):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = p[i], r[i], f[i]
        ap = average_precision_score(y == i, proba[:, i]) if (y == i).any() else np.nan
        out[f"pr_auc_{c}"] = ap
        pr_auc.append(ap)
    out["macro_pr_auc"] = float(np.nanmean(pr_auc))
    if merge:
        keep = [i for i in labels if i not in merge]
        m_map = np.array([keep.index(i) if i in keep else len(keep) for i in labels])
        p3 = np.concatenate([proba[:, keep], proba[:, merge].sum(1, keepdims=True)], axis=1)
        out["macro_f1_3class"] = f1_score(m_map[y], p3.argmax(1), average="macro", zero_division=0)
    return out


def confusion(y: np.ndarray, proba: np.ndarray, k: int) -> np.ndarray:
    return confusion_matrix(y, proba.argmax(1), labels=np.arange(k))


def mean_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    """Mean and half-width of the t-based confidence interval over repetitions."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(h)


def summarize(runs: pd.DataFrame, by: list[str], metrics: list[str], level: float) -> pd.DataFrame:
    """runs: one row per (model, seed, ...). Returns mean and CI half-width per metric."""
    rows = []
    for key, g in runs.groupby(by, sort=False):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for m in metrics:
            row[m], row[m + "_ci"] = mean_ci(g[m].to_numpy(), level)
        row["n_seeds"] = len(g)
        rows.append(row)
    return pd.DataFrame(rows)

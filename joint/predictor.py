"""Milestone 1: a PyTorch failure-type predictor that matches the shipped XGBoost.

Option A: an MLP on the same 181 history / context features as the XGBoost (`predictor.json` feature_columns),
warm-started by distillation: loss = (1 - alpha) CE(true labels) + alpha T^2 KL(teacher || student), where the
teacher is the XGBoost's calibrated, out-of-fold probability on each training row.

Data, splits, metrics and calibration are Phase 2's own (phase2.*), so the MLP and the XGBoost are scored by the
same code on the same test rows.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ data (Phase 2 Task A, v2)
def load_task_a(p4) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[str], Any]:
    """-> (samples, features in the reference's column order, labels, classes, phase2 cfg)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from phase2.data import load_phase2_config, load_raw, select_samples
    from phase2_ablations import speed_heading
    cfg = load_phase2_config(ROOT / p4.phase2_config)
    s, _ = select_samples(load_raw(cfg), cfg)
    f = pd.read_parquet(ROOT / cfg.output_dir / "cache" / "features_m2.parquet")
    assert (f.index == s.sample_key).all()
    X = pd.concat([f[[c for c in f.columns if c.startswith("hist__")]], speed_heading(s),
                   f[[c for c in f.columns if c.startswith("ctx__")]]], axis=1)
    cols = json.loads((ROOT / p4.predictor.reference).read_text())["feature_columns"]
    return s, X[cols], s.y.to_numpy(), list(cfg.data.classes), cfg


# ------------------------------------------------------------------ model
class FeatureScaler:
    """Standardise with training statistics (NaN-aware), clip, NaN -> 0 (the training mean)."""

    def __init__(self, std_floor: float, clip: float):
        self.std_floor, self.clip = float(std_floor), float(clip)
        self.mean = self.std = None

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        self.mean = np.nan_to_num(np.nanmean(X, 0))
        self.std = np.maximum(np.nan_to_num(np.nanstd(X, 0)), self.std_floor)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = np.clip((np.asarray(X, np.float64) - self.mean) / self.std, -self.clip, self.clip)
        return np.nan_to_num(Z).astype(np.float32)

    def to_dict(self) -> dict:
        return {"std_floor": self.std_floor, "clip": self.clip, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        s = cls(d["std_floor"], d["clip"])
        s.mean, s.std = np.asarray(d["mean"]), np.asarray(d["std"])
        return s


class MLPPredictor(nn.Module):
    def __init__(self, d_in: int, hidden: list[int], k: int, dropout: float):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits (uncalibrated)."""
        return self.head(self.body(x))


def distill_loss(logits: torch.Tensor, y: torch.Tensor, teacher: torch.Tensor | None, alpha: float,
                 T: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, y)
    if teacher is None or alpha <= 0:
        return ce
    t = torch.softmax(torch.log(teacher.clamp_min(1e-12)) / T, dim=1)
    kl = F.kl_div(F.log_softmax(logits / T, dim=1), t, reduction="batchmean") * T * T
    return (1 - alpha) * ce + alpha * kl


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])


def train_mlp(Xtr, ytr, Ptr, Xva, yva, pc, alpha: float, seed: int, log=print) -> tuple[MLPPredictor, list[dict]]:
    """Adam, mini-batches, early stopping on validation NLL (true labels); returns the best-epoch model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tc = pc.train
    model = MLPPredictor(Xtr.shape[1], list(pc.mlp.hidden), int(ytr.max()) + 1, float(pc.mlp.dropout))
    opt = torch.optim.Adam(model.parameters(), lr=float(tc.lr), weight_decay=float(tc.weight_decay))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))
    Pt = torch.from_numpy(Ptr.astype(np.float32)) if Ptr is not None else None
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(int(tc.max_epochs)):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), int(tc.batch)):
            b = torch.from_numpy(perm[i:i + int(tc.batch)])
            loss = distill_loss(model(Xt[b]), yt[b], None if Pt is None else Pt[b], alpha,
                                float(pc.distill.temperature))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        zv = predict_logits(model, Xva)
        nll = float(F.cross_entropy(torch.from_numpy(zv), torch.from_numpy(yva.astype(np.int64))))
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_nll": nll})
        if nll < best - 1e-5:
            best, wait = nll, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= int(tc.patience):
                break
    model.load_state_dict(best_state)
    log(f"    alpha {alpha}: {len(hist)} epochs, best val NLL {best:.4f}")
    return model, hist


# ------------------------------------------------------------------ teacher
def oof_teacher(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, split: np.ndarray, p2cfg, params: dict,
                n_folds: int, seed: int, log=print) -> np.ndarray:
    """Out-of-fold XGBoost probabilities (uncalibrated) for the train rows; folds grouped like the splits.
    Each fold model is the reference configuration (same params, early stopping on the same validation rows)."""
    from sklearn.model_selection import GroupKFold
    from phase2.tabular import as_matrix, fit_xgb
    k = int(y.max()) + 1
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    out = np.zeros((len(tr), k))
    Xva = as_matrix(X.iloc[va])
    for f, (a, b) in enumerate(GroupKFold(n_splits=n_folds).split(tr, groups=groups[tr])):
        m = fit_xgb(as_matrix(X.iloc[tr[a]]), y[tr[a]], Xva, y[va], k, params, p2cfg.models.xgb, seed, "none", "none")
        out[b] = m.predict_proba(as_matrix(X.iloc[tr[b]]))
        log(f"    teacher fold {f}: {m.best_iteration} rounds")
    return out


# ------------------------------------------------------------------ scoring (Phase 2's procedure)
def score(zv: np.ndarray, zt: np.ndarray, yv: np.ndarray, yt: np.ndarray, classes: list[str], cost: np.ndarray,
          n_bins: int) -> dict:
    """As scripts/phase2_m4_report.score: classification metrics and PR-AUC on the uncalibrated probabilities,
    ECE / NLL / Bayes cost after calibration fitted on validation (bias + temperature, and temperature only)."""
    from scipy.special import softmax
    from phase2.calibration import bayes_decision, fit
    from phase2.metrics import evaluate
    m = evaluate(yt, softmax(zt, axis=1), classes, cost, n_bins)
    for method, tag in (("bias_temperature", "cal"), ("temperature", "temp")):
        cal = fit(method, zv, yv)
        p = cal(zt)
        mc = evaluate(yt, p, classes, cost, n_bins)
        m[f"ece_{tag}"], m[f"nll_{tag}"] = mc["ece"], mc["nll"]
        m[f"cost_bayes_{tag}"] = float(cost[yt, bayes_decision(p, cost)].mean())
        m[f"T_{tag}"] = float(cal.T)
    return m

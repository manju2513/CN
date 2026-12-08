"""Tabular models: majority / constant baselines, logistic regression, XGBoost (class-weighted)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def balanced_weights(y: np.ndarray, k: int) -> np.ndarray:
    n = np.bincount(y, minlength=k).astype(float)
    w = len(y) / (k * np.maximum(n, 1))
    return w[y]


@dataclass
class Constant:
    """Predicts one class with probability 1 (majority of the training split, or a fixed class)."""
    k: int
    cls: int | None = None
    prior: np.ndarray | None = field(default=None, repr=False)

    def fit(self, X, y, **_):
        if self.cls is None:
            self.cls = int(np.bincount(y, minlength=self.k).argmax())
        return self

    def predict_proba(self, X):
        p = np.zeros((len(X), self.k))
        p[:, self.cls] = 1.0
        return p


def fit_logreg(Xtr, ytr, k: int, C: float, max_iter: int, seed: int):
    """Median imputation + standard scaling (both fitted on the training split) + multinomial LR."""
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=C, max_iter=max_iter, random_state=seed))
    m.fit(Xtr, ytr, logisticregression__sample_weight=balanced_weights(ytr, k))
    return m


def tune_logreg(Xtr, ytr, Xva, yva, k: int, grid: list[float], max_iter: int, seed: int) -> dict[str, Any]:
    scores = {}
    for C in grid:
        m = fit_logreg(Xtr, ytr, k, C, max_iter, seed)
        scores[C] = f1_score(yva, m.predict_proba(Xva).argmax(1), average="macro")
    best = max(scores, key=scores.get)
    return {"C": float(best), "val_macro_f1": scores[best], "grid": {str(c): s for c, s in scores.items()}}


def fit_xgb(Xtr, ytr, Xva, yva, k: int, params: dict[str, Any], xcfg, seed: int,
            train_weighting: str = "balanced", val_weighting: str = "balanced") -> XGBClassifier:
    """XGBoost; the number of rounds is chosen by early stopping on validation log-loss.
    train_weighting / val_weighting: "balanced" (class weights) or "none"."""
    m = XGBClassifier(objective="multi:softprob", num_class=k, n_estimators=int(xcfg.max_rounds),
                      early_stopping_rounds=int(xcfg.early_stopping_rounds), eval_metric="mlogloss",
                      tree_method="hist", n_jobs=int(xcfg.n_jobs), random_state=seed, **params)
    wtr = balanced_weights(ytr, k) if train_weighting == "balanced" else None
    wva = [balanced_weights(yva, k)] if val_weighting == "balanced" else None
    m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], sample_weight_eval_set=wva, verbose=False)
    return m


def tune_xgb(Xtr, ytr, Xva, yva, k: int, xcfg, seed: int) -> dict[str, Any]:
    """Optuna (TPE, seeded) over `models.xgb.search`, maximising validation macro-F1."""
    sr = xcfg.search

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", *sr.max_depth),
            "learning_rate": trial.suggest_float("learning_rate", *sr.learning_rate, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", *sr.min_child_weight, log=True),
            "subsample": trial.suggest_float("subsample", *sr.subsample),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *sr.colsample_bytree),
            "reg_lambda": trial.suggest_float("reg_lambda", *sr.reg_lambda, log=True),
        }
        m = fit_xgb(Xtr, ytr, Xva, yva, k, params, xcfg, seed)
        trial.set_user_attr("best_iteration", int(m.best_iteration))
        return f1_score(yva, m.predict_proba(Xva).argmax(1), average="macro")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=int(xcfg.n_trials))
    return {"params": study.best_params, "val_macro_f1": study.best_value,
            "best_iteration": study.best_trial.user_attrs["best_iteration"],
            "trials": [{"value": t.value, **t.params} for t in study.trials]}


def as_matrix(df: pd.DataFrame) -> np.ndarray:
    return df.to_numpy(np.float32)

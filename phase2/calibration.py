"""Post-hoc calibration fitted on the validation split.

temperature       p = softmax(z / T)                       (Guo et al., 2017)
bias_temperature  p = softmax(z / T + b), one bias per class (bias-corrected temperature scaling)

Class-weighted training shifts probabilities towards rare classes (it learns a balanced prior); a single
temperature cannot undo a prior shift, the per-class bias can. z are logits, or log-probabilities for
models that only output probabilities (XGBoost).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


def to_logits(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(proba, 1e-12, 1.0))


def _nll(z: np.ndarray, y: np.ndarray) -> float:
    return float(-log_softmax(z, axis=1)[np.arange(len(y)), y].mean())


@dataclass
class Calibrator:
    method: str
    T: float = 1.0
    b: np.ndarray | None = None

    def transform_logits(self, z: np.ndarray) -> np.ndarray:
        out = z / self.T
        if self.b is not None:
            out = out + self.b
        return out

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return np.exp(log_softmax(self.transform_logits(z), axis=1))

    def to_dict(self) -> dict:
        return {"method": self.method, "T": float(self.T), "b": None if self.b is None else self.b.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(d["method"], float(d["T"]), None if d.get("b") is None else np.asarray(d["b"], float))


def fit(method: str, z_val: np.ndarray, y_val: np.ndarray) -> Calibrator:
    k = z_val.shape[1]
    if method == "none":
        return Calibrator("none")
    if method == "temperature":
        r = minimize(lambda v: _nll(z_val / np.exp(v[0]), y_val), x0=[0.0], method="L-BFGS-B")
        return Calibrator(method, float(np.exp(r.x[0])))
    if method == "bias_temperature":
        def f(v):
            return _nll(z_val / np.exp(v[0]) + v[1:], y_val)
        r = minimize(f, x0=np.zeros(k + 1), method="L-BFGS-B")
        b = r.x[1:] - r.x[1:].mean()                        # biases are shift-invariant; centre them
        return Calibrator(method, float(np.exp(r.x[0])), b)
    raise ValueError(method)


def bayes_decision(proba: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Class with the lowest expected cost: argmin_j sum_i p_i cost[i, j] (cost[true, predicted])."""
    return (proba @ cost).argmin(1)

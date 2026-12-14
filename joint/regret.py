"""Decision regret of a prediction, and the decision-weighted (DW) sample weights.

q_values (main, config dw.regret): for a labelled row with predicted probabilities p and true class y, the
controller acts on the state with p; had it known the outcome it would act on the state with one-hot(y). Under
the true-label state (the controller's own value estimate of what really happens),
    regret = max_a Q(s_y, a) - Q(s_y, argmax_a Q(s_p, a))  >= 0
Q is a return (negative cost), so the regret is in cost units.
cost_matrix: the Phase 2 cost matrix C[true, predicted]; Bayes action a = argmin_j sum_i p_i C[i, j];
    regret = C[y, a] - C[y, y].
weights: w = 1 + kappa * regret / mean(regret over the training rows); w = 1 everywhere if all regrets are 0.
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def q_regret(qnet, s_pred: torch.Tensor, s_true: torch.Tensor) -> np.ndarray:
    a_hat = qnet(s_pred).argmax(dim=1)
    qt = qnet(s_true)
    r = qt.max(dim=1).values - qt.gather(1, a_hat[:, None]).squeeze(1)
    return r.clamp_min(0.0).numpy().astype(np.float64)


def cost_regret(P: np.ndarray, y: np.ndarray, C: np.ndarray) -> np.ndarray:
    a = (np.asarray(P, float) @ np.asarray(C, float)).argmin(axis=1)
    y = np.asarray(y, int)
    return C[y, a] - C[y, y]


def regret_weights(regret: np.ndarray, kappa: float, ref_mean: float | None = None) -> np.ndarray:
    """ref_mean: the training rows' mean regret (validation rows are weighted with the training scale)."""
    regret = np.asarray(regret, float)
    m = float(regret.mean()) if ref_mean is None else float(ref_mean)
    if m <= 0:
        return np.ones_like(regret)
    return 1.0 + float(kappa) * regret / m

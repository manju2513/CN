"""Regret weights on toy examples (user spec: unit test of the decision-weighted predictor's weights)."""

import numpy as np
import torch

from joint.regret import cost_regret, q_regret, regret_weights


class ToyQ(torch.nn.Module):
    """State = [p0, p1] (probabilities of 'safe' and 'late'); 2 actions: 0 = keep, 1 = hand over earlier.
    Q(keep) = -5 p_late, Q(earlier) = -1 (fixed cost): earlier is best when p_late > 0.2."""

    def forward(self, s):
        return torch.stack([-5.0 * s[:, 1], -torch.ones(len(s))], dim=1)


def test_q_regret_toy():
    q = ToyQ()
    s_pred = torch.tensor([[0.9, 0.1],     # predicts safe -> keep
                           [0.9, 0.1],     # predicts safe -> keep
                           [0.5, 0.5],     # predicts late -> earlier
                           [0.5, 0.5]])    # predicts late -> earlier
    s_true = torch.tensor([[1.0, 0.0],     # truly safe: keep was right            -> regret 0
                           [0.0, 1.0],     # truly late: keep costs 5, earlier 1   -> regret 4
                           [0.0, 1.0],     # truly late: earlier was right         -> regret 0
                           [1.0, 0.0]])    # truly safe: earlier costs 1, keep 0   -> regret 1
    np.testing.assert_allclose(q_regret(q, s_pred, s_true), [0.0, 4.0, 0.0, 1.0])


def test_cost_regret_toy():
    C = np.array([[0.0, 1.0],              # C[true, predicted]
                  [5.0, 0.0]])
    P = np.array([[0.9, 0.1],              # Bayes action: argmin(0.5, 0.9) = class 0
                  [0.9, 0.1],
                  [0.5, 0.5]])             # argmin(2.5, 0.5) = class 1
    y = np.array([0, 1, 0])
    np.testing.assert_allclose(cost_regret(P, y, C), [0.0, 5.0, 1.0])


def test_regret_weights():
    w = regret_weights(np.array([0.0, 4.0, 0.0, 1.0]), kappa=1.0)       # mean regret 1.25
    np.testing.assert_allclose(w, [1.0, 1 + 4 / 1.25, 1.0, 1 + 1 / 1.25])
    np.testing.assert_allclose(regret_weights(np.zeros(3), 1.0), np.ones(3))
    np.testing.assert_allclose(regret_weights(np.array([2.0]), 0.5, ref_mean=4.0), [1.25])

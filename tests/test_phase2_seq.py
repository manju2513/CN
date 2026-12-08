"""Sequence-model inputs, architectures, losses, calibration."""

import numpy as np
import pandas as pd
import pytest
import torch

from phase2.calibration import bayes_decision, fit
from phase2.data import load_phase2_config
from phase2.seq import FocalLoss, Normalizer, build_model, context_frame, pool, reorder_cells

CFG = load_phase2_config()


def test_reorder_puts_target_second_and_flags_missing():
    W = np.zeros((2, 4, 5, 3), np.float32)
    for c in range(5):
        W[:, :, c, 0] = c
    C = np.array([[10, 11, 12, 13, 14]] * 2, np.int16)
    X, present = reorder_cells(W, C, np.array([13, 99]), 5)
    assert X[0, 0, :, 0].tolist() == [0, 3, 1, 2, 4]
    assert present.tolist() == [True, False]
    assert np.isnan(X[1, 0, 1]).all() and X[1, 0, [0, 2, 3, 4], 0].tolist() == [0, 1, 2, 3]


def test_pool_keeps_the_decision_end():
    x = np.arange(10, dtype=np.float32)[None, :, None, None]
    p = pool(x, 4)                                     # drops the 2 oldest steps
    assert p[0, :, 0, 0].tolist() == [3.5, 7.5]


def test_normalizer_fitted_on_given_rows_only():
    X = np.random.default_rng(0).normal(5, 2, size=(100, 8, 5, 3)).astype(np.float32)
    s = pd.DataFrame({"mechanism": ["a3"] * 50 + ["cho"] * 50, "speed_kmh": np.r_[[3.0] * 50, [120.0] * 50],
                      "heading_rad": 0.0, "p_a3_offset_dB": 2.0})
    ctx = context_frame(s)
    nm = Normalizer.fit(X[:50], ctx.iloc[:50])
    Z = nm.seq(X, np.ones(100, bool))
    assert Z.shape == (100, 8, 16) and np.allclose(Z[:50, :, :15].mean(), 0, atol=0.05)
    c = nm.ctx(ctx)
    assert np.isfinite(c).all()                        # constant-in-train columns get std 1, not 0


@pytest.mark.parametrize("arch", ["gru", "lstm", "tcn", "transformer"])
def test_architectures_forward_and_causality(arch):
    torch.manual_seed(0)
    m = build_model(arch, 16, 25, 5, CFG.sequence).eval()
    x = torch.randn(3, 50, 16)
    c = torch.randn(3, 25)
    assert m(x, c).shape == (3, 5)
    x2 = x.clone()
    if arch == "tcn":                                  # receptive field covers the oldest steps of the window
        x2[:, :3] += 5.0
    else:
        x2[:, -5:] += 5.0
    assert not torch.allclose(m(x, c), m(x2, c))


def test_focal_reduces_to_ce_at_gamma_zero():
    logits, y = torch.randn(20, 5), torch.randint(0, 5, (20,))
    assert torch.isclose(FocalLoss(0.0)(logits, y), torch.nn.functional.cross_entropy(logits, y))


def test_calibration_recovers_temperature_and_prior():
    rng = np.random.default_rng(0)
    n, k = 20000, 3
    true_logits = rng.normal(size=(n, k)) * 2
    y = np.array([rng.choice(k, p=np.exp(z) / np.exp(z).sum()) for z in true_logits])
    over = true_logits * 3                              # over-confident model
    t = fit("temperature", over, y)
    assert abs(t.T - 3) < 0.2
    shifted = true_logits + np.array([1.0, 0.0, -1.0])  # prior shift (as from class weighting)
    bt = fit("bias_temperature", shifted, y)
    assert np.allclose(bt.b - bt.b.mean(), -(np.array([1.0, 0.0, -1.0])), atol=0.1)
    cost = np.array([[0, 1, 1], [5, 0, 1], [5, 1, 0]], float)
    assert bayes_decision(np.array([[0.7, 0.2, 0.1]]), cost).item() == 1     # cheap false alarm beats a miss

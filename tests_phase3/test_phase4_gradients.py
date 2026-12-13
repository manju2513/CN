"""Phase 4 readiness: gradients reach the Phase 2 GRU predictor only when it is unfrozen.

Path tested: raw decision windows -> TorchPredictor.prepare -> forward (calibrated log-probabilities) -> probabilities
concatenated with other state features -> Q-network -> loss (+ the Phase 4 prediction loss on outcome labels).
"""

import numpy as np
import pytest
import torch

from controller.agents import QNet
from controller.config import load_phase3_config
from controller.predictors import CLASSES, TorchPredictor


@pytest.fixture(scope="module")
def batch():
    p3 = load_phase3_config()
    pred = TorchPredictor.load(p3.predictors.torch.path, freeze_predictor=True)
    rng = np.random.default_rng(0)
    N = 8
    W = rng.normal(-90.0, 6.0, size=(N, pred.n_steps, pred.n_cells, 3)).astype(np.float32)
    ctx = [{"mechanism": "a3", "target_col": 1, "speed_kmh": 60.0, "heading_rad": 0.3, "time_since_ho_s": 2.0,
            "n_ho_last_T": 1} for _ in range(N)]
    x, c = pred.prepare(W, ctx)
    return p3, pred, x, c, torch.tensor(rng.integers(0, len(CLASSES), N))


def _end_to_end(pred, x, c, y, seed=0):
    torch.manual_seed(seed)
    logp = pred(x, c)
    other = torch.randn(len(y), 6)
    q = QNet(len(CLASSES) + 6, 15, [32], True)
    out = q(torch.cat([logp.exp(), other], dim=1))
    loss = out.pow(2).mean() + torch.nn.functional.nll_loss(logp, y)     # stand-in TD loss + prediction loss
    loss.backward()
    return q


def _grads(module):
    return [p.grad for p in module.parameters()]


def test_frozen_predictor_gets_no_gradient(batch):
    _, pred, x, c, y = batch
    pred.set_frozen(True)
    pred.zero_grad(set_to_none=True)
    q = _end_to_end(pred, x, c, y)
    assert all(g is None for g in _grads(pred.model))
    assert all(g is not None and torch.isfinite(g).all() for g in _grads(q))


def test_unfrozen_predictor_gets_finite_nonzero_gradient(batch):
    _, pred, x, c, y = batch
    pred.set_frozen(False)
    try:
        pred.zero_grad(set_to_none=True)
        _end_to_end(pred, x, c, y)
        g = [p.grad for p in pred.model.parameters() if p.requires_grad]
        assert g and all(t is not None and torch.isfinite(t).all() for t in g)
        assert sum(float(t.abs().sum()) for t in g) > 0
        assert not pred.model.training                       # still evaluated without dropout
    finally:
        pred.set_frozen(True)


def test_unfreezing_does_not_change_the_prediction(batch):
    _, pred, x, c, _ = batch
    with torch.no_grad():
        a = pred(x, c)
    pred.set_frozen(False)
    try:
        b = pred(x, c).detach()
    finally:
        pred.set_frozen(True)
    assert torch.allclose(a, b)
    assert torch.allclose(a.exp().sum(1), torch.ones(len(a)), atol=1e-5)

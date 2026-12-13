"""Milestone 0: a CONTROLLER-ONLY loss (TD error of a trained Phase 3 Q-network, no prediction loss) produces
finite, non-zero gradients in every predictor weight when freeze_predictor = False, and none when frozen."""

import numpy as np
import pytest
import torch

from joint.m0 import controller_loss_gradients


@pytest.fixture(scope="module")
def grads():
    return {f: controller_loss_gradients(frozen=f) for f in (False, True)}


def test_unfrozen_predictor_gets_nonzero_gradient_from_controller_loss(grads):
    g = grads[False]["predictor"]
    assert g, "no predictor parameters"
    assert all(v is not None and np.isfinite(v) for v in g.values())
    assert all(v > 0 for v in g.values()), {k: v for k, v in g.items() if not v}


def test_frozen_predictor_gets_no_gradient(grads):
    assert all(v is None for v in grads[True]["predictor"].values())
    assert all(v is not None and v > 0 for v in grads[True]["qnet"].values())

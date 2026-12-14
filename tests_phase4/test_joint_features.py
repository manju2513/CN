"""Controller states rebuilt from predictor features equal the Phase 3 StateBuilder's states (except cell load),
and the worker-side FeatureStateBuilder gives the same normalised states as the plain builder."""

import numpy as np
import pandas as pd
import torch

from controller.actions import ActionSpace
from controller.predictors import _ctx_dict
from controller.rollout import FixedPolicy, _apply, make_env
from controller.state import Normalizer, StateBuilder
from hosim.config import Cfg, deep_merge
from joint import features as jf

MECH = "ltm"


def _requests(p3, actions, n_min=60, seed=123):
    env = make_env(p3, MECH, "per_ue_event", actions, 60.0, None)
    pol = FixedPolicy(actions)
    reqs, _, done = env.reset(seed)
    out = []
    while not done and len(out) < n_min:
        out += reqs
        reqs, _, done = env.step(_apply(actions, pol, reqs, pol.act(None, reqs)))
    return out


def test_states_from_features_match_state_builder(p3_mlp):
    p3 = Cfg(deep_merge(p3_mlp.to_dict(), {"state": {"predictor": "mlp", "use_predictor": True}}))
    from controller.predictors import load_predictor
    pred = load_predictor(p3)
    actions = ActionSpace(p3, MECH)
    sb = StateBuilder(p3, actions, pred)
    reqs = _requests(p3, actions)
    assert len(reqs) >= 20
    other = np.stack([sb._other(r) for r in reqs])
    X = pred.features_from.features(np.stack([r["window"] for r in reqs]).astype(np.float32),
                                    [_ctx_dict(r) for r in reqs])
    F = pd.DataFrame(X, columns=pred.features_from.columns)
    load = other[:, -1].mean()
    rebuilt = jf.other_from_rows(F, actions, load)
    np.testing.assert_allclose(rebuilt[:, :-1], other[:, :-1], rtol=1e-4, atol=1e-3)

    # worker-side builder: same probabilities / states, plus the scaled predictor inputs
    fb = jf.FeatureStateBuilder(p3, actions, pred)
    raw = fb.raw(reqs, "per_ue_event")
    assert raw.shape[1] == sb.dim + fb.n_features
    np.testing.assert_allclose(raw[:, : sb.dim], sb.raw(reqs, "per_ue_event"), rtol=1e-5, atol=1e-5)
    norm = Normalizer(1e-3).fit(raw[:, : sb.dim])
    sb.norm = norm
    fb.set_normalizer(norm)
    np.testing.assert_allclose(fb.norm.transform(raw), sb(reqs), rtol=1e-5, atol=1e-5)
    # probabilities recomputed from the stored inputs equal the stored ones
    p = pred(torch.from_numpy(raw[:, sb.dim:])).exp().detach().numpy()
    np.testing.assert_allclose(p, raw[:, :jf.P], atol=1e-5)

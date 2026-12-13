"""Post-M4 fixes: training-subset normalisers and weight-hashed evaluation cache keys."""

from controller.config import load_phase3_config
from controller.evaluate import _job_key, _with_weights_hash, scenarios
from controller.train import normalizer_key, normalizer_scenarios


def test_subset_normaliser_has_own_key_and_scenarios():
    p3 = load_phase3_config()
    allsc = [s["name"] for s in scenarios(p3)]
    full = {"algo": "dqn"}
    sub = {"algo": "dqn", "train_scenarios": [n for n in allsc if "v120" not in n]}
    # runs on all scenarios keep the original key (existing cached normalisers stay valid)
    assert normalizer_key(full, "a3", p3) == normalizer_key(full, "a3") == "main_main_a3_xgb"
    assert normalizer_key(sub, "a3", p3) != normalizer_key(full, "a3", p3)
    fit = [s["name"] for s in normalizer_scenarios(sub, p3)]
    assert fit and not any("v120" in n for n in fit)
    assert [s["name"] for s in normalizer_scenarios(full, p3)] == allsc


def test_agent_eval_cache_key_follows_weights(tmp_path):
    f = tmp_path / "final.pt"
    spec = {"name": "x_seed0", "kind": "agent", "path": str(f)}
    f.write_bytes(b"old weights")
    k_old = _job_key({"spec": _with_weights_hash(spec), "seed": 1})
    f.write_bytes(b"new weights")
    k_new = _job_key({"spec": _with_weights_hash(spec), "seed": 1})
    assert k_old != k_new
    base = {"name": "default", "kind": "fixed"}
    assert _with_weights_hash(base) == base       # non-agent specs (and their cache keys) unchanged

"""Milestone 1: BO re-tuning routes through Phase 5 seeds / configs; the throughput percentile."""

import types

import numpy as np

from controller.config import load_phase3_config
from hosim.config import Cfg, deep_merge
from phase5 import seeds as S
from phase5.config import load_phase5_config
from phase5.matrix import all_scenarios


def test_bo_uses_phase5_tuning_seeds_and_restores(monkeypatch):
    import baselines.static as bs
    from controller import evaluate as ev
    from phase5.tuning import retune_bo
    p5 = load_phase5_config()
    p3 = Cfg(deep_merge(load_phase3_config().to_dict(), {"baselines": {"bayes_opt": {"n_init": 2, "n_iter": 1}}}))
    scen = all_scenarios(p5)[10:12]
    seen = []

    def fake_run_jobs(jobs, workers=None, p3=None, progress=None):
        seen.extend(jobs)
        return [{"scenario": j["scenario"]["name"], "total_cost_per_ue_min": float(sum(j["spec"]["params"]["all"].values())),
                 "controller": j["spec"]["name"]} for j in jobs]
    monkeypatch.setattr(ev, "run_jobs", fake_run_jobs)
    orig = (bs.scenarios, bs.tuning_seeds, bs.run_jobs)
    hist, chosen = retune_bo(p5, p3, "ltm", scen, 1)
    assert (bs.scenarios, bs.tuning_seeds, bs.run_jobs) == orig                  # restored
    assert set(chosen) == {s["name"] for s in scen}
    allowed = {s for sc in scen for s in S.tuning_seeds(p5, sc)}
    assert {j["seed"] for j in seen} == allowed                                   # only Phase 5 tuning seeds
    assert len(seen) == 3 * len(allowed)                                          # n_init + n_iter evaluations
    for j in seen:                                                                # scenario factors in the config
        sc = j["scenario"]
        assert j["p3"]["simulator"]["overrides"]["deployment"]["cell_load"] == sc["cell_load"]


def test_throughput_percentile():
    from phase5.episode import _throughput_percentile
    acc = types.SimpleNamespace(observed_s=np.array([10.0, 10.0, 0.0, 10.0]),
                                throughput_bit=np.array([1e7, 2e7, 5e7, 3e7]))
    env = types.SimpleNamespace(sim=types.SimpleNamespace(acc=acc))
    assert np.isclose(_throughput_percentile(env, 50), 2.0)                      # UE with no observation ignored


def test_holm_and_paired_seed_logic():
    import pandas as pd
    from phase5 import analysis as A
    assert np.allclose(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rows = []
    for e in range(8):
        for j in range(3):
            rows.append({"mech": "ltm", "method": "a", "train_seed": j, "scenario": f"s{e}", "seed": e,
                         "x": 10.0 + e - 1.0 + 0.1 * j})
        rows.append({"mech": "ltm", "method": "b", "train_seed": -1, "scenario": f"s{e}", "seed": e, "x": 10.0 + e})
    df = pd.DataFrame(rows)
    boot = types.SimpleNamespace(n=200, seed=0, level=0.95)
    r = A.paired(df, "ltm", "a", "b", "x", boot, "lower")
    assert r["n_env"] == 8 and np.isclose(r["diff"], -0.9)
    assert r["n_seeds"] == 3 and r["seeds_in_direction"] == 3 and r["seed_mean_in_direction"]
    assert r["wilcoxon_p_one_sided"] < 0.01

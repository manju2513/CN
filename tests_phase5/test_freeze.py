"""Milestone 0: evaluation matrix, seed blocks, trajectories and the frozen manifest."""

import hashlib
import json
import math

import numpy as np
import pytest

from conftest import ROOT
from controller.config import load_phase3_config, sim_config
from phase5 import seeds as S
from phase5.config import load_phase5_config
from phase5.matrix import all_scenarios, design, job_p3, subset
from phase5.traj import trajectory


@pytest.fixture(scope="module")
def p5():
    return load_phase5_config()


@pytest.fixture(scope="module")
def p3():
    return load_phase3_config()


def test_matrix_is_the_full_factorial(p5):
    sc = all_scenarios(p5)
    m = p5.matrix
    assert len(sc) == len(m.speeds_kmh) * len(m.isd_m) * len(m.cell_load) * len(m.mobility)
    assert [s["index"] for s in sc] == list(range(len(sc)))
    assert len({s["name"] for s in sc}) == len(sc)
    assert sum(s["speed_kmh"] is None for s in sc) == len(sc) // len(m.speeds_kmh)


def test_subsets_and_designs(p5):
    n_core1 = len(p5.matrix.speeds_kmh) * len(p5.matrix.isd_m) * len(p5.matrix.mobility)
    assert len(subset(p5, "core_load1")) == n_core1
    assert len(subset(p5, "core")) == n_core1 + len(p5.matrix.speeds_kmh) * 2 * len(p5.matrix.mobility)
    assert all(s["cell_load"] == 1.0 for s in subset(p5, "core_load1"))
    for d in p5.matrix.designs.keys():
        for v in design(p5, d).values():
            assert v["episodes"] <= int(p5.seeds.final_test_episodes)


def test_scenario_overrides_reach_the_simulator(p5, p3):
    for sc in all_scenarios(p5)[::7]:
        from hosim.config import Cfg
        cfg = sim_config(Cfg(job_p3(p3.to_dict(), sc)), sc["speed_kmh"], sc["isd_m"])
        assert float(cfg.deployment.cell_load) == sc["cell_load"]
        assert float(cfg.deployment.inter_site_distance_m) == sc["isd_m"]
        mix = cfg.mobility.model_mix.to_dict()
        assert mix[sc["mobility"]] == 1.0 and math.isclose(sum(mix.values()), 1.0)
        assert cfg.handover.command_delivery == "bler_curve"           # corrected simulator kept
        if sc["speed_kmh"] is None:                                    # mixed: the sim_v2 speed mix
            assert len(cfg.mobility.speed_kmh_choices) > 1
        else:
            assert list(cfg.mobility.speed_kmh_choices) == [sc["speed_kmh"]]


def test_seed_blocks(p5):
    sc = all_scenarios(p5)
    final = {x for s in sc for x in S.final_test_seeds(p5, s)}
    tune = {x for s in sc for x in S.tuning_seeds(p5, s)}
    timing = {x for k in range(len(sc)) for x in S.timing_seeds(p5, k, int(p5.seeds.final_test_episodes))}
    legacy = set(S.legacy_seeds(p5))
    assert len(final) == len(sc) * int(p5.seeds.final_test_episodes)
    for other in (tune, timing, legacy):
        assert not final & other
    assert not tune & timing and not legacy & (tune | timing)
    assert min(final | tune | timing | legacy) >= int(p5.seeds.development_max)
    with pytest.raises(ValueError):
        S.final_test_seeds(p5, sc[0], int(p5.seeds.final_test_episodes) + 1)


def test_development_formulas_below_development_max(p3):
    from joint.config import load_phase4_config
    from controller.evaluate import scenarios
    p5 = load_phase5_config()
    for lo, hi in S.formula_ranges(p3, load_phase4_config(), len(scenarios(p3))).values():
        assert lo <= hi < int(p5.seeds.development_max)


def test_trajectory_is_the_simulators(p5, p3):
    """phase5.traj reproduces the positions a real episode's RadioScene produces."""
    from hosim.config import Cfg
    from hosim.radio import RadioScene
    sc = [s for s in all_scenarios(p5) if s["mobility"] == "manhattan" and s["speed_kmh"] == 120.0][0]
    c3 = Cfg(job_p3(p3.to_dict(), sc))
    cfg = sim_config(c3, sc["speed_kmh"], sc["isd_m"])
    dt = float(cfg.sim.time_step_ms) / 1000
    pos, _, _ = trajectory(c3, sc, 123, dt)
    scene = RadioScene(cfg, seed=123)
    for k in range(1, 201):
        scene.step()
        assert np.allclose(scene.mobility.pos, pos[k], atol=1e-3)


MANIFEST = ROOT / "results" / "phase5" / "manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built (scripts/phase5_freeze.py)")
def test_manifest_matches_files_and_seed_rule(p5):
    man = json.loads(MANIFEST.read_text())
    for name, m in man["methods"].items():
        entries = ([r[k] for runs in m["runs"].values() for r in runs for k in ("agent", "predictor") if k in r]
                   if m["family"] == "learned" else
                   [e[k] for e in m["by_mech"].values() for k in ("dev_choice", "settings") if k in e])
        for f in entries:
            assert hashlib.sha256((ROOT / f["path"]).read_bytes()).hexdigest() == f["sha256"], f["path"]
        if m["family"] == "learned":
            assert all(len(runs) == len(p5.freeze.training_seeds) for runs in m["runs"].values())
    for runs in man["methods"]["dw_shield"]["runs"].values():
        for r in runs:
            th = r["shield"]["thresholds"]
            assert math.isinf(th["theta_early"]) and 0.0 < th["theta_late"] < 1.0        # late rule only
    for sc in all_scenarios(p5):
        assert man["seeds"]["final_test"][sc["name"]] == S.final_test_seeds(p5, sc)
    assert man["seeds"]["check"]["ok"]

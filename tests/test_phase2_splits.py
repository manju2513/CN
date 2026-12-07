"""Phase-2 splits: grouping, no environment on both sides, generalisation splits, duplicate detection."""

import numpy as np
import pandas as pd
import pytest

from phase2.data import context_columns, load_phase2_config
from phase2.splits import duplicate_report, generalization_splits, main_split, window_hashes


def fake_samples(n_seeds=45, ues=5, per_ue=4, sources=("a", "b")):
    """Two sources reusing the same seeds (like the default/randomized Phase-1 datasets)."""
    rows = []
    mechs = ["a3", "cho", "ltm"]
    for src in sources:
        for seed in range(n_seeds):
            for ue in range(ues):
                for k in range(per_ue):
                    rows.append({"source": src, "episode_id": seed, "env_group": 1000 + seed, "seed": 1000 + seed,
                                 "ue": ue, "t_s": 3.0 + k, "mechanism": mechs[seed % 3],
                                 "isd_m": [100.0, 150.0, 200.0][(seed // 3) % 3],
                                 "speed_kmh": [3, 30, 60, 120][ue % 4], "y": k % 5})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg():
    return load_phase2_config()


@pytest.mark.parametrize("group_by", ["seed", "episode", "trajectory"])
def test_groups_never_straddle_splits(cfg, group_by):
    s = fake_samples()
    c = load_phase2_config(overrides={"split": {"group_by": group_by}})
    sp = main_split(s, c)
    assert set(sp) == {"train", "val", "test"}
    key = {"seed": s.env_group.astype(str), "episode": s.source + ":" + s.episode_id.astype(str),
           "trajectory": s.env_group.astype(str) + ":" + s.ue.astype(str)}[group_by]
    assert (pd.DataFrame({"k": key, "s": sp}).groupby("k").s.nunique() == 1).all()
    # every stratum (mechanism x ISD) appears in every split
    for split in ["train", "val", "test"]:
        assert s[sp == split][["mechanism", "isd_m"]].drop_duplicates().shape[0] == 9


def test_seed_grouping_keeps_shared_seeds_together(cfg):
    s = fake_samples()
    sp = main_split(s, cfg)
    assert (s.assign(sp=sp).groupby("env_group").sp.nunique() == 1).all()
    ep = main_split(s, load_phase2_config(overrides={"split": {"group_by": "episode"}}))
    # grouping by (source, episode) lets the same simulated environment land in two splits
    assert (s.assign(sp=ep).groupby("env_group").sp.nunique() > 1).any()


def test_split_is_seeded(cfg):
    s = fake_samples()
    assert main_split(s, cfg).equals(main_split(s, cfg))
    a, b = main_split(s, cfg, seed=1), main_split(s, cfg, seed=2)
    assert not a.equals(b)
    assert ((a == "test") == (b == "test")).all()          # test set fixed across repetitions


def test_generalization_splits(cfg):
    s = fake_samples()
    base = main_split(s, cfg)
    g = generalization_splits(s, cfg, base)
    sp = g["unseen_speed"]
    assert set(s.speed_kmh[sp.isin(["train", "val"])]) == {3, 30, 60}
    assert set(s.speed_kmh[sp == "test"]) == {120}
    d = g["density"]
    assert set(s.isd_m[d == "train"]) == {150.0} and set(s.isd_m[d == "test"]) == {100.0, 200.0}
    m = g["mechanism"]
    assert set(s.mechanism[m == "train"]) == {"a3"} and set(s.mechanism[m == "test"]) == {"cho", "ltm"}
    for split in g.values():
        envs = s.assign(sp=split)[split != "unused"].groupby("env_group").sp.unique()
        assert all(not ({"train", "val"} & set(v) and "test" in v) for v in envs)


def test_duplicate_report_finds_cross_split_copies(cfg):
    s = fake_samples(n_seeds=6, ues=2, per_ue=2, sources=("a",))
    rng = np.random.default_rng(0)
    W = rng.normal(size=(len(s), 10, 5, 3)).astype(np.float32)
    C = np.zeros((len(s), 5), np.int16)
    W[1] = W[0]                                          # exact copy
    sp = pd.Series(["train"] * len(s))
    sp[1] = "test"
    r = duplicate_report(s, sp, window_hashes(W, C))
    assert r["exact_duplicate_rows_total"] == 2 and r["exact_duplicate_rows_across_splits"] == 2


def test_forbidden_columns_rejected():
    c = load_phase2_config(overrides={"features": {"ue_context": ["speed_kmh", "t_s"]}})
    with pytest.raises(ValueError):
        context_columns(pd.DataFrame(columns=["speed_kmh", "t_s", "p_x", "mechanism"]), c)
    ok = context_columns(pd.DataFrame(columns=["speed_kmh", "heading_rad", "p_x", "mechanism", "t_s"]),
                         load_phase2_config())
    assert set(ok) == {"speed_kmh", "heading_rad", "p_x", "mechanism"}

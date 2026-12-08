"""Dataset shards + index, reproducibility, parameter randomisation."""

import numpy as np
import pandas as pd

from hosim.config import load_config
from hosim.dataset import TRAJ_FACTOR, _episode_job, build_jobs, load_shard
from hosim.tuning import param_specs, sample_params

OV = {"mobility": {"n_ues": 10}, "sim": {"warmup_s": 1.0}}


def job(tmp, eid=3, mech="cho", params=None):
    return {"episode_id": eid, "mechanism": mech, "seed": 77, "duration_s": 6.0, "params": params,
            "overrides": OV, "out_dir": str(tmp)}


def test_shard_and_index_join(tmp_path):
    idx, meta = _episode_job(job(tmp_path))
    z = load_shard(tmp_path, meta["shard"])
    n = len(idx)
    assert n == meta["n_samples"] > 0
    assert z["windows"].shape == (n, 200, 5, 3) and z["cells"].shape == (n, 5)
    np.testing.assert_array_equal(z["sample_id"], idx.sample_id)
    np.testing.assert_array_equal(idx.row_in_shard, np.arange(n))
    assert (idx.episode_id == 3).all() and (idx.trajectory_id // TRAJ_FACTOR == 3).all()
    assert (idx.trajectory_id % TRAJ_FACTOR == idx.ue).all()
    assert idx.sample_id.is_unique and (idx.label != "").all()
    np.testing.assert_array_equal(z["cells"][:, 0], idx.serving)
    assert list(z["features"]) == ["l1_rsrp_dBm", "l3_rsrp_dBm", "sinr_dB"]
    assert {"speed_kmh", "heading_rad", "mobility_model", "candidates", "p_exec_offset_dB"} <= set(idx.columns)


def test_same_job_same_data(tmp_path):
    a, ma = _episode_job(job(tmp_path / "a"))
    b, mb = _episode_job(job(tmp_path / "b"))
    pd.testing.assert_frame_equal(a.drop(columns="shard"), b.drop(columns="shard"))
    za, zb = load_shard(tmp_path / "a", ma["shard"]), load_shard(tmp_path / "b", mb["shard"])
    np.testing.assert_array_equal(za["windows"], zb["windows"])


def test_params_recorded_and_randomised(tmp_path):
    cfg = load_config(overrides={"dataset": {"randomize_params": True, "episodes_per_mechanism": 3}})
    jobs = build_jobs(cfg, tmp_path)
    assert len(jobs) == 9 and [j["episode_id"] for j in jobs] == list(range(9))
    p = jobs[0]["params"]
    specs = {s.name: s for s in param_specs(cfg, "a3")}
    assert set(p) == set(specs)
    for name, v in p.items():
        s = specs[name]
        assert v in s.values if s.discrete else (s.low <= v <= s.high and v * 2 == round(v * 2))
    assert jobs[0]["params"] == build_jobs(cfg, tmp_path)[0]["params"]                 # seeded
    assert sample_params(cfg, "a3", np.random.default_rng(1)) != sample_params(cfg, "a3", np.random.default_rng(2))
    idx, _ = _episode_job(job(tmp_path, mech="a3", params={"a3_offset_dB": 5.0, "time_to_trigger_ms": 640}))
    assert (idx.p_a3_offset_dB == 5.0).all() and (idx.p_time_to_trigger_ms == 640).all()

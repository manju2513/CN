"""Deployment, mobility, seed reproducibility and RNG stream isolation."""

import numpy as np
import pytest

from hosim.config import ConfigError, load_config
from hosim.deployment import build_deployment, hex_grid
from hosim.radio import RadioScene
from hosim.rng import RngStreams


def small_cfg(**ov):
    base = {"mobility": {"n_ues": 12}, "sim": {"duration_s": 2.0}}
    for k, v in ov.items():
        base.setdefault(k, {}).update(v)
    return load_config(overrides=base)


def run(cfg, steps=100, seed=None):
    sc = RadioScene(cfg, seed=seed)
    out = [sc.step().rsrp_dBm.copy() for _ in range(steps)]
    return sc, np.array(out)


def test_hex_torus_every_cell_has_six_neighbours_at_isd():
    cfg = load_config()
    dep = build_deployment(cfg, RngStreams(0))
    isd = cfg.deployment.inter_site_distance_m
    d = dep.distance_2d(dep.cell_xy)
    n_nb = ((d > 1) & (d < isd * 1.01)).sum(axis=1)
    assert np.all(n_nb == 6)


def test_wraparound_distance_is_minimum_image():
    cfg = load_config()
    dep = build_deployment(cfg, RngStreams(0))
    ue = np.array([[1.0, 1.0]])
    d = dep.displacement(ue)
    assert np.all(np.abs(d[..., 0]) <= dep.width_m / 2 + 1e-9)
    assert np.all(np.abs(d[..., 1]) <= dep.height_m / 2 + 1e-9)


def test_odd_rows_rejected_for_torus():
    with pytest.raises(ConfigError):
        load_config(overrides={"deployment": {"hex_n_rows": 5}})


def test_same_seed_identical_results():
    cfg = small_cfg()
    _, a = run(cfg)
    _, b = run(cfg)
    assert np.array_equal(a, b)


def test_different_seed_different_results():
    cfg = small_cfg()
    _, a = run(cfg, seed=1)
    _, b = run(cfg, seed=2)
    assert not np.array_equal(a, b)


def test_toggling_shadowing_does_not_change_trajectories_or_fading():
    on = RadioScene(small_cfg())
    off = RadioScene(small_cfg(channel={"shadowing": {"enabled": False}}))
    for _ in range(50):
        s_on, s_off = on.step(), off.step()
    assert np.array_equal(on.mobility.pos, off.mobility.pos)
    assert np.array_equal(s_on.fading_dB, s_off.fading_dB)
    assert np.array_equal(s_on.pathloss_dB, s_off.pathloss_dB)
    assert not np.allclose(s_on.rsrp_dBm, s_off.rsrp_dBm)


def test_mobility_speed_and_region():
    cfg = small_cfg(mobility={"n_ues": 60})
    sc = RadioScene(cfg)
    p0 = sc.mobility.pos.copy()
    sc.mobility.step(sc.dt_s)
    moved = np.linalg.norm(sc.deployment.displacement(p0)[np.arange(60), 0] -
                           sc.deployment.displacement(sc.mobility.pos)[np.arange(60), 0], axis=1)
    expected = np.where(sc.mobility.paused > 0, -1, sc.mobility.nominal_speed_mps * sc.dt_s)
    ok = expected >= 0
    assert np.allclose(moved[ok], expected[ok], atol=1e-6)
    for _ in range(500):
        sc.mobility.step(sc.dt_s)
    xmin, xmax, ymin, ymax = sc.deployment.ue_region
    p = sc.mobility.pos
    assert np.all((p[:, 0] >= xmin) & (p[:, 0] <= xmax) & (p[:, 1] >= ymin) & (p[:, 1] <= ymax))


@pytest.mark.parametrize("edge", ["wraparound", "guard_zone"])
def test_manhattan_ues_stay_on_streets(edge):
    cfg = small_cfg(mobility={"n_ues": 20, "model_mix": {"straight_line": 0.0, "random_waypoint": 0.0, "manhattan": 1.0},
                              "speed_kmh_choices": [120], "speed_kmh_probs": [1.0]},
                    deployment={"edge_handling": edge})
    sc = RadioScene(cfg)
    lo = np.array(sc.deployment.ue_region)[[0, 2]]
    sp = sc.mobility.street_spacing
    for _ in range(3000):  # 30 s at 120 km/h = 1 km, many turns
        sc.mobility.step(sc.dt_s)
        rel = (sc.mobility.pos - lo) / sp
        off = np.abs(rel - np.round(rel)) * sp
        assert np.all(off.min(axis=1) < 1e-6)


def test_guard_zone_layout_keeps_ues_inside():
    cfg = small_cfg(deployment={"edge_handling": "guard_zone", "guard_zone_m": 150.0})
    sc = RadioScene(cfg)
    for _ in range(1000):
        sc.step()
    xmin, xmax, ymin, ymax = sc.deployment.ue_region
    p = sc.mobility.pos
    assert np.all((p[:, 0] >= xmin - 1e-6) & (p[:, 0] <= xmax + 1e-6) & (p[:, 1] >= ymin - 1e-6) & (p[:, 1] <= ymax + 1e-6))


def test_los_transition_is_gradual():
    cfg = small_cfg(channel={"fast_fading": {"enabled": False}, "shadowing": {"enabled": False}})
    sc = RadioScene(cfg)
    D = cfg.channel.los.transition_distance_m
    prev = None
    for _ in range(500):
        sc.step()
        w = sc.channel.los_weight.copy()
        if prev is not None:
            max_step = sc.mobility.nominal_speed_mps * sc.dt_s / D
            assert np.all(np.abs(w - prev) <= max_step[:, None] + 1e-12)
        prev = w
    assert np.all((prev >= 0) & (prev <= 1))


def test_rng_stream_issued_once():
    r = RngStreams(0)
    r.get("a")
    with pytest.raises(ValueError):
        r.get("a")


def test_hex_grid_shape():
    xy, w, h = hex_grid(100.0, 4, 2)
    assert xy.shape == (8, 2) and w == 400.0 and h == pytest.approx(2 * 100 * np.sqrt(3) / 2)

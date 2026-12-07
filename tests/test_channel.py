"""TR 38.901 pathloss / LOS probability at sample distances, fields and fast fading."""

import numpy as np
import pytest
from scipy.special import j0

from hosim import channel as ch

FC, HBS_UMI, HBS_UMA, HUT = 3.5, 10.0, 25.0, 1.5


def test_breakpoint_distance():
    # d'_BP = 4 * (10-1) * (1.5-1) * 3.5e9 / 3e8 = 210 m
    assert ch.breakpoint_distance_m(FC, HBS_UMI, HUT) == pytest.approx(210.0)


# Expected values computed by hand from TR 38.901 Table 7.4.1-1 (UMi street canyon):
#   PL1 = 32.4 + 21 log10(d3D) + 20 log10(fc)                             (10 m <= d2D <= d'BP)
#   PL2 = 32.4 + 40 log10(d3D) + 20 log10(fc) - 9.5 log10(d'BP^2 + (hBS-hUT)^2)
#   PL'NLOS = 35.3 log10(d3D) + 22.4 + 21.3 log10(fc) - 0.3 (hUT - 1.5);  PL_NLOS = max(PL_LOS, PL'NLOS)
# d2D=50:  d3D=50.7174  -> PL1 = 32.4 + 35.808 + 10.881 = 79.089 ; PL'NLOS = 60.192 + 22.4 + 11.589 = 94.181
# d2D=300: d3D=300.1204 -> PL2 = 32.4 + 99.092 + 10.881 - 44.129 = 98.244
@pytest.mark.parametrize("d2d, los, expected", [
    (50.0, True, 79.089),
    (50.0, False, 94.181),
    (300.0, True, 98.244),
])
def test_umi_pathloss_hand_values(d2d, los, expected):
    f = ch.pathloss_umi_los if los else ch.pathloss_umi_nlos
    assert float(f(d2d, FC, HBS_UMI, HUT)) == pytest.approx(expected, abs=0.01)


def test_umi_nlos_never_below_los():
    d = np.linspace(10, 1000, 500)
    assert np.all(ch.pathloss_umi_nlos(d, FC, HBS_UMI, HUT) >= ch.pathloss_umi_los(d, FC, HBS_UMI, HUT))


def test_umi_pathloss_continuous_at_breakpoint():
    dbp = ch.breakpoint_distance_m(FC, HBS_UMI, HUT)
    lo = ch.pathloss_umi_los(dbp - 1e-6, FC, HBS_UMI, HUT)
    hi = ch.pathloss_umi_los(dbp + 1e-6, FC, HBS_UMI, HUT)
    assert float(hi - lo) == pytest.approx(0.0, abs=0.05)


def test_uma_pathloss_hand_values():
    # UMa LOS, d2D=100, hBS=25: d3D = sqrt(100^2 + 23.5^2) = 102.724; d'BP = 4*24*0.5*3.5e9/3e8 = 560 m -> PL1
    # PL1 = 28 + 22*log10(102.724) + 20*log10(3.5) = 28 + 44.257 + 10.881 = 83.138
    assert float(ch.pathloss_uma_los(100.0, FC, HBS_UMA, HUT)) == pytest.approx(83.138, abs=0.01)
    # UMa NLOS': 13.54 + 39.08*log10(102.724) + 10.881 = 13.54 + 78.618 + 10.881 = 103.039
    assert float(ch.pathloss_uma_nlos(100.0, FC, HBS_UMA, HUT)) == pytest.approx(103.039, abs=0.01)


def test_los_probability_umi():
    # 18/50 + exp(-50/36) * (1 - 18/50) = 0.36 + 0.24935*0.64 = 0.51958
    assert float(ch.los_probability_umi(50.0)) == pytest.approx(0.51958, abs=1e-4)
    assert float(ch.los_probability_umi(10.0)) == 1.0
    assert float(ch.los_probability_umi(18.0)) == 1.0


def test_los_probability_uma():
    # 18/100 + exp(-100/63) * (1 - 0.18) = 0.18 + 0.20453*0.82 = 0.34772 (C'=0 for hUT<=13 m)
    assert float(ch.los_probability_uma(100.0, 1.5)) == pytest.approx(0.34772, abs=1e-4)


def test_gaussian_field_statistics():
    rng = np.random.default_rng(1)
    d_corr, res = 10.0, 1.0
    f = ch.periodic_gaussian_fields(rng, 4, 256, 256, res, res, d_corr)
    assert f.mean() == pytest.approx(0.0, abs=0.1)
    assert f.std() == pytest.approx(1.0, abs=0.1)
    # autocorrelation at lag d_corr ~ exp(-1)
    lag = int(d_corr / res)
    r = np.mean(f * np.roll(f, lag, axis=2)) / np.mean(f * f)
    assert r == pytest.approx(np.exp(-1), abs=0.08)
    # independent maps per BS: cross-correlation ~ 0
    assert abs(np.mean(f[0] * f[1])) < 0.1


def test_gaussian_field_inter_site_correlation():
    rng = np.random.default_rng(2)
    f = ch.periodic_gaussian_fields(rng, 2, 128, 128, 1.0, 1.0, 5.0, common_fraction=0.5)
    c = np.corrcoef(f[0].ravel(), f[1].ravel())[0, 1]
    assert c == pytest.approx(0.5, abs=0.1)


def test_fast_fading_rayleigh_stats_and_correlation():
    rng = np.random.default_rng(3)
    ff = ch.FastFading(rng, n_ues=1, n_cells=200, n_branches=1, fc_GHz=3.5, k_factor_dB=9.0)
    speed = np.array([30 / 3.6])
    dt = 0.01
    los = np.zeros((1, 200), bool)
    hs, gains = [], []
    for _ in range(2000):
        gains.append(ff.step(speed, dt, los))
        hs.append(ff.h[0, :, 0].copy())
    g = np.array(gains)
    assert g.mean() == pytest.approx(1.0, abs=0.05)          # unit mean power
    h = np.array(hs)
    r1 = np.mean(h[1:] * np.conj(h[:-1])).real / np.mean(np.abs(h) ** 2)
    fd = speed[0] / (3e8 / 3.5e9)
    assert r1 == pytest.approx(j0(2 * np.pi * fd * dt), abs=0.03)


def test_rician_less_variable_than_rayleigh():
    rng = np.random.default_rng(4)
    ff = ch.FastFading(rng, 1, 500, 1, 3.5, 9.0)
    v = np.array([3.0])
    g_los = np.array([ff.step(v, 0.5, np.ones((1, 500), bool)) for _ in range(200)])
    g_nlos = np.array([ff.step(v, 0.5, np.zeros((1, 500), bool)) for _ in range(200)])
    assert g_los.mean() == pytest.approx(1.0, abs=0.05)
    assert g_los.std() < 0.6 * g_nlos.std()


def test_sinr_two_cells_hand_calc():
    class Dummy:  # minimal stand-in for Channel.sinr_dB
        load = np.array([1.0, 0.5])
        noise_re_mw = 1e-12
    s = np.array([[-80.0, -90.0]])
    sinr = ch.Channel.sinr_dB(Dummy(), s)
    # serving 0: 1e-8 / (0.5*1e-9 + 1e-12); serving 1: 1e-9 / (1e-8 + 1e-12)
    assert sinr[0, 0] == pytest.approx(10 * np.log10(1e-8 / (0.5e-9 + 1e-12)), abs=1e-9)
    assert sinr[0, 1] == pytest.approx(10 * np.log10(1e-9 / (1e-8 + 1e-12)), abs=1e-9)

"""L1 averaging and TS 38.331 L3 filter against hand calculations."""

import numpy as np
import pytest

from hosim import measurement as m


def test_l3_coefficient_values():
    assert m.l3_coefficient(0) == 1.0
    assert m.l3_coefficient(4) == 0.5
    assert m.l3_coefficient(8) == 0.25


def test_l3_filter_hand_calculation_spec_rate():
    # k = 4 -> a = 0.5; input period == reference period -> a_eff == a
    f = m.L3Filter(k=4, input_period_ms=200, reference_period_ms=200)
    out = [float(f.update(np.array(x))) for x in (-80.0, -90.0, -70.0, -70.0)]
    # F1 = M1 = -80; F2 = 0.5*-80 + 0.5*-90 = -85; F3 = 0.5*-85 + 0.5*-70 = -77.5; F4 = -73.75
    assert out == pytest.approx([-80.0, -85.0, -77.5, -73.75])


def test_l3_filter_k0_is_passthrough():
    f = m.L3Filter(k=0, input_period_ms=40, reference_period_ms=200)
    for x in (-80.0, -95.0, -60.0):
        assert float(f.update(np.array(x))) == x


def test_l3_effective_coefficient_preserves_time_constant():
    # 5 inputs at 40 ms must decay a step exactly like 1 input at 200 ms
    a40 = m.l3_effective_coefficient(4, 40, 200)
    assert a40 == pytest.approx(1 - 0.5 ** 0.2)          # 0.129449...
    assert (1 - a40) ** 5 == pytest.approx(1 - 0.5)


def test_l1_filter_linear_average():
    f = m.L1Filter(n_samples=2, shape=(1,))
    assert f.update(np.array([-80.0])).item() == pytest.approx(-80.0)
    # mean of 1e-8 and 1e-9 mW = 5.5e-9 -> -82.596 dBm
    assert f.update(np.array([-90.0])).item() == pytest.approx(10 * np.log10(5.5e-9))
    # window slides: mean of -90 and -90
    assert f.update(np.array([-90.0])).item() == pytest.approx(-90.0)


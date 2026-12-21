import numpy as np
import pytest

from fabspc import cusum, cusum_signals, ewma, imr, xbar_r, xbar_s
from fabspc.constants import c4, constants


def test_published_constants():
    # Values from standard SPC tables (Montgomery, Appendix VI)
    k = constants(5)
    assert k.A2 == pytest.approx(0.577, abs=1e-3)
    assert k.D4 == pytest.approx(2.114, abs=1e-3)
    assert k.D3 == 0.0
    assert c4(5) == pytest.approx(0.9400, abs=1e-4)
    assert constants(5).A3 == pytest.approx(1.427, abs=1e-3)
    assert constants(7).D3 == pytest.approx(0.076, abs=1e-3)


def test_imr_sigma_recovers_true_sigma():
    rng = np.random.default_rng(1)
    x = rng.normal(100, 2.0, 5000)
    i_chart, mr_chart = imr(x)
    assert i_chart.sigma == pytest.approx(2.0, rel=0.05)
    assert i_chart.center == pytest.approx(100, abs=0.1)
    assert np.isnan(mr_chart.values[0])
    # ~0.27% false alarm rate for in-control normal data
    assert len(i_chart.out_of_control()) / x.size < 0.006


def test_baseline_limits_detect_shift():
    rng = np.random.default_rng(2)
    base = rng.normal(0, 1, 100)
    shifted = rng.normal(4, 1, 20)
    i_chart, _ = imr(shifted, baseline=base)
    assert len(i_chart.out_of_control()) > 10


@pytest.mark.parametrize("fn", [xbar_r, xbar_s])
def test_subgroup_charts(fn):
    rng = np.random.default_rng(3)
    sub = rng.normal(10, 1, (2000, 5))
    xb, spread = fn(sub)
    assert xb.sigma == pytest.approx(1.0, rel=0.05)
    assert xb.point_sigma == pytest.approx(1 / np.sqrt(5), rel=0.05)
    assert spread.lcl == 0.0 or spread.lcl >= 0


def test_ewma_detects_small_shift_faster_than_shewhart():
    rng = np.random.default_rng(4)
    x = np.r_[rng.normal(0, 1, 50), rng.normal(1.0, 1, 100)]
    e = ewma(x, lam=0.1, L=2.7, target=0, sigma=1)
    i_chart, _ = imr(x, baseline=x[:50])
    first_ewma = e.out_of_control()[e.out_of_control() >= 50]
    first_shew = i_chart.out_of_control()[i_chart.out_of_control() >= 50]
    assert first_ewma.size
    assert first_shew.size == 0 or first_ewma[0] < first_shew[0]


def test_ewma_limits_widen_to_asymptote():
    e = ewma(np.zeros(200) + np.r_[0, 1] .repeat(100), lam=0.2, target=0, sigma=1)
    w = e.ucl - e.center
    assert w[0] < w[-1]
    assert w[-1] == pytest.approx(3 * np.sqrt(0.2 / 1.8), rel=1e-6)


def test_cusum_signals_on_shift():
    x = np.r_[np.zeros(30), np.ones(30) * 1.5]
    c = cusum(x, target=0, sigma=1)
    sig = cusum_signals(c)
    assert sig.size and sig[0] >= 30 and sig[0] < 36
    assert cusum_signals(cusum(np.zeros(50), target=0, sigma=1)).size == 0


def test_input_validation():
    with pytest.raises(ValueError):
        imr([1.0])
    with pytest.raises(ValueError):
        xbar_r(np.ones(10))
    with pytest.raises(ValueError):
        ewma([1, 2, 3], lam=0)

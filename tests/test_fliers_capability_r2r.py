import numpy as np
import pytest

from fabspc import (EWMAController, FeedforwardEWMAController, capability,
                    classify_violations, hampel, robust_z, run_loop, screen)
from fabspc.simulate import ALDProcess


# ---------- flier screening ----------

def test_robust_z_flags_single_site():
    sites = np.array([100.1, 99.9, 100.0, 100.2, 99.8, 106.0, 100.0, 99.9, 100.1])
    z = robust_z(sites)
    assert np.argmax(np.abs(z)) == 5 and abs(z[5]) > 3.5


def test_screen_removes_flier_but_not_uniform_shift():
    rng = np.random.default_rng(0)
    d = rng.normal(100, 0.3, (3, 9))
    d[1, 4] += 6           # flier on wafer 1
    d[2] += 6              # every site shifted on wafer 2: real excursion
    sr = screen(d)
    assert sr.site_mask[1, 4] and sr.site_mask[1].sum() == 1
    assert not sr.site_mask[2].any()
    assert sr.wafer_mean_clean[1] == pytest.approx(100, abs=0.3)


def test_hampel_isolated_spike_vs_sustained_shift():
    x = np.r_[np.zeros(10), 5, np.zeros(10)] + np.linspace(0, 0.01, 21)
    assert hampel(x)[10]
    y = np.r_[np.zeros(10), np.full(10, 5.0)] + np.linspace(0, 0.01, 20)
    assert not hampel(y)[12]


def test_classify():
    rng = np.random.default_rng(1)
    d = rng.normal(100, 0.3, (20, 9))
    d[5, 2] += 8                     # flier
    d[12:] += 3                      # sustained excursion
    sr = screen(d)
    labels = classify_violations([5, 13], sr, lambda i: abs(sr.wafer_mean_clean[i] - 100) < 1)
    assert labels == {5: "flier", 13: "excursion"}


# ---------- capability ----------

def test_capability_known_values():
    rng = np.random.default_rng(2)
    x = rng.normal(100, 1, 20000)
    cap = capability(x, lsl=94, usl=106)
    assert cap.Cp == pytest.approx(2.0, rel=0.05)
    assert cap.Ppk == pytest.approx(2.0, rel=0.05)
    lo, hi = cap.Cpk_ci
    assert lo < cap.Cpk < hi


def test_capability_one_sided():
    cap = capability(np.random.default_rng(3).normal(0, 1, 500), usl=3)
    assert cap.Cp is None and cap.Cpk == pytest.approx(1.0, rel=0.15)
    with pytest.raises(ValueError):
        capability([1, 2, 3])


# ---------- run-to-run control ----------

def _sim(controller, n=400, seed=7):
    p = ALDProcess(seed=seed, flier_rate=0)
    use = p.usage(n)
    out = run_loop(controller, lambda k, u: p.run(k, u).mean(), n, use,
                   u_open=100 if controller is None else None)
    return out["y"]


def test_ewma_controller_beats_open_loop():
    target = 100.0
    y_open = _sim(None)
    y_ewma = _sim(EWMAController(target, gain=1.0, lam=0.3))
    rmse = lambda y: np.sqrt(np.mean((y - target) ** 2))
    assert rmse(y_ewma) < 0.6 * rmse(y_open)


def test_feedforward_learns_alpha_and_beats_ewma():
    target = 100.0
    ff = FeedforwardEWMAController(target, gain=1.0, alpha=0.0, lam=0.3)
    y_ff = _sim(ff)
    y_ewma = _sim(EWMAController(target, gain=1.0, lam=0.3))
    rmse = lambda y: np.sqrt(np.mean((y[50:] - target) ** 2))
    assert ff.alpha == pytest.approx(0.08, abs=0.03)
    assert rmse(y_ff) <= rmse(y_ewma)


def test_controller_respects_bounds_and_integers():
    c = EWMAController(target=100, gain=1.0, u_min=90, u_max=110)
    c.offset = 50
    assert c.recommend() == 90
    c.offset = 0.4
    assert c.recommend() == round(99.6)

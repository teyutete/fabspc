"""Shewhart, EWMA and CUSUM control charts.

Every chart function takes the data to plot and, optionally, a separate
Phase I (baseline) data set used to set the limits. If no baseline is
given the limits are estimated from the data itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import constants


@dataclass
class ChartResult:
    """Points, center line and control limits for one chart panel."""

    name: str
    values: np.ndarray
    center: float | np.ndarray
    ucl: float | np.ndarray
    lcl: float | np.ndarray
    sigma: float
    extra: dict = field(default_factory=dict)

    @property
    def point_sigma(self) -> float:
        """Standard deviation of the plotted statistic (limit half-width / 3).

        For an individuals chart this equals the process sigma; for an
        X-bar chart it is sigma / sqrt(n). Run rules use this value.
        """
        return float(np.max(np.asarray(self.ucl) - np.asarray(self.center)) / 3)

    def out_of_control(self) -> np.ndarray:
        """Indices of points beyond the control limits (Nelson rule 1)."""
        v = self.values
        return np.flatnonzero((v > self.ucl) | (v < self.lcl))


def _as_1d(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    if a.size < 2:
        raise ValueError("need at least two observations")
    return a


def _as_2d(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("subgrouped data must be 2-D with subgroup size >= 2")
    return a


def imr(data, baseline=None) -> tuple[ChartResult, ChartResult]:
    """Individuals and moving-range (I-MR) charts.

    Sigma is estimated as MR-bar / d2 with span-2 moving ranges, which is
    robust to slow drift in a way the overall standard deviation is not.
    """
    x = _as_1d(data)
    ref = x if baseline is None else _as_1d(baseline)
    mr_ref = np.abs(np.diff(ref))
    mr_bar = mr_ref.mean()
    k = constants(2)
    sigma = mr_bar / k.d2
    center = ref.mean()

    i_chart = ChartResult("Individuals", x, center,
                          center + 3 * sigma, center - 3 * sigma, sigma)
    mr = np.r_[np.nan, np.abs(np.diff(x))]
    mr_chart = ChartResult("Moving Range", mr, mr_bar,
                           k.D4 * mr_bar, k.D3 * mr_bar, sigma)
    return i_chart, mr_chart


def xbar_r(subgroups, baseline=None) -> tuple[ChartResult, ChartResult]:
    """X-bar and R charts for rational subgroups (rows = subgroups)."""
    x = _as_2d(subgroups)
    ref = x if baseline is None else _as_2d(baseline)
    k = constants(x.shape[1])
    xbb = ref.mean(axis=1).mean()
    rbar = np.ptp(ref, axis=1).mean()
    sigma = rbar / k.d2
    xbar = ChartResult("X-bar", x.mean(axis=1), xbb,
                       xbb + k.A2 * rbar, xbb - k.A2 * rbar, sigma)
    r = ChartResult("Range", np.ptp(x, axis=1), rbar,
                    k.D4 * rbar, k.D3 * rbar, sigma)
    return xbar, r


def xbar_s(subgroups, baseline=None) -> tuple[ChartResult, ChartResult]:
    """X-bar and S charts; preferred over X-bar/R for larger subgroups."""
    x = _as_2d(subgroups)
    ref = x if baseline is None else _as_2d(baseline)
    k = constants(x.shape[1])
    xbb = ref.mean(axis=1).mean()
    sbar = ref.std(axis=1, ddof=1).mean()
    sigma = sbar / k.c4
    xbar = ChartResult("X-bar", x.mean(axis=1), xbb,
                       xbb + k.A3 * sbar, xbb - k.A3 * sbar, sigma)
    s = ChartResult("Std Dev", x.std(axis=1, ddof=1), sbar,
                    k.B4 * sbar, k.B3 * sbar, sigma)
    return xbar, s


def ewma(data, lam: float = 0.2, L: float = 3.0, target: float | None = None,
         sigma: float | None = None) -> ChartResult:
    """Exponentially weighted moving average chart with exact (time-varying) limits.

    EWMA charts detect small sustained shifts (0.5-1.5 sigma) much faster
    than Shewhart charts, which is the typical signature of slow tool drift.
    """
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    x = _as_1d(data)
    mu = x.mean() if target is None else target
    if sigma is None:
        sigma = np.abs(np.diff(x)).mean() / constants(2).d2
    z = np.empty_like(x)
    prev = mu
    for i, xi in enumerate(x):
        prev = lam * xi + (1 - lam) * prev
        z[i] = prev
    t = np.arange(1, x.size + 1)
    width = L * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    return ChartResult("EWMA", z, mu, mu + width, mu - width, sigma,
                       extra={"lambda": lam, "L": L})


def cusum(data, k: float = 0.5, h: float = 5.0, target: float | None = None,
          sigma: float | None = None) -> ChartResult:
    """Tabular (two-sided) CUSUM.

    ``k`` and ``h`` are in sigma units. ``values`` holds C+ and
    ``extra['lower']`` holds C-; the decision interval is +/- h*sigma.
    """
    x = _as_1d(data)
    mu = x.mean() if target is None else target
    if sigma is None:
        sigma = np.abs(np.diff(x)).mean() / constants(2).d2
    K, H = k * sigma, h * sigma
    cp = np.zeros_like(x)
    cm = np.zeros_like(x)
    hi = lo = 0.0
    for i, xi in enumerate(x):
        hi = max(0.0, xi - (mu + K) + hi)
        lo = max(0.0, (mu - K) - xi + lo)
        cp[i], cm[i] = hi, lo
    res = ChartResult("CUSUM", cp, 0.0, H, -np.inf, sigma,
                      extra={"lower": cm, "k": k, "h": h, "target": mu})
    return res


def cusum_signals(result: ChartResult) -> np.ndarray:
    """Indices where either side of a CUSUM crosses the decision interval."""
    H = result.ucl
    return np.flatnonzero((result.values > H) | (result.extra["lower"] > H))

"""Process capability and performance indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .constants import constants


@dataclass
class Capability:
    n: int
    mean: float
    sigma_within: float
    sigma_overall: float
    Cp: float | None
    Cpk: float
    Pp: float | None
    Ppk: float
    Cpk_ci: tuple[float, float]
    ppm_expected: float

    def summary(self) -> str:
        def f(v):
            return "  n/a" if v is None else f"{v:5.2f}"
        lo, hi = self.Cpk_ci
        return (f"n={self.n}  mean={self.mean:.4g}  sigma_within={self.sigma_within:.4g}  "
                f"sigma_overall={self.sigma_overall:.4g}\n"
                f"Cp={f(self.Cp)}  Cpk={f(self.Cpk)} (95% CI {lo:.2f}-{hi:.2f})  "
                f"Pp={f(self.Pp)}  Ppk={f(self.Ppk)}  expected PPM out of spec={self.ppm_expected:,.0f}")


def _index(mean, sigma, lsl, usl):
    sides = []
    if usl is not None:
        sides.append((usl - mean) / (3 * sigma))
    if lsl is not None:
        sides.append((mean - lsl) / (3 * sigma))
    k = min(sides)
    p = (usl - lsl) / (6 * sigma) if (usl is not None and lsl is not None) else None
    return p, k


def capability(data, lsl: float | None = None, usl: float | None = None,
               subgroup_size: int = 1, alpha: float = 0.05) -> Capability:
    """Cp/Cpk (within-subgroup sigma) and Pp/Ppk (overall sigma).

    For individuals data (``subgroup_size=1``) within sigma is MR-bar/d2.
    The Cpk confidence interval uses Bissell's normal approximation.
    """
    if lsl is None and usl is None:
        raise ValueError("at least one specification limit is required")
    x = np.asarray(data, dtype=float)
    if subgroup_size == 1:
        x = x.ravel()
        sw = np.abs(np.diff(x)).mean() / constants(2).d2
    else:
        x = x.reshape(-1, subgroup_size)
        sw = np.ptp(x, axis=1).mean() / constants(subgroup_size).d2
        x = x.ravel()
    n = x.size
    mu, so = x.mean(), x.std(ddof=1)
    cp, cpk = _index(mu, sw, lsl, usl)
    pp, ppk = _index(mu, so, lsl, usl)
    zc = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(1 / (9 * n) + cpk ** 2 / (2 * (n - 1)))
    ppm = 0.0
    if usl is not None:
        ppm += stats.norm.sf((usl - mu) / so)
    if lsl is not None:
        ppm += stats.norm.cdf((lsl - mu) / so)
    return Capability(n, mu, sw, so, cp, cpk, pp, ppk,
                      (cpk - zc * se, cpk + zc * se), ppm * 1e6)

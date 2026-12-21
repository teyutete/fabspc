"""Nelson / Western Electric run rules.

Each rule returns the indices of the points at which the rule *fires*
(the last point of the offending pattern), which is when an engineer
would be alerted in a real-time system.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

RULE_DESCRIPTIONS = {
    1: "1 point beyond 3 sigma",
    2: "9 points in a row on the same side of center",
    3: "6 points in a row steadily increasing or decreasing",
    4: "14 points in a row alternating up and down",
    5: "2 of 3 points beyond 2 sigma, same side",
    6: "4 of 5 points beyond 1 sigma, same side",
    7: "15 points in a row within 1 sigma",
    8: "8 points in a row beyond 1 sigma, either side",
}


def _windows(mask: np.ndarray, length: int, need: int) -> np.ndarray:
    """Indices i where at least ``need`` of mask[i-length+1 : i+1] are True."""
    if mask.size < length:
        return np.array([], dtype=int)
    c = np.convolve(mask.astype(int), np.ones(length, dtype=int), "valid")
    return np.flatnonzero(c >= need) + length - 1


def rule1(z):
    return np.flatnonzero(np.abs(z) > 3)


def rule2(z):
    return np.union1d(_windows(z > 0, 9, 9), _windows(z < 0, 9, 9))


def rule3(z):
    d = np.diff(z)
    return np.union1d(_windows(d > 0, 5, 5), _windows(d < 0, 5, 5)) + 1


def rule4(z):
    d = np.sign(np.diff(z))
    alt = d[1:] * d[:-1] < 0          # direction changed
    return _windows(alt, 12, 12) + 2


def rule5(z):
    return np.union1d(_windows(z > 2, 3, 2), _windows(z < -2, 3, 2))


def rule6(z):
    return np.union1d(_windows(z > 1, 5, 4), _windows(z < -1, 5, 4))


def rule7(z):
    return _windows(np.abs(z) < 1, 15, 15)


def rule8(z):
    return _windows(np.abs(z) > 1, 8, 8)


RULES: dict[int, Callable[[np.ndarray], np.ndarray]] = {
    1: rule1, 2: rule2, 3: rule3, 4: rule4,
    5: rule5, 6: rule6, 7: rule7, 8: rule8,
}

WESTERN_ELECTRIC = (1, 2, 5, 6)


def check_rules(values, center: float, sigma: float,
                rules=(1, 2, 3, 4, 5, 6, 7, 8)) -> dict[int, np.ndarray]:
    """Evaluate the selected rules; returns {rule_number: firing indices}.

    NaN values (e.g. the first moving range) never trigger a rule.
    """
    v = np.asarray(values, dtype=float)
    z = (v - center) / sigma
    z = np.where(np.isnan(z), 0.0, z)
    out = {}
    for r in rules:
        idx = RULES[r](z)
        out[r] = np.asarray(idx, dtype=int)
    return out


def violation_mask(results: dict[int, np.ndarray], n: int) -> np.ndarray:
    """Boolean mask of length ``n``: True where any rule fired."""
    m = np.zeros(n, dtype=bool)
    for idx in results.values():
        m[idx] = True
    return m

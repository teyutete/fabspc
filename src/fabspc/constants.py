"""Control chart constants for subgroup sizes 2-10.

d2 and d3 are the standard tabulated values (ASTM E2587 / Montgomery,
*Introduction to Statistical Quality Control*). c4 is computed exactly
from the gamma function. All derived factors (A2, D3, D4, A3, B3, B4)
are computed from these so the relationships are explicit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534,
       7: 2.704, 8: 2.847, 9: 2.970, 10: 3.078}
_D3 = {2: 0.853, 3: 0.888, 4: 0.880, 5: 0.864, 6: 0.848,
       7: 0.833, 8: 0.820, 9: 0.808, 10: 0.797}


def c4(n: int) -> float:
    """Unbiasing constant for the sample standard deviation."""
    if n < 2:
        raise ValueError("c4 requires n >= 2")
    return math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


@dataclass(frozen=True)
class ChartConstants:
    n: int
    d2: float
    d3: float
    c4: float
    A2: float
    D3: float
    D4: float
    A3: float
    B3: float
    B4: float


def constants(n: int) -> ChartConstants:
    """Return the full set of chart constants for subgroup size ``n``."""
    if n not in _D2:
        raise ValueError(f"subgroup size must be between 2 and 10, got {n}")
    d2, d3, cc4 = _D2[n], _D3[n], c4(n)
    s = math.sqrt(1 - cc4 ** 2) / cc4
    return ChartConstants(
        n=n, d2=d2, d3=d3, c4=cc4,
        A2=3 / (d2 * math.sqrt(n)),
        D3=max(0.0, 1 - 3 * d3 / d2),
        D4=1 + 3 * d3 / d2,
        A3=3 / (cc4 * math.sqrt(n)),
        B3=max(0.0, 1 - 3 * s),
        B4=1 + 3 * s,
    )

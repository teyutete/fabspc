"""Synthetic ALD process and metrology simulator.

All data in this repository is generated here. No production or
proprietary fab data is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ALDProcess:
    """A thermal ALD chamber depositing a high-k film.

    Parameters are illustrative, in the range typical of published
    Al2O3 / ZrO2 thermal ALD (~1 A/cycle).
    """

    gpc0: float = 1.00            # angstrom per cycle, fresh precursor
    alpha: float = 0.08           # fractional GPC loss at full depletion
    ampoule_life: int = 200       # runs between precursor refills
    offset_walk: float = 0.15     # random-walk disturbance std (A/run)
    run_noise: float = 0.35       # run-to-run noise (A)
    site_noise: float = 0.40      # within-wafer site noise (A)
    n_sites: int = 9
    flier_rate: float = 0.04      # probability a wafer has a flier site
    flier_size: float = 6.0       # flier magnitude (A)
    seed: int | None = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._offset = 0.0
        self.step_at: int | None = None
        self.step_size: float = 0.0
        self.flier_runs: list[int] = []   # ground truth, for evaluating screens

    def usage(self, n_runs: int) -> np.ndarray:
        """Fraction of ampoule consumed before each run (0 -> 1, then refill)."""
        k = np.arange(n_runs)
        return (k % self.ampoule_life) / self.ampoule_life

    def add_step(self, at: int, size: float) -> "ALDProcess":
        """Inject a real process shift (e.g. a heater or MFC fault)."""
        self.step_at, self.step_size = at, size
        return self

    def run(self, k: int, cycles: float) -> np.ndarray:
        """Process one wafer; returns site thickness measurements (A)."""
        w = (k % self.ampoule_life) / self.ampoule_life
        gpc = self.gpc0 * (1 - self.alpha * w)
        self._offset += self.rng.normal(0, self.offset_walk)
        step = self.step_size if (self.step_at is not None and k >= self.step_at) else 0.0
        mean = gpc * cycles + self._offset + step + self.rng.normal(0, self.run_noise)
        sites = mean + self.rng.normal(0, self.site_noise, self.n_sites)
        if self.rng.random() < self.flier_rate:
            j = self.rng.integers(self.n_sites)
            sites[j] += self.rng.choice([-1, 1]) * self.flier_size
            self.flier_runs.append(k)
        return sites

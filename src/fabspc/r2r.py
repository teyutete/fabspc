"""Run-to-run (R2R) control for drifting deposition processes.

Model
-----
For a cyclic deposition process such as ALD, film thickness is

    y_k = g_k * u_k + b_k + e_k

where ``u_k`` is the number of cycles (the recipe knob), ``g_k`` is the
growth per cycle (GPC), ``b_k`` is an offset/disturbance and ``e_k`` is
noise. Over a precursor-ampoule or chamber-clean lifetime the GPC
degrades in a predictable way as the precursor is depleted:

    g_k = g0 * (1 - alpha * w_k)

where ``w_k`` is a usage measure known *before* the run (e.g. cumulative
precursor dose or wafers since refill). That makes the drift partly
predictable, which is what a **feedforward** term exploits; an **EWMA**
feedback term then removes whatever the model does not explain.

Controllers
-----------
* :class:`EWMAController`         - classic feedback-only EWMA R2R.
* :class:`FeedforwardEWMAController` - feedforward depletion model plus
  EWMA feedback on the residual, with optional online re-estimation of
  ``alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EWMAController:
    """EWMA run-to-run controller on an additive offset."""

    target: float
    gain: float                  # nominal growth per cycle
    lam: float = 0.3
    u_min: int = 1
    u_max: int = 10_000
    integer: bool = True         # cycles are whole numbers
    offset: float = 0.0
    history: list = field(default_factory=list)

    def recommend(self, usage: float | None = None) -> float:
        u = (self.target - self.offset) / self.gain
        if self.integer:
            u = round(u)
        return float(np.clip(u, self.u_min, self.u_max))

    def update(self, u: float, y: float, usage: float | None = None) -> None:
        observed_offset = y - self.gain * u
        self.offset = self.lam * observed_offset + (1 - self.lam) * self.offset
        self.history.append((u, y, self.offset))


@dataclass
class FeedforwardEWMAController:
    """Feedforward depletion compensation plus EWMA feedback.

    ``alpha`` can be given from a characterization study, or learned online
    with recursive least squares (``adapt=True``).
    """

    target: float
    gain: float                  # g0: GPC with a fresh precursor source
    alpha: float = 0.0           # fractional GPC loss per unit usage
    lam: float = 0.3
    adapt: bool = True
    forgetting: float = 0.98
    u_min: int = 1
    u_max: int = 10_000
    integer: bool = True
    offset: float = 0.0
    history: list = field(default_factory=list)

    def __post_init__(self):
        self._P = 1e-2           # RLS covariance for alpha

    def effective_gain(self, usage: float) -> float:
        return self.gain * max(1e-6, 1 - self.alpha * usage)

    def recommend(self, usage: float = 0.0) -> float:
        u = (self.target - self.offset) / self.effective_gain(usage)
        if self.integer:
            u = round(u)
        return float(np.clip(u, self.u_min, self.u_max))

    def update(self, u: float, y: float, usage: float = 0.0) -> None:
        if self.adapt and usage > 0:
            # y - g0*u - offset = -g0*u*w * alpha  (linear in alpha)
            phi = -self.gain * u * usage
            resid = (y - self.gain * u - self.offset) - phi * self.alpha
            k = self._P * phi / (self.forgetting + phi * self._P * phi)
            self.alpha += k * resid
            self._P = (self._P - k * phi * self._P) / self.forgetting
        observed_offset = y - self.effective_gain(usage) * u
        self.offset = self.lam * observed_offset + (1 - self.lam) * self.offset
        self.history.append((u, y, self.offset, self.alpha))


def fit_depletion(u, y, usage) -> tuple[float, float]:
    """Phase I characterization of precursor depletion.

    Fits  y/u = g0 * (1 - alpha * w)  by least squares on historical runs
    (typically one or more full ampoule lifetimes at a fixed recipe) and
    returns ``(g0, alpha)`` for use in :class:`FeedforwardEWMAController`.
    """
    u, y, w = (np.asarray(a, dtype=float) for a in (u, y, usage))
    A = np.c_[np.ones_like(w), w]
    (a, b), *_ = np.linalg.lstsq(A, y / u, rcond=None)
    return float(a), float(-b / a)


def run_loop(controller, process, n_runs: int, usage=None,
             u_open: float | None = None) -> dict:
    """Close the loop between a controller and a process simulator.

    ``process(k, u)`` must return the measured output for run ``k`` at
    recipe setting ``u``. With ``controller=None`` the process runs open
    loop at the fixed recipe ``u_open``.
    """
    if controller is None and u_open is None:
        raise ValueError("open-loop runs need u_open")
    usage = np.zeros(n_runs) if usage is None else np.asarray(usage, dtype=float)
    u_hist, y_hist = np.empty(n_runs), np.empty(n_runs)
    for k in range(n_runs):
        if controller is None:
            u = u_open
        else:
            u = controller.recommend(usage[k])
        y = process(k, u)
        if controller is not None:
            controller.update(u, y, usage[k])
        u_hist[k], y_hist[k] = u, y
    return {"u": u_hist, "y": y_hist}

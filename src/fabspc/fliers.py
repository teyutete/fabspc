"""Metrology flier screening.

A large share of SPC alarms in high-volume fabs are not process
excursions but metrology "fliers": a single bad site measurement
(particle, pattern-recognition miss, edge effect) that drags the wafer
mean or range past a limit. Holding a lot or a tool for a flier costs
cycle time and engineering hours; ignoring a real excursion costs yield.

This module separates the two with two independent checks:

1. **Within-wafer check** - robust z-scores (median / MAD) across the
   measurement sites of one wafer. A flier is one or two sites far from
   the rest; a real shift moves every site together.
2. **Temporal check** - a Hampel filter on the wafer-level statistic.
   A flier is an isolated spike; a real shift persists on the next runs.

A violation is classified as ``"flier"`` when the within-wafer evidence
explains it. The temporal check is optional and intended for metrology
that reports a single value per wafer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAD_SCALE = 1.4826  # makes MAD consistent with sigma for normal data


def robust_z(x, min_scale: float = 0.0) -> np.ndarray:
    """Median/MAD z-scores.

    ``min_scale`` is a floor on the robust sigma. With few sites (5-13 is
    typical for film thickness) the MAD itself is noisy and can be very
    small by chance, so in practice it is floored at the gauge's known
    repeatability. Without a floor a zero MAD falls back to the mean
    absolute deviation.
    """
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = MAD_SCALE * np.nanmedian(np.abs(x - med))
    if mad == 0 and min_scale == 0:
        mad = np.nanmean(np.abs(x - med)) * 1.2533 or 1.0
    return (x - med) / max(mad, min_scale)


def site_fliers(sites, z_thresh: float = 3.5, min_scale: float = 0.0) -> np.ndarray:
    """Boolean mask of flier sites on a single wafer (1-D array of sites)."""
    return np.abs(robust_z(sites, min_scale)) > z_thresh


def clean_mean(sites, z_thresh: float = 3.5, min_scale: float = 0.0,
               max_flier_frac: float = 0.25) -> float:
    """Wafer mean with flier sites removed, for feeding a run-to-run controller."""
    sites = np.asarray(sites, dtype=float)
    m = site_fliers(sites, z_thresh, min_scale)
    if m.mean() > max_flier_frac:
        return float(sites.mean())
    return float(sites[~m].mean())


def hampel(x, window: int = 3, n_sigma: float = 3.0) -> np.ndarray:
    """Hampel identifier: True where x[i] is far from its local median.

    The window is centered, so for real-time use the decision for point i
    is only final once ``window`` further points have arrived.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        w = np.delete(x[lo:hi], i - lo)
        if w.size < 2:
            continue
        med = np.median(w)
        mad = MAD_SCALE * np.median(np.abs(w - med))
        if mad > 0 and abs(x[i] - med) > n_sigma * mad:
            out[i] = True
    return out


@dataclass
class ScreenResult:
    wafer_mean_raw: np.ndarray       # mean of all sites
    wafer_mean_clean: np.ndarray     # mean after dropping flier sites
    wafer_std_raw: np.ndarray        # within-wafer std of all sites
    wafer_std_clean: np.ndarray      # within-wafer std after dropping flier sites
    site_mask: np.ndarray            # (n_wafers, n_sites) True = flier site
    temporal_spike: np.ndarray       # Hampel flags on the raw wafer mean

    @property
    def wafers_with_fliers(self) -> np.ndarray:
        return np.flatnonzero(self.site_mask.any(axis=1))


def screen(site_data, z_thresh: float = 3.5, max_flier_frac: float = 0.25,
           hampel_window: int = 3, min_scale: float = 0.0) -> ScreenResult:
    """Screen a (wafers x sites) array of measurements.

    If more than ``max_flier_frac`` of a wafer's sites look like fliers the
    wafer is treated as genuinely non-uniform and nothing is removed.
    ``min_scale`` is the gauge repeatability floor (see :func:`robust_z`).
    """
    d = np.asarray(site_data, dtype=float)
    if d.ndim != 2:
        raise ValueError("site_data must be 2-D (wafers x sites)")
    mask = np.zeros_like(d, dtype=bool)
    for i, row in enumerate(d):
        m = site_fliers(row, z_thresh, min_scale)
        if m.mean() <= max_flier_frac:
            mask[i] = m
    raw = d.mean(axis=1)
    clean = np.where(mask, np.nan, d)
    return ScreenResult(raw, np.nanmean(clean, axis=1),
                        d.std(axis=1, ddof=1), np.nanstd(clean, axis=1, ddof=1),
                        mask, hampel(raw, hampel_window))


def classify_violations(violations, result: ScreenResult, clean_in_control,
                        use_temporal: bool = False) -> dict[int, str]:
    """Label each violating wafer as ``"flier"`` or ``"excursion"``.

    A violation is a flier when flagged sites exist on that wafer *and*
    the wafer is back within limits once they are removed. With
    ``use_temporal=True`` an isolated spike in the wafer statistic (Hampel
    filter) also counts; this is meant for single-value metrology where no
    site data exist, and is less specific.

    Parameters
    ----------
    violations : iterable of int
        Wafer indices that violated SPC on the raw statistic.
    result : ScreenResult
        Output of :func:`screen`.
    clean_in_control : callable(int) -> bool
        Returns True if wafer ``i`` is within limits after flier removal.
    """
    labels = {}
    for i in violations:
        site_explained = bool(result.site_mask[i].any()) and clean_in_control(i)
        isolated = use_temporal and bool(result.temporal_spike[i])
        labels[int(i)] = "flier" if (site_explained or isolated) else "excursion"
    return labels

"""Matplotlib rendering for control charts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .charts import ChartResult  # noqa: E402

INK, MUTED, LIMIT, ALERT = "#1f2933", "#7b8794", "#c2410c", "#dc2626"


def plot_chart(result: ChartResult, ax=None, violations=None, title=None,
               show_zones: bool = True, units: str = ""):
    """Draw one control chart panel. ``violations`` = indices to highlight."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(1, result.values.size + 1)
    ax.plot(x, result.values, color=INK, lw=1, marker="o", ms=2.5, zorder=3)
    for lim, ls in ((result.ucl, "--"), (result.lcl, "--")):
        if np.all(np.isfinite(lim)):
            ax.plot(x, np.broadcast_to(lim, x.shape), color=LIMIT, ls=ls, lw=1)
    ax.plot(x, np.broadcast_to(result.center, x.shape), color=MUTED, lw=1)
    if show_zones and np.isscalar(result.center) and result.name in ("Individuals", "X-bar"):
        for k in (1, 2):
            for s in (-1, 1):
                ax.axhline(result.center + s * k * result.point_sigma,
                           color=MUTED, lw=0.5, ls=":")
    if violations is not None and len(violations):
        v = np.asarray(violations)
        ax.scatter(x[v], result.values[v], s=36, facecolors="none",
                   edgecolors=ALERT, lw=1.4, zorder=4, label="rule violation")
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title(title or result.name, loc="left", fontsize=10, color=INK)
    ax.set_ylabel(units, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    return ax


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

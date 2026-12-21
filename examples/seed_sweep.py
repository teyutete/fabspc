"""Repeat the controller comparison over many random seeds.

A single simulated run can be lucky. This reports the distribution of the
improvement from adding the feedforward depletion term, over 30 seeds.

Run:  python examples/seed_sweep.py
"""

from __future__ import annotations

import numpy as np

import ald_case_study as cs
from fabspc import (EWMAController, FeedforwardEWMAController, check_rules, clean_mean,
                    fit_depletion, imr, screen, violation_mask)
from fabspc.rules import WESTERN_ELECTRIC
from fabspc.simulate import ALDProcess


def one(seed):
    cs.SEED = seed
    hist = ALDProcess(seed=seed + 1000)
    w = hist.usage(hist.ampoule_life)
    y = np.array([clean_mean(hist.run(k, 100.0), min_scale=cs.GAUGE) for k in range(hist.ampoule_life)])
    g0, a = fit_depletion(np.full_like(y, 100.0), y, w)
    out = {}
    for name, c in (("ewma", EWMAController(cs.TARGET, 1.0, lam=0.3)),
                    ("ff", FeedforwardEWMAController(cs.TARGET, g0, alpha=a, lam=0.3, adapt=False))):
        out[name] = screen(cs.simulate(c)[0], min_scale=cs.GAUGE).wafer_mean_clean[:cs.STEP_AT]
    sigma = imr(out["ewma"][:cs.PHASE1])[0].sigma
    res = {}
    for name, m in out.items():
        res[name + "_rmse"] = np.sqrt(np.mean((m - cs.TARGET) ** 2))
        res[name + "_viol"] = violation_mask(check_rules(m, cs.TARGET, sigma, WESTERN_ELECTRIC), m.size).sum()
    return res


def main(n=30):
    rows = [one(s) for s in range(n)]
    red_v = np.array([100 * (r["ewma_viol"] - r["ff_viol"]) / r["ewma_viol"] for r in rows])
    red_r = np.array([100 * (r["ewma_rmse"] - r["ff_rmse"]) / r["ewma_rmse"] for r in rows])
    print(f"{n} seeds, feedforward + EWMA vs EWMA only:")
    print(f"  SPC violation reduction: median {np.median(red_v):.0f}%  "
          f"(IQR {np.percentile(red_v, 25):.0f}% to {np.percentile(red_v, 75):.0f}%)  "
          f"better in {int((red_v > 0).sum())}/{n} seeds")
    print(f"  RMSE reduction         : median {np.median(red_r):.0f}%  "
          f"(IQR {np.percentile(red_r, 25):.0f}% to {np.percentile(red_r, 75):.0f}%)")


if __name__ == "__main__":
    main()

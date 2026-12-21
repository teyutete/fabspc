"""Command-line interface.

    fabspc analyze data.csv --column thickness --baseline 100 --lsl 95 --usl 105 --plot chart.png
    fabspc analyze sites.csv --sites s1,s2,s3,s4,s5 --screen-fliers --gauge 0.4
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import capability, check_rules, imr, screen, violation_mask, xbar_s
from .rules import RULE_DESCRIPTIONS


def _analyze(args) -> int:
    df = pd.read_csv(args.csv)
    rules = tuple(int(r) for r in args.rules.split(","))

    if args.sites:
        cols = args.sites.split(",")
        data = df[cols].to_numpy(float)
        if args.screen_fliers:
            sr = screen(data, z_thresh=args.z, min_scale=args.gauge)
            print(f"Flier screening: {len(sr.wafers_with_fliers)} of {len(data)} "
                  f"wafers had flier sites removed")
            series = sr.wafer_mean_clean
        else:
            series = data.mean(axis=1)
        if args.screen_fliers:
            chart, _ = imr(series, baseline=series[:args.baseline] if args.baseline else None)
        else:
            chart, _ = xbar_s(data, baseline=data[:args.baseline] if args.baseline else None)
    else:
        series = df[args.column].to_numpy(float)
        chart, _ = imr(series, baseline=series[:args.baseline] if args.baseline else None)

    res = check_rules(chart.values, float(chart.center), chart.point_sigma, rules)
    print(f"{chart.name} chart: CL={float(chart.center):.4g}  "
          f"UCL={float(np.max(chart.ucl)):.4g}  LCL={float(np.min(chart.lcl)):.4g}")
    total = 0
    for r, idx in res.items():
        if len(idx):
            total += len(idx)
            pts = ", ".join(str(i + 1) for i in idx[:10]) + (" ..." if len(idx) > 10 else "")
            print(f"  Rule {r} ({RULE_DESCRIPTIONS[r]}): {len(idx)} at points {pts}")
    if total == 0:
        print("  No rule violations.")

    if args.lsl is not None or args.usl is not None:
        print(capability(series, args.lsl, args.usl).summary())

    if args.plot:
        from .plotting import plot_chart, save
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.4))
        plot_chart(chart, ax, np.flatnonzero(violation_mask(res, chart.values.size)))
        save(fig, args.plot)
        print(f"Chart written to {args.plot}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fabspc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="control chart, run rules and capability for a CSV")
    a.add_argument("csv")
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--column", help="single measurement column (I-MR chart)")
    g.add_argument("--sites", help="comma-separated site columns (one row per wafer)")
    a.add_argument("--screen-fliers", action="store_true", help="remove metrology flier sites first")
    a.add_argument("--z", type=float, default=3.5, help="robust z threshold for fliers")
    a.add_argument("--gauge", type=float, default=0.0,
                   help="gauge repeatability floor for the flier screen (same units as data)")
    a.add_argument("--baseline", type=int, default=0,
                   help="set limits from the first N rows only (Phase I); default all rows")
    a.add_argument("--rules", default="1,2,3,4,5,6,7,8")
    a.add_argument("--lsl", type=float)
    a.add_argument("--usl", type=float)
    a.add_argument("--plot", help="write chart PNG to this path")
    a.set_defaults(func=_analyze)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

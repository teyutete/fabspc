"""ALD thickness control case study (synthetic data).

Scenario
--------
A thermal ALD chamber deposits a 100 A high-k film (spec 97-103 A).

* Growth per cycle falls ~8% as the precursor ampoule depletes, then
  jumps back when the ampoule is refilled every 200 runs (a sawtooth).
* The chamber offset random-walks run to run.
* 4% of wafers have one metrology flier site (+/- 6 A).
* At run 521 a real +2.5 A process shift occurs (e.g. a heater fault).

Three strategies are compared on identical disturbance sequences:

  1. Open loop (fixed recipe)
  2. EWMA feedback run-to-run control
  3. Feedforward depletion model (characterized in Phase I) + EWMA feedback

Both controllers receive flier-screened wafer means. Control limits are
set the standard way: Phase I limits (I-MR, MR-bar/d2) from the first 150
runs of the incumbent EWMA process, then applied unchanged everywhere.

Run:  python examples/ald_case_study.py
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import numpy as np

from fabspc import (EWMAController, FeedforwardEWMAController, capability,
                    check_rules, classify_violations, clean_mean, ewma,
                    fit_depletion, imr, screen, violation_mask)
from fabspc.charts import ChartResult
from fabspc.constants import constants
from fabspc.plotting import ALERT, MUTED, plot_chart, save
from fabspc.rules import WESTERN_ELECTRIC
from fabspc.simulate import ALDProcess

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

N, TARGET, LSL, USL = 700, 100.0, 97.0, 103.0
STEP_AT, STEP = 520, 2.5          # 0-based index; shift starts at run 521
PHASE1 = 150
SEED = 11
GAUGE = 0.4                       # metrology repeatability (A): flier-screen floor


def simulate(controller):
    """Run N wafers; returns (sites array, recipe cycles, process object)."""
    proc = ALDProcess(seed=SEED).add_step(STEP_AT, STEP)
    usage = proc.usage(N)
    sites = np.empty((N, proc.n_sites))
    u_hist = np.empty(N)
    for k in range(N):
        u = 100.0 if controller is None else controller.recommend(usage[k])
        s = proc.run(k, u)
        if controller is not None:
            controller.update(u, clean_mean(s, min_scale=GAUGE), usage[k])
        sites[k], u_hist[k] = s, u
    return sites, u_hist, proc


def limits(values, center, sigma) -> ChartResult:
    return ChartResult("Individuals", values, center, center + 3 * sigma, center - 3 * sigma, sigma)


def main():
    # ---------- Phase I: characterize depletion ----------
    hist = ALDProcess(seed=SEED + 100)            # independent historical data
    w_hist = hist.usage(hist.ampoule_life)
    y_hist = np.array([clean_mean(hist.run(k, 100.0), min_scale=GAUGE)
                       for k in range(hist.ampoule_life)])
    g0, alpha = fit_depletion(np.full_like(y_hist, 100.0), y_hist, w_hist)
    print(f"Phase I depletion fit (one ampoule, open loop): g0 = {g0:.3f} A/cycle, "
          f"alpha = {alpha:.3f}   [true 1.000, 0.080]")

    runs = {
        "Open loop": simulate(None),
        "EWMA R2R": simulate(EWMAController(TARGET, gain=1.0, lam=0.3)),
        "Feedforward + EWMA": simulate(
            FeedforwardEWMAController(TARGET, gain=g0, alpha=alpha, lam=0.3, adapt=False)),
    }
    means = {k: screen(v[0], min_scale=GAUGE).wafer_mean_clean for k, v in runs.items()}

    # Phase I control limits from the incumbent (EWMA R2R) process
    base, _ = imr(means["EWMA R2R"][:PHASE1])
    sigma = base.sigma
    print(f"Phase I control limits (EWMA R2R, runs 1-{PHASE1}): "
          f"{TARGET:.1f} +/- {3 * sigma:.2f} A")

    # ---------- 1. controller comparison ----------
    print(f"\nController comparison, runs 1-{STEP_AT} (before the injected shift)")
    print(f"{'Strategy':<22}{'RMSE (A)':>9}{'Ppk':>7}{'Out of spec':>13}{'WE violations':>15}")
    rows = {}
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, sharey=True)
    for ax, (name, y) in zip(axes, means.items()):
        pre = y[:STEP_AT]
        nv = int(violation_mask(check_rules(pre, TARGET, sigma, WESTERN_ELECTRIC), STEP_AT).sum())
        oos = int(((pre < LSL) | (pre > USL)).sum())
        rmse = float(np.sqrt(np.mean((pre - TARGET) ** 2)))
        ppk = capability(pre, LSL, USL).Ppk
        rows[name] = nv
        print(f"{name:<22}{rmse:>9.2f}{ppk:>7.2f}{oos:>13d}{nv:>15d}")
        v_all = np.flatnonzero(violation_mask(check_rules(y, TARGET, sigma, WESTERN_ELECTRIC), N))
        plot_chart(limits(y, TARGET, sigma), ax, v_all,
                   title=f"{name}   RMSE {rmse:.2f} A   Ppk {ppk:.2f}", units="Thickness (A)")
        ax.axvline(STEP_AT + 1, color=MUTED, lw=0.8)
        for r in range(200, N, 200):
            ax.axvline(r + 1, color=MUTED, lw=0.5, ls=(0, (2, 3)))
        if ax.get_legend():
            ax.get_legend().remove()
    axes[0].set_ylim(TARGET - 6, TARGET + 6)
    axes[0].text(STEP_AT + 4, TARGET + 5.5, "real +2.5 A shift", fontsize=8, color=MUTED, va="top")
    axes[0].text(204, TARGET + 5.5, "ampoule refill", fontsize=8, color=MUTED, va="top")
    axes[-1].set_xlabel("Run")
    save(fig, OUT / "controller_comparison.png")
    red = 100 * (rows["EWMA R2R"] - rows["Feedforward + EWMA"]) / rows["EWMA R2R"]
    print(f"Feedforward + EWMA vs EWMA only: {red:.0f}% fewer Western Electric violations")

    # ---------- 2. flier screening ----------
    # Fab SPC normally charts both the wafer mean and the within-wafer
    # spread (uniformity). A single bad site barely moves a 9-site mean
    # but inflates the spread, so most flier alarms land on the S chart.
    sites, _, proc = runs["Feedforward + EWMA"]
    sr = screen(sites, min_scale=GAUGE)
    truth = set(proc.flier_runs)
    found = set(sr.wafers_with_fliers.tolist())
    n_sites = sites.shape[1]
    k = constants(n_sites)
    sbar = screen(runs["EWMA R2R"][0][:PHASE1], min_scale=GAUGE).wafer_std_clean.mean()
    s_ucl, s_lcl = k.B4 * sbar, k.B3 * sbar
    m_ucl, m_lcl = TARGET + 3 * sigma, TARGET - 3 * sigma

    def alarms(mean, std):
        return np.flatnonzero((mean > m_ucl) | (mean < m_lcl) | (std > s_ucl) | (std < s_lcl))

    v_raw = alarms(sr.wafer_mean_raw, sr.wafer_std_raw)
    v_clean = alarms(sr.wafer_mean_clean, sr.wafer_std_clean)
    labels = classify_violations(
        v_raw, sr, lambda i: (m_lcl <= sr.wafer_mean_clean[i] <= m_ucl)
        and (s_lcl <= sr.wafer_std_clean[i] <= s_ucl))
    fl = sorted(i for i, l in labels.items() if l == "flier")
    ex = sorted(i for i, l in labels.items() if l == "excursion")
    tp = sum(1 for i in fl if i in truth)
    raw_flier_alarms = sum(1 for i in v_raw if i in truth)

    print("\nFlier screening (Feedforward + EWMA run; X-bar + S charts, rule 1)")
    print(f"  site-level: {len(truth)} true flier wafers, {len(found)} flagged, "
          f"{len(truth & found)} caught (recall {len(truth & found) / len(truth):.0%}, "
          f"precision {len(truth & found) / max(1, len(found)):.0%})")
    print(f"  SPC alarms on raw data          : {len(v_raw)}")
    print(f"    caused by a flier (truth)     : {raw_flier_alarms} "
          f"({raw_flier_alarms / max(1, len(v_raw)):.0%} of alarms)")
    print(f"    labelled flier                : {len(fl)} ({tp} correct)")
    print(f"    labelled excursion            : {len(ex)}")
    print(f"  SPC alarms after screening      : {len(v_clean)}")
    after = v_clean[v_clean >= STEP_AT]
    if after.size:
        print(f"  real shift (run {STEP_AT + 1}) still alarmed at run {after[0] + 1}")

    x = np.arange(1, N + 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for ax, std, v, title in (
            (axes[0], sr.wafer_std_raw, v_raw, f"Raw data: {len(v_raw)} alarms (mean or spread)"),
            (axes[1], sr.wafer_std_clean, v_clean, f"After flier screening: {len(v_clean)} alarms")):
        ax.plot(x, std, color="#1f2933", lw=1, marker="o", ms=2.5)
        ax.axhline(s_ucl, color="#c2410c", ls="--", lw=1)
        ax.axhline(sbar, color=MUTED, lw=1)
        ax.axvline(STEP_AT + 1, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Within-wafer std (A)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    if fl:
        axes[0].scatter(np.array(fl) + 1, sr.wafer_std_raw[fl], marker="x", color=ALERT, s=34,
                        zorder=5, label="labelled metrology flier")
        axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[0].set_ylim(0, max(sr.wafer_std_raw.max() * 1.05, s_ucl * 1.2))
    axes[1].set_ylim(axes[0].get_ylim())
    axes[-1].set_xlabel("Run")
    save(fig, OUT / "flier_screening.png")

    # ---------- 3. small-shift detection ----------
    e = ewma(sr.wafer_mean_clean, lam=0.15, L=2.8, target=TARGET, sigma=sigma)
    sig = e.out_of_control()
    first = sig[sig >= STEP_AT]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    plot_chart(e, ax, sig, title="EWMA chart (lambda 0.15, L 2.8) on screened data",
               units="Thickness (A)")
    ax.axvline(STEP_AT + 1, color=MUTED, lw=0.8)
    ax.set_xlabel("Run")
    save(fig, OUT / "ewma_detection.png")
    if first.size:
        print(f"  EWMA chart flags the shift at run {first[0] + 1} "
              f"({first[0] - STEP_AT + 1} run(s) after onset)")
    print(f"\nFigures written to {OUT.relative_to(OUT.parents[1])}/")


if __name__ == "__main__":
    main()

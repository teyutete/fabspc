# fabspc

**Statistical process control, metrology flier screening and run-to-run control for semiconductor manufacturing.**

[![tests](https://github.com/teyutete/fabspc/actions/workflows/ci.yml/badge.svg)](https://github.com/teyutete/fabspc/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25668503.svg)](https://doi.org/10.5281/zenodo.25668503)

`fabspc` is an open-source Python toolkit for the day-to-day statistical work of a fab process engineer: control charts and run rules, process capability, separating metrology fliers from real excursions, and compensating predictable tool drift with run-to-run (R2R) control. It is written for thin-film deposition (ALD, CVD, diffusion furnaces), but the methods apply to any batch or single-wafer process measured run by run.

Most open-source SPC libraries stop at control charts. In a fab, charts are only part of the job. Engineers also have to deal with:

* **Predictable drift.** Precursor depletion, chamber wall build-up and consumable wear move the process in a known direction. Feedback-only control is always one step behind; a feedforward model can act before the wafer is processed.
* **False alarms from metrology.** One bad measurement site can push a wafer past a limit, put a lot on hold and pull an engineer away from real problems. Screening these fliers without masking real excursions is a recurring, mostly hand-done task.

`fabspc` handles both in a tested, documented library.

## What's included

| Module | Contents |
|---|---|
| `fabspc.charts` | I-MR, X-bar/R, X-bar/S, EWMA (exact time-varying limits), two-sided tabular CUSUM. Phase I baseline support. |
| `fabspc.rules` | All eight Nelson rules, with the Western Electric subset. Returns the index where each rule fires. |
| `fabspc.capability` | Cp, Cpk, Pp, Ppk, Cpk confidence interval (Bissell), expected PPM out of spec. |
| `fabspc.fliers` | Within-wafer robust z-score (median/MAD with gauge-repeatability floor), Hampel temporal filter, flier vs. excursion classification. |
| `fabspc.r2r` | EWMA R2R controller; feedforward depletion + EWMA controller with optional online (RLS) parameter learning; Phase I depletion characterization; closed-loop simulation harness. |
| `fabspc.simulate` | Synthetic ALD process: depleting precursor, random-walk chamber offset, metrology fliers, injectable process shifts. |
| `fabspc.cli` | `fabspc analyze` command for CSV files. |

## Install

```bash
git clone https://github.com/teyutete/fabspc.git
cd fabspc
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import numpy as np
from fabspc import imr, check_rules, capability, WESTERN_ELECTRIC

x = np.loadtxt("thickness.txt")
i_chart, mr_chart = imr(x, baseline=x[:100])          # Phase I limits from first 100 runs
alarms = check_rules(i_chart.values, i_chart.center, i_chart.point_sigma, WESTERN_ELECTRIC)
print(capability(x, lsl=95, usl=105).summary())
```

Screening fliers from multi-site metrology and feeding a run-to-run controller:

```python
from fabspc import screen, clean_mean, FeedforwardEWMAController, fit_depletion

sr = screen(sites, min_scale=0.4)            # sites: (wafers x measurement sites)
print(sr.wafers_with_fliers)

g0, alpha = fit_depletion(cycles_hist, thickness_hist, usage_hist)   # Phase I characterization
ctrl = FeedforwardEWMAController(target=100, gain=g0, alpha=alpha, lam=0.3, adapt=False)
cycles = ctrl.recommend(usage=0.42)                   # recipe for the next run
ctrl.update(cycles, clean_mean(next_wafer_sites, min_scale=0.4), usage=0.42)
```

Command line:

```bash
fabspc analyze data/sample_ald_thickness.csv \
    --sites site1,site2,site3,site4,site5,site6,site7,site8,site9 \
    --screen-fliers --gauge 0.4 --baseline 100 --lsl 95 --usl 105 --plot chart.png
```

## Case study: ALD thickness control (synthetic)

`examples/ald_case_study.py` simulates 700 runs of a thermal ALD chamber depositing a 100 Å film (spec 97–103 Å). Growth per cycle falls about 8% over each precursor ampoule and jumps back at refill. The chamber offset random-walks, 4% of wafers have one flier site, and a real +2.5 Å shift starts at run 521. All three strategies see the same disturbance sequence, and control limits come from a Phase I baseline of the incumbent EWMA process.

```bash
python examples/ald_case_study.py
python examples/seed_sweep.py
```

### Feedforward depletion compensation

![controller comparison](docs/figures/controller_comparison.png)

| Strategy (runs 1–520) | RMSE (Å) | Ppk | Out of spec | Western Electric violations |
|---|---|---|---|---|
| Open loop | 2.94 | 0.19 | 174 | 454 |
| EWMA R2R | 0.92 | 1.07 | 7 | 72 |
| Feedforward + EWMA | **0.58** | **1.70** | **0** | **46** |

The EWMA-only controller overshoots after every ampoule refill because it has to *observe* the GPC jump before it can react. The feedforward term knows the ampoule state before the run starts. Over 30 random seeds (`seed_sweep.py`), adding feedforward cut SPC violations by a median of **41%** (IQR 20–51%; better in 29 of 30 seeds) and thickness RMSE by a median of **38%**.

### Flier screening

![flier screening](docs/figures/flier_screening.png)

Charting both the wafer mean and the within-wafer standard deviation, 51 SPC alarms fire on raw data. 29 of them (57%) are caused by a single bad metrology site. The screen caught all 29 flier wafers at site level (recall 100%, precision 91%) and labelled 28 of the 29 flier alarms correctly, with no real excursion labelled as a flier. After screening, the real shift at run 521 still alarms on the first affected wafer.

### Detecting small shifts

![EWMA detection](docs/figures/ewma_detection.png)

## Design notes

* **Sigma estimation.** Shewhart limits use within-subgroup (MR-bar/d2, R-bar/d2, S-bar/c4) estimates, so slow drift shows up as violations rather than widening the limits. Constants are tested against published tables.
* **Gauge floor in the flier screen.** With 5–13 measurement sites, the MAD of one wafer is itself noisy and can be tiny by chance, which flags normal sites as fliers. Flooring the robust scale at the gauge's known repeatability cut false flier flags in the case study from 93 to 3.
* **Wafers that are genuinely non-uniform** (more than 25% of sites flagged) are left alone, so a real uniformity excursion can't be "screened" away.
* **Integer recipes.** Controllers round to whole cycles and respect min/max bounds, as a real recipe would.

## Data

All data in this repository is synthetic, generated by `fabspc.simulate`. Process parameters are illustrative and roughly in line with published thermal-ALD growth rates. No proprietary or production data is used.

## Roadmap

* Multivariate SPC (Hotelling T², MEWMA) for multi-parameter tool data
* Autocorrelation-aware limits (residual charts on ARIMA/EWMA forecasts)
* Spatial wafer-map features (radial/edge signatures) in the flier screen
* Streaming interface for real-time use with fab MES/FDC exports

## Citation

If you use `fabspc` in your work, please cite it with the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).

## Author

Temitayo Okeowo: process engineer (thin-film deposition / diffusion) with an MS in Engineering Data Science & AI.

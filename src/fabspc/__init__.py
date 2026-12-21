"""fabspc - statistical process control and run-to-run control for
semiconductor manufacturing."""

from .capability import Capability, capability
from .charts import ChartResult, cusum, cusum_signals, ewma, imr, xbar_r, xbar_s
from .fliers import classify_violations, clean_mean, hampel, robust_z, screen
from .r2r import EWMAController, FeedforwardEWMAController, fit_depletion, run_loop
from .rules import RULE_DESCRIPTIONS, WESTERN_ELECTRIC, check_rules, violation_mask

__version__ = "0.1.0"

__all__ = [
    "Capability", "capability",
    "ChartResult", "imr", "xbar_r", "xbar_s", "ewma", "cusum", "cusum_signals",
    "screen", "clean_mean", "robust_z", "hampel", "classify_violations",
    "EWMAController", "FeedforwardEWMAController", "fit_depletion", "run_loop",
    "check_rules", "violation_mask", "RULE_DESCRIPTIONS", "WESTERN_ELECTRIC",
]

"""drift-detection — data & prediction drift monitoring.

Per-feature PSI and KS statistics roll up to a dataset-level drift verdict, validated on
labeled batches with a gate that no real drift is ever missed. Pure numpy/pandas, fully
offline and reproducible.
"""

from __future__ import annotations

from drift_detect.config import THRESHOLDS, Settings
from drift_detect.detector import DriftDetector
from drift_detect.evals import EvalReport, evaluate
from drift_detect.monitor import run_monitor
from drift_detect.schemas import DriftReport, FeatureDrift, Severity
from drift_detect.synth import make_batches, make_reference

__version__ = "0.1.0"

__all__ = [
    "THRESHOLDS",
    "DriftDetector",
    "DriftReport",
    "EvalReport",
    "FeatureDrift",
    "Settings",
    "Severity",
    "evaluate",
    "make_batches",
    "make_reference",
    "run_monitor",
    "__version__",
]

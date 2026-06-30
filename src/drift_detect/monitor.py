"""Monitor a reference distribution against a stream of production batches."""

from __future__ import annotations

import pandas as pd

from drift_detect.config import Settings
from drift_detect.detector import DriftDetector
from drift_detect.schemas import DriftReport
from drift_detect.synth import make_batches, make_reference


def run_monitor(
    settings: Settings | None = None,
    reference: pd.DataFrame | None = None,
    batches: list[tuple[str, pd.DataFrame, bool]] | None = None,
) -> list[tuple[str, DriftReport, bool]]:
    settings = settings or Settings()
    reference = reference if reference is not None else make_reference(seed=settings.seed)
    batches = batches if batches is not None else make_batches(seed=settings.seed + 1)
    detector = DriftDetector(settings)
    return [(name, detector.detect(reference, batch), label) for name, batch, label in batches]

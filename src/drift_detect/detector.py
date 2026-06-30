"""The drift detector — per-feature PSI / KS, rolled up to a dataset verdict."""

from __future__ import annotations

import pandas as pd

from drift_detect.config import Settings
from drift_detect.metrics import ks_statistic, psi_categorical, psi_numeric
from drift_detect.schemas import DriftReport, FeatureDrift, Severity


def _severity(psi: float, ks: float | None, settings: Settings) -> Severity:
    if psi >= settings.psi_significant or (ks is not None and ks >= settings.ks_threshold):
        return Severity.SIGNIFICANT
    if psi >= settings.psi_moderate:
        return Severity.MODERATE
    return Severity.NONE


class DriftDetector:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def detect(
        self, reference: pd.DataFrame, current: pd.DataFrame, columns: list[str] | None = None
    ) -> DriftReport:
        cols = columns or list(reference.columns)
        features: list[FeatureDrift] = []
        for col in cols:
            if pd.api.types.is_numeric_dtype(reference[col]):
                psi = psi_numeric(reference[col].to_numpy(), current[col].to_numpy(), self.settings.bins)
                ks = ks_statistic(reference[col].to_numpy(), current[col].to_numpy())
                features.append(
                    FeatureDrift(
                        name=col,
                        kind="numeric",
                        psi=round(psi, 4),
                        ks=round(ks, 4),
                        severity=_severity(psi, ks, self.settings),
                    )
                )
            else:
                psi = psi_categorical(list(reference[col]), list(current[col]))
                features.append(
                    FeatureDrift(
                        name=col,
                        kind="categorical",
                        psi=round(psi, 4),
                        ks=None,
                        severity=_severity(psi, None, self.settings),
                    )
                )
        return DriftReport(features=features)

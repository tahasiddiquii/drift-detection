"""Typed drift results."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    NONE = "none"
    MODERATE = "moderate"
    SIGNIFICANT = "significant"


class FeatureDrift(BaseModel):
    name: str
    kind: str  # "numeric" | "categorical"
    psi: float
    ks: float | None = None  # numeric only
    severity: Severity = Severity.NONE

    @property
    def drifted(self) -> bool:
        return self.severity == Severity.SIGNIFICANT


class DriftReport(BaseModel):
    features: list[FeatureDrift] = Field(default_factory=list)

    @property
    def drifted_features(self) -> list[FeatureDrift]:
        return [f for f in self.features if f.drifted]

    @property
    def n_drifted(self) -> int:
        return len(self.drifted_features)

    @property
    def dataset_drifted(self) -> bool:
        return self.n_drifted > 0

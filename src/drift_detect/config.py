"""Configuration + drift thresholds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    psi_moderate: float = 0.10  # PSI in [0.10, 0.25): watch
    psi_significant: float = 0.25  # PSI >= 0.25: drifted
    ks_threshold: float = 0.10  # KS statistic >= 0.10: drifted
    bins: int = 10
    seed: int = 0


# Monitoring gate: how the detector itself is validated on labeled batches.
THRESHOLDS = {
    "detection_accuracy": 0.90,
    "missed_drift": 0.0,  # never miss real drift
    "false_alarms": 0.0,  # never alarm on a stable batch
}

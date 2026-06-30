"""Detector behavior on labeled batches."""

from __future__ import annotations

from drift_detect.detector import DriftDetector
from drift_detect.synth import make_batches, make_reference


def _batch(name: str):
    return next(df for n, df, _ in make_batches() if n == name)


def test_stable_batch_has_no_drift():
    report = DriftDetector().detect(make_reference(), _batch("stable"))
    assert not report.dataset_drifted


def test_mean_shift_flags_that_feature():
    report = DriftDetector().detect(make_reference(), _batch("amount_shift"))
    assert report.dataset_drifted
    assert "amount" in [f.name for f in report.drifted_features]


def test_variance_shift_flags_age():
    report = DriftDetector().detect(make_reference(), _batch("age_spread"))
    assert "age" in [f.name for f in report.drifted_features]


def test_categorical_shift_flags_region():
    report = DriftDetector().detect(make_reference(), _batch("region_shift"))
    assert "region" in [f.name for f in report.drifted_features]

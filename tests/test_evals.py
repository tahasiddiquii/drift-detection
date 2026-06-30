"""Monitor validation + gate."""

from __future__ import annotations

import pytest

from drift_detect.evals import evaluate


@pytest.fixture(scope="module")
def report():
    return evaluate()


def test_gate_passes(report):
    assert report.passed(), f"gate failed on: {report.failures()}"


def test_no_missed_drift_or_false_alarms(report):
    assert report.aggregate["missed_drift"] == 0.0
    assert report.aggregate["false_alarms"] == 0.0


def test_perfect_detection(report):
    assert report.aggregate["detection_accuracy"] == 1.0

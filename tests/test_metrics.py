"""Drift statistics."""

from __future__ import annotations

import numpy as np

from drift_detect.metrics import ks_statistic, psi_categorical, psi_numeric


def test_psi_low_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3000), rng.normal(0, 1, 3000)
    assert psi_numeric(a, b) < 0.10


def test_psi_high_for_mean_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3000), rng.normal(1.0, 1, 3000)
    assert psi_numeric(a, b) > 0.25


def test_ks_detects_shift_and_is_zero_for_identical():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3000), rng.normal(1.0, 1, 3000)
    assert ks_statistic(a, b) > 0.10
    assert ks_statistic(a, a) == 0.0


def test_categorical_psi():
    a = ["us"] * 60 + ["eu"] * 30 + ["apac"] * 10
    assert psi_categorical(a, a) < 1e-6
    b = ["us"] * 30 + ["eu"] * 30 + ["apac"] * 40
    assert psi_categorical(a, b) > 0.25

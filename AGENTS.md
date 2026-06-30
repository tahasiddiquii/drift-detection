# Agent / contributor guide

Orientation for an AI agent or new contributor working in this repo.

## What this is

**Data & prediction drift monitoring.** Per-feature PSI and KS statistics roll up to a
dataset-level drift verdict, validated on labeled batches with a gate that no real drift is
ever missed. **Pure numpy/pandas** (no SciPy), fully offline and reproducible.

## Layout

```
src/drift_detect/
  metrics.py    PSI (numeric + categorical) and the KS statistic
  detector.py   per-feature drift + dataset verdict (DriftReport)
  synth.py      reference distribution + labeled drifted/stable batches
  monitor.py    run the detector over a stream of batches
  evals.py      validate the detector on labels + gate (THRESHOLDS)
  cli.py        monitor / detect / eval / demo
tests/          one file per module
reports/        drift_report_example.md (committed proof)
```

## Conventions

- Python 3.11+ (CI pins 3.12). `from __future__ import annotations` everywhere. Ruff for
  lint/format (`make fmt`, `make lint`); line length 110.
- **Numeric → PSI + KS, categorical → PSI.** A feature is drifted at PSI ≥ 0.25 or KS ≥ 0.10;
  PSI in [0.10, 0.25) is "moderate / watch". Thresholds live in `config.py`.
- **Asymmetric gate.** `missed_drift` and `false_alarms` must both be exactly 0 — a monitor
  that misses drift is useless, one that cries wolf gets muted.
- **Never hand-write metrics.** Every number comes from `evaluate()`. Change behavior,
  regenerate (`make report`), update the README.

## Definition of done

```bash
make lint     # ruff clean
make test     # all tests pass
make eval     # gate exits 0 (detection_accuracy >= 0.90, missed_drift == 0, false_alarms == 0)
```

The same checks run in CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Extending

- Real data: pass your reference/current frames to `DriftDetector.detect` or `run_monitor`.
- New test (KS p-value, chi-square, Wasserstein): add to `metrics.py` + a test, wire into the detector.
- Alerting: act on `DriftReport.dataset_drifted` / `drifted_features` downstream.

# Architecture

How a production batch is compared to the reference and turned into an actionable verdict.

## Flow

```mermaid
flowchart LR
    REF[(reference distribution)] --> DET[DriftDetector]
    CUR[(current batch)] --> DET
    DET -->|per numeric feature| NUM[PSI + KS]
    DET -->|per categorical feature| CAT[PSI]
    NUM --> ROLL[severity per feature]
    CAT --> ROLL
    ROLL --> VERDICT{any feature significant?}
    VERDICT -->|yes| DRIFT[dataset drifted → alert]
    VERDICT -->|no| OK[stable]
```

## The two statistics

- **PSI (Population Stability Index)** bins the reference distribution into deciles and
  measures how much probability mass moved between bins:
  $\mathrm{PSI} = \sum_i (c_i - r_i)\,\ln(c_i / r_i)$.
  The industry rules of thumb: < 0.10 stable, 0.10–0.25 moderate, ≥ 0.25 significant.
- **Kolmogorov-Smirnov statistic** is the largest gap between the two empirical CDFs —
  sensitive to shape changes (e.g. a variance shift) that a coarse PSI binning can soften.

A numeric feature is flagged at **PSI ≥ 0.25 or KS ≥ 0.10**; a categorical feature uses PSI
over category frequencies. Both are a few lines of numpy ([metrics.py](src/drift_detect/metrics.py)) —
no SciPy dependency.

## Numeric *and* prediction drift

The same machinery covers input drift (feature distributions move) and **prediction drift**
(the model's output-score distribution moves) — just point the detector at the score column.
In the sample, the `score_drift` batch is caught exactly this way.

## Why the gate is asymmetric

The detector is validated on labeled batches: four with an injected shift, one resampled from
the same distribution. The gate ([evals.py](src/drift_detect/evals.py)) demands **missed_drift
= 0** (a monitor that misses drift lets a model rot silently) **and false_alarms = 0** (a
monitor that pages on noise gets muted and then ignored). Detection accuracy is reported, but
those two zeros are what fail the build.

## Reproducibility

Reference and batches are generated from fixed seeds; PSI/KS are deterministic. `make report`
regenerates every number in the README and
[example report](reports/drift_report_example.md).

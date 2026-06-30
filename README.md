# drift-detection

> **Catch the moment your model's world changes.** Per-feature **PSI** and **KS** statistics
> roll up to a dataset-level drift verdict — input *and* prediction drift — validated on
> labeled batches with a gate that **never misses real drift and never cries wolf**. Pure
> numpy/pandas, no SciPy, **fully offline**.

[![CI](https://github.com/tahasiddiquii/drift-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/drift-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A model that passed every test at launch still rots when the data it sees drifts away from
what it trained on — the silent failure mode the 2026 MLOps guides keep flagging. This repo is
the monitoring layer: it quantifies drift per feature, decides whether to alert, and — true to
the rest of my portfolio — **validates the detector itself behind a gate**.

## What this demonstrates

| Capability | Where |
| --- | --- |
| PSI + KS statistics from scratch (no SciPy) | [metrics.py](src/drift_detect/metrics.py) |
| Per-feature → dataset drift verdict | [detector.py](src/drift_detect/detector.py) |
| Input **and** prediction-score drift | [synth.py](src/drift_detect/synth.py) (`score_drift`) |
| Detector validated on labels + asymmetric gate | [evals.py](src/drift_detect/evals.py) |

## Quickstart

```bash
make dev            # venv + install -e ".[dev]"

drift-detect monitor              # check every batch vs the reference
drift-detect detect --batch age_spread    # per-feature PSI/KS for one batch
drift-detect eval                 # validate the detector + gate
```

No keys, no data files — reference and batches are generated from fixed seeds.

## What it catches

`drift-detect monitor` over the sample batches:

| batch | verdict | drifted feature |
| --- | --- | --- |
| stable | ✅ ok | — |
| amount_shift | 🔴 DRIFT | amount (mean shift) |
| age_spread | 🔴 DRIFT | age (variance shift) |
| region_shift | 🔴 DRIFT | region (categorical) |
| score_drift | 🔴 DRIFT | score (**prediction drift**) |

Each injected shift is caught on the *right* feature, and the resampled-but-identical batch is
left alone.

## Validation — an asymmetric gate

`drift-detect eval` scores the detector against the labels
([report](reports/drift_report_example.md)):

| metric | value | threshold |
| --- | --- | --- |
| detection_accuracy | 1.000 | ≥ 0.90 |
| **missed_drift** | **0** | **= 0** |
| **false_alarms** | **0** | **= 0** |

The headline is the two zeros: a monitor that **misses drift** lets a model rot silently; one
that **cries wolf** gets muted and then ignored. The gate forbids both, and CI fails if either
slips. Numbers are produced by the run.

## How it works

- **PSI** bins the reference into deciles and measures how much probability mass moved:
  rules of thumb — < 0.10 stable, 0.10–0.25 watch, **≥ 0.25 drifted**.
- **KS** is the largest gap between the two empirical CDFs — it catches shape changes (like a
  variance shift) that coarse PSI binning can soften. A numeric feature flags at **PSI ≥ 0.25
  or KS ≥ 0.10**.
- The same machinery covers **prediction drift** — point it at the model's score column.

## Layout

```
src/drift_detect/  metrics · detector · synth · monitor · evals · cli
reports/  drift_report_example.md
```

## Related repositories

Part of a portfolio on production ML & LLM engineering:

- [ai-harness](https://github.com/tahasiddiquii/ai-harness) · [llm-eval-observability](https://github.com/tahasiddiquii/llm-eval-observability) · [llm-guardrails-redteam](https://github.com/tahasiddiquii/llm-guardrails-redteam) · [hybrid-graph-rag](https://github.com/tahasiddiquii/hybrid-graph-rag)
- [support-copilot](https://github.com/tahasiddiquii/support-copilot) · [invoice-ap-agent](https://github.com/tahasiddiquii/invoice-ap-agent) · [deep-research-agent](https://github.com/tahasiddiquii/deep-research-agent) · [vendor-risk-agent](https://github.com/tahasiddiquii/vendor-risk-agent) · [llm-router](https://github.com/tahasiddiquii/llm-router)
- [timeseries-forecasting](https://github.com/tahasiddiquii/timeseries-forecasting) · [tabular-ml](https://github.com/tahasiddiquii/tabular-ml) · [timeseries-classification](https://github.com/tahasiddiquii/timeseries-classification)
- **drift-detection** — this repo.

## License

MIT © 2026 Taha Siddiqui

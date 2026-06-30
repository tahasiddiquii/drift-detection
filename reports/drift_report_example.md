# drift-detection — monitoring report

Validated on **5** labeled batches (one stable, four with an injected shift). The headline guarantee is **missed_drift = 0** and **false_alarms = 0**: every real shift is caught and the stable batch is left alone.

| metric | value | threshold | pass |
| --- | --- | --- | --- |
| detection_accuracy | 1.000 | ≥ 0.90 | ✅ |
| missed_drift | 0.000 | ≤ 0.00 | ✅ |
| false_alarms | 0.000 | ≤ 0.00 | ✅ |

**Gate: PASSED**

## Per batch

- `stable` → drift=False (actual False); features: —
- `amount_shift` → drift=True (actual True); features: amount
- `age_spread` → drift=True (actual True); features: age
- `region_shift` → drift=True (actual True); features: region
- `score_drift` → drift=True (actual True); features: score

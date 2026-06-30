"""Synthetic reference + labeled production batches.

A fixed reference distribution and several current batches, each labeled drifted or not. The
detector is validated by checking it catches every injected shift and never alarms on the
resampled-but-identical batch — the standard way to validate a drift detector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ("amount", "age", "score")
CATEGORICAL = ("region",)
_REGIONS = ["us", "eu", "apac"]


def make_reference(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "amount": rng.normal(50, 15, n),
            "age": rng.normal(40, 12, n),
            "score": np.clip(rng.normal(0.5, 0.15, n), 0, 1),
            "region": rng.choice(_REGIONS, n, p=[0.6, 0.3, 0.1]),
        }
    )


def make_batches(n: int = 1500, seed: int = 1) -> list[tuple[str, pd.DataFrame, bool]]:
    rng = np.random.default_rng(seed)

    def base() -> dict:
        return {
            "amount": rng.normal(50, 15, n),
            "age": rng.normal(40, 12, n),
            "score": np.clip(rng.normal(0.5, 0.15, n), 0, 1),
            "region": rng.choice(_REGIONS, n, p=[0.6, 0.3, 0.1]),
        }

    out: list[tuple[str, pd.DataFrame, bool]] = [("stable", pd.DataFrame(base()), False)]

    d = base()
    d["amount"] = rng.normal(62, 15, n)  # mean shift
    out.append(("amount_shift", pd.DataFrame(d), True))

    d = base()
    d["age"] = rng.normal(40, 20, n)  # variance increase
    out.append(("age_spread", pd.DataFrame(d), True))

    d = base()
    d["region"] = rng.choice(_REGIONS, n, p=[0.3, 0.3, 0.4])  # categorical shift
    out.append(("region_shift", pd.DataFrame(d), True))

    d = base()
    d["score"] = np.clip(rng.normal(0.65, 0.15, n), 0, 1)  # prediction drift
    out.append(("score_drift", pd.DataFrame(d), True))

    return out

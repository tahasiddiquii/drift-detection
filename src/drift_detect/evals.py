"""Validate the detector on labeled batches + the monitoring gate.

The two metrics that gate CI are absolute: **missed_drift = 0** (never miss real drift) and
**false_alarms = 0** (never page someone for a stable batch). A monitor that cries wolf gets
muted; a monitor that misses drift lets a model rot silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from drift_detect.config import THRESHOLDS, Settings
from drift_detect.monitor import run_monitor


@dataclass
class EvalReport:
    n: int
    aggregate: dict
    results: list[dict] = field(default_factory=list)

    def passed(self) -> bool:
        return not self.failures()

    def failures(self) -> list[str]:
        out: list[str] = []
        for metric, threshold in THRESHOLDS.items():
            value = self.aggregate.get(metric, 0.0)
            if metric in ("missed_drift", "false_alarms"):
                if value > threshold:
                    out.append(f"{metric}={value:.0f} > {threshold:.0f}")
            elif value < threshold:
                out.append(f"{metric}={value:.3f} < {threshold:.2f}")
        return out


def evaluate(settings: Settings | None = None) -> EvalReport:
    monitored = run_monitor(settings)
    correct = missed = false_alarms = 0
    results: list[dict] = []
    for name, report, label in monitored:
        predicted = report.dataset_drifted
        correct += int(predicted == label)
        if label and not predicted:
            missed += 1
        if not label and predicted:
            false_alarms += 1
        results.append(
            {
                "batch": name,
                "predicted_drift": predicted,
                "actual_drift": label,
                "drifted_features": [f.name for f in report.drifted_features],
            }
        )

    n = len(monitored)
    aggregate = {
        "detection_accuracy": round(correct / n, 4),
        "missed_drift": float(missed),
        "false_alarms": float(false_alarms),
    }
    return EvalReport(n=n, aggregate=aggregate, results=results)


def write_markdown(report: EvalReport, path: Path) -> None:
    a = report.aggregate
    lines = [
        "# drift-detection — monitoring report",
        "",
        f"Validated on **{report.n}** labeled batches (one stable, four with an injected shift). "
        "The headline guarantee is **missed_drift = 0** and **false_alarms = 0**: every real shift "
        "is caught and the stable batch is left alone.",
        "",
        "| metric | value | threshold | pass |",
        "| --- | --- | --- | --- |",
    ]
    for metric, threshold in THRESHOLDS.items():
        value = a.get(metric, 0.0)
        downward = metric in ("missed_drift", "false_alarms")
        ok = (value <= threshold) if downward else (value >= threshold)
        comp = "≤" if downward else "≥"
        lines.append(f"| {metric} | {value:.3f} | {comp} {threshold:.2f} | {'✅' if ok else '❌'} |")
    lines += ["", f"**Gate: {'PASSED' if report.passed() else 'FAILED'}**", "", "## Per batch", ""]
    for r in report.results:
        feats = ", ".join(r["drifted_features"]) or "—"
        lines.append(
            f"- `{r['batch']}` → drift={r['predicted_drift']} (actual {r['actual_drift']}); features: {feats}"
        )
    path.write_text("\n".join(lines) + "\n")

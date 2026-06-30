"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from drift_detect.config import THRESHOLDS, Settings
from drift_detect.detector import DriftDetector
from drift_detect.evals import evaluate, write_markdown
from drift_detect.monitor import run_monitor
from drift_detect.synth import make_batches, make_reference

console = Console()


def _cmd_monitor(_args) -> int:
    table = Table(title="drift-detection · monitor")
    table.add_column("batch")
    table.add_column("drift", justify="center")
    table.add_column("actual", justify="center")
    table.add_column("drifted features")
    for name, report, label in run_monitor(Settings()):
        flag = "[red]DRIFT[/]" if report.dataset_drifted else "[green]ok[/]"
        actual = "drift" if label else "ok"
        feats = ", ".join(f.name for f in report.drifted_features) or "—"
        table.add_row(name, flag, actual, feats)
    console.print(table)
    return 0


def _cmd_detect(args) -> int:
    reference = make_reference()
    batches = {name: df for name, df, _ in make_batches()}
    target = args.batch if args.batch in batches else "amount_shift"
    report = DriftDetector(Settings()).detect(reference, batches[target])
    table = Table(title=f"drift-detection · {target}")
    table.add_column("feature")
    table.add_column("kind")
    table.add_column("PSI", justify="right")
    table.add_column("KS", justify="right")
    table.add_column("severity")
    for f in report.features:
        table.add_row(
            f.name, f.kind, f"{f.psi:.4f}", f"{f.ks:.4f}" if f.ks is not None else "—", f.severity.value
        )
    console.print(table)
    return 0


def _cmd_eval(args) -> int:
    report = evaluate(Settings())
    table = Table(title="drift-detection · validation")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_column("threshold", justify="right")
    table.add_column("", justify="center")
    for metric, threshold in THRESHOLDS.items():
        value = report.aggregate.get(metric, 0.0)
        downward = metric in ("missed_drift", "false_alarms")
        ok = (value <= threshold) if downward else (value >= threshold)
        table.add_row(metric, f"{value:.3f}", f"{threshold:.2f}", "✅" if ok else "❌")
    console.print(table)
    if args.report:
        write_markdown(report, Path(args.report))
        console.print(f"[dim]wrote report to {args.report}[/]")
    if report.passed():
        console.print(f"[bold green]GATE PASSED[/] over {report.n} batches")
        return 0
    console.print(f"[bold red]GATE FAILED[/]: {', '.join(report.failures())}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="drift-detect", description="Data & prediction drift monitor.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("monitor", help="Check every batch against the reference.").set_defaults(func=_cmd_monitor)

    p_detect = sub.add_parser("detect", help="Per-feature drift for one batch.")
    p_detect.add_argument("--batch", default="amount_shift")
    p_detect.set_defaults(func=_cmd_detect)

    p_eval = sub.add_parser("eval", help="Validate the detector + gate.")
    p_eval.add_argument("--report", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    sub.add_parser("demo", help="Run the monitor.").set_defaults(func=_cmd_monitor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

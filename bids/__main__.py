"""Command-line entry point: ``python -m bids``.

Modes:
- ``--demo`` (default): synthetic live stream into the Tkinter dashboard.
- ``--live``: opt-in local timing-only monitoring into the dashboard.
- ``--history <path>``: open the Historical Analysis tab on a log file.
- ``--headless-demo``: full pipeline without a GUI (CI smoke test).
- ``--analyze <path>``: batch-analyze a local .xlsx/.csv log and report.
- ``--generate-sample <path>``: write a clean synthetic sample log.

The dashboard module (and therefore Tk) is imported lazily, only in the
interactive branches, so headless modes run on machines without a display.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from bids import __version__
from bids.config import BIDSConfig, load_config
from bids.engine import BehavioralEngine
from bids.logger import load_log, write_log
from bids.synthetic import generate_sample_file, generate_synthetic, iter_synthetic_windows


def run_headless_demo(
    seed: int = 42,
    n_stream: int = 60,
    *,
    config: BIDSConfig | None = None,
) -> dict:
    """Run the full pipeline headless and return the summary metrics.

    Fits the initial baseline on clean human windows (``n_bot=0``) so the
    IsolationForest learns genuine normal behaviour without poisoning.
    """
    train = generate_synthetic(n_human=120, n_bot=0, seed=seed)
    engine = BehavioralEngine(config=config)
    engine.fit(train)

    stream = iter_synthetic_windows(seed=seed + 1000, bot_fraction=0.25, n=n_stream)
    for window in stream:
        window.pop("_synthetic_bot", None)
        engine.process_window(window)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "headless_demo_log.xlsx"
        write_log(engine.log_dataframe(), log_path)
        assert log_path.exists() and log_path.stat().st_size > 0

    return engine.get_summary()


def analyze_log_file(
    input_path: str | Path,
    *,
    out_path: str | Path | None = None,
    seed: int = 42,
    config: BIDSConfig | None = None,
) -> dict:
    """Run batch detection over a local .xlsx/.csv behavioural log."""
    cfg = config or BIDSConfig()
    df = load_log(input_path, max_file_bytes=cfg.max_log_file_bytes)
    engine = BehavioralEngine(config=cfg)
    # Train on a clean synthetic baseline so analysis is reproducible and
    # never poisoned by anomalous rows inside the input log.
    clean_baseline = generate_synthetic(n_human=120, n_bot=0, seed=seed)
    engine.fit(clean_baseline)

    emitted = engine.process_batch(df)
    summary = engine.get_summary()
    summary["input_path"] = str(input_path)
    summary["rows_loaded"] = len(df)
    summary["top_alerts"] = [alert.to_dict() for alert in emitted[:10]]

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        suffix = dest.suffix.lower()
        if suffix == ".json":
            dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        elif suffix in {".csv", ".xlsx"}:
            write_log(engine.log_dataframe(), dest)
        else:
            raise ValueError(
                f"Unsupported report format {dest.suffix!r}; use .json, .csv, or .xlsx."
            )
        summary["report_path"] = str(dest)

    return summary


def _print_headless_summary(summary: dict) -> None:
    print("Behavioral IDS headless demo (synthetic data only)")
    print(f"  Samples processed:     {summary['samples_processed']}")
    print(f"  Rule alerts:           {summary['rule_alerts']}")
    print(f"  ML alerts:             {summary['ml_alerts']}")
    print(f"  Both rule+ML windows:  {summary['both_alerts']}")
    print(f"  Alerts emitted:        {summary['alerts_emitted']}")
    print(f"  Suppressed duplicates: {summary['suppressed_duplicates']}")
    print(f"  Retraining triggered:  {summary['retraining_triggered']} "
          f"(retrains: {summary['retrain_count']})")
    print(f"  Train window size:     {summary['train_window_size']}")
    print("  Log written to a temporary .xlsx and verified.")


def _print_analysis_summary(summary: dict) -> None:
    print(f"Behavioral IDS batch analysis: {summary['input_path']}")
    print(f"  Rows loaded:           {summary['rows_loaded']}")
    print(f"  Samples processed:     {summary['samples_processed']}")
    print(f"  Rule alerts:           {summary['rule_alerts']}")
    print(f"  ML alerts:             {summary['ml_alerts']}")
    print(f"  Both rule+ML windows:  {summary['both_alerts']}")
    print(f"  Alerts emitted:        {summary['alerts_emitted']}")
    print(f"  Suppressed duplicates: {summary['suppressed_duplicates']}")
    if "report_path" in summary:
        print(f"  Report written to:     {summary['report_path']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bids",
        description="Behavioral Intrusion Detection System (defensive, local-only).",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Safe synthetic live stream into the Tkinter dashboard (default).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Opt-in local timing-only pynput monitoring into the dashboard.",
    )
    mode.add_argument(
        "--history",
        metavar="PATH",
        help="Open the Historical Analysis tab on this .xlsx/.csv log.",
    )
    mode.add_argument(
        "--headless-demo",
        action="store_true",
        help="Run the full synthetic pipeline with no GUI (for CI).",
    )
    mode.add_argument(
        "--analyze",
        metavar="PATH",
        help="Batch-analyze a local .xlsx/.csv behavioural log without a GUI.",
    )
    mode.add_argument(
        "--generate-sample",
        metavar="PATH",
        help="Write a clean synthetic sample .xlsx/.csv log.",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="Output report path (.json, .csv, or .xlsx) for --analyze.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Optional path to a local JSON configuration file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON for --headless-demo or --analyze.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed for synthetic baseline/demo generation (default: 42).",
    )
    parser.add_argument(
        "--windows",
        type=int,
        default=60,
        help="Number of synthetic stream windows for --headless-demo (default: 60).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.windows <= 0:
        parser.error("--windows must be a positive integer.")

    if args.out and not args.analyze:
        parser.error("--out is only valid with --analyze.")

    try:
        cfg = load_config(args.config) if args.config else BIDSConfig()
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.generate_sample:
        try:
            path = generate_sample_file(args.generate_sample, seed=args.seed)
        except (OSError, ValueError) as exc:
            print(f"Failed to generate sample: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote synthetic sample log to {path}")
        return 0

    if args.analyze:
        try:
            summary = analyze_log_file(
                args.analyze, out_path=args.out, seed=args.seed, config=cfg
            )
        except (OSError, ValueError) as exc:
            print(f"Analysis failed: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            _print_analysis_summary(summary)
        return 0

    if args.headless_demo:
        summary = run_headless_demo(seed=args.seed, n_stream=args.windows, config=cfg)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            _print_headless_summary(summary)
        return 0

    # Interactive branches import the GUI lazily.
    from bids.dashboard import launch_dashboard

    if args.history:
        launch_dashboard(history_path=args.history, config=cfg)
    elif args.live:
        launch_dashboard(start_mode="live", config=cfg)
    else:  # --demo is the default
        launch_dashboard(start_mode="demo", config=cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

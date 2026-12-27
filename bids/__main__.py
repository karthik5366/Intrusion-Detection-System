"""Command-line entry point: ``python -m bids``.

Modes:
- ``--demo`` (default): synthetic live stream into the Tkinter dashboard.
- ``--live``: opt-in local timing-only monitoring into the dashboard.
- ``--history <path>``: open the Historical Analysis tab on a log file.
- ``--headless-demo``: full pipeline without a GUI (CI smoke test).
- ``--generate-sample <path>``: write a clean synthetic sample log.

The dashboard module (and therefore Tk) is imported lazily, only in the
interactive branches, so headless modes run on machines without a display.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from bids.engine import BehavioralEngine
from bids.synthetic import generate_sample_file, generate_synthetic, iter_synthetic_windows


def run_headless_demo(seed: int = 42, n_stream: int = 60) -> dict:
    """Run the full pipeline headless and return the summary metrics."""
    train = generate_synthetic(n_human=120, n_bot=30, seed=seed)
    engine = BehavioralEngine()
    engine.fit(train)

    stream = iter_synthetic_windows(seed=seed + 1000, bot_fraction=0.25, n=n_stream)
    for window in stream:
        window.pop("_synthetic_bot", None)
        engine.process_window(window)

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "headless_demo_log.xlsx"
        from bids.logger import write_log

        write_log(engine.log_dataframe(), log_path)
        assert log_path.exists() and log_path.stat().st_size > 0

    return engine.get_summary()


def _print_headless_summary(summary: dict) -> None:
    print("Behavioral IDS headless demo (synthetic data only)")
    print(f"  Samples processed:    {summary['samples_processed']}")
    print(f"  Rule alerts:          {summary['rule_alerts']}")
    print(f"  ML alerts:            {summary['ml_alerts']}")
    print(f"  Both rule+ML windows: {summary['both_alerts']}")
    print(f"  Alerts emitted:       {summary['alerts_emitted']}")
    print(f"  Suppressed duplicates:{summary['suppressed_duplicates']}")
    print(f"  Retraining triggered: {summary['retraining_triggered']} "
          f"(retrains: {summary['retrain_count']})")
    print("  Log written to a temporary .xlsx and verified.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bids",
        description="Behavioral Intrusion Detection System (defensive, local-only).",
    )
    parser.add_argument("--demo", action="store_true",
                        help="Safe synthetic live stream into the Tkinter dashboard (default).")
    parser.add_argument("--live", action="store_true",
                        help="Opt-in local timing-only pynput monitoring into the dashboard.")
    parser.add_argument("--history", metavar="PATH",
                        help="Open the Historical Analysis tab on this .xlsx/.csv log.")
    parser.add_argument("--headless-demo", action="store_true",
                        help="Run the full synthetic pipeline with no GUI (for CI).")
    parser.add_argument("--generate-sample", metavar="PATH",
                        help="Write a clean synthetic sample .xlsx/.csv log.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.generate_sample:
        path = generate_sample_file(args.generate_sample)
        print(f"Wrote synthetic sample log to {path}")
        return 0

    if args.headless_demo:
        summary = run_headless_demo()
        _print_headless_summary(summary)
        return 0

    # Interactive branches import the GUI lazily.
    from bids.dashboard import launch_dashboard

    if args.history:
        launch_dashboard(history_path=args.history)
    elif args.live:
        launch_dashboard(start_mode="live")
    else:  # --demo is the default
        launch_dashboard(start_mode="demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())

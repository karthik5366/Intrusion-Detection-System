"""Unified Tkinter dashboard: live alerts + historical analysis.

Threading model: worker threads never touch widgets. Demo workers put
alerts and stats snapshots onto a bounded ``queue.Queue``; the UI thread
drains the queue with ``root.after`` and performs every widget update
there. Live collectors only accumulate samples in their own threads;
window snapshots are taken from the UI thread on a timer, and ESC posts
a ``"stop_live"`` event back onto the queue so teardown happens cleanly
on the UI thread.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import tkinter as tk
from datetime import timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import matplotlib

with contextlib.suppress(Exception):
    matplotlib.use("TkAgg")

import contextlib

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from bids import synthetic
from bids.config import BIDSConfig
from bids.engine import Alert, BehavioralEngine
from bids.logger import load_log, write_log

_TIME_FILTERS = {
    "All": None,
    "Last 5m": timedelta(minutes=5),
    "Last 15m": timedelta(minutes=15),
    "Last 1h": timedelta(hours=1),
    "Last 24h": timedelta(hours=24),
}

DEFAULT_MAX_QUEUE_SIZE = 256
DEFAULT_MAX_TREE_ROWS = 500


class BehavioralDashboard:
    """Live Alerts tab + Historical Analysis tab in one window."""

    def __init__(
        self,
        root: tk.Tk,
        engine: BehavioralEngine | None = None,
        *,
        config: BIDSConfig | None = None,
        history_path: str | Path | None = None,
        start_mode: str | None = None,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        max_tree_rows: int = DEFAULT_MAX_TREE_ROWS,
    ) -> None:
        self.root = root
        self.config = config or BIDSConfig()
        self.root.title("Behavioral Intrusion Detection System")
        self.root.geometry("1160x780")

        if engine is None:
            engine = BehavioralEngine(config=self.config)
            # Fit initial baseline strictly on clean human windows (n_bot=0).
            train = synthetic.generate_synthetic(n_human=120, n_bot=0, seed=42)
            engine.fit(train)
        self.engine = engine

        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._dropped_events = 0
        self._max_tree_rows = max(1, int(max_tree_rows))
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._collector: Any = None
        self._live_after_id: str | None = None
        self._drain_after_id: str | None = None
        self._history_df: pd.DataFrame | None = None
        self._demo_run_index = 0

        self._build_live_tab()
        self._build_history_tab()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_queue_drain()

        if history_path is not None:
            self._load_history(Path(history_path))
        if start_mode == "demo":
            self.start_demo()
        elif start_mode == "live":
            self.start_live()

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    def _enqueue(self, kind: str, payload) -> None:
        try:
            self._queue.put_nowait((kind, payload))
        except queue.Full:
            self._dropped_events += 1

    # -- Live Alerts tab ---------------------------------------------------------
    def _build_live_tab(self) -> None:
        self._notebook = ttk.Notebook(self.root)
        self._live_frame = ttk.Frame(self._notebook, padding=10)
        self._notebook.add(self._live_frame, text="Live Alerts")
        self._notebook.pack(fill="both", expand=True)

        controls = ttk.Frame(self._live_frame)
        controls.pack(fill="x", pady=(0, 8))
        self._demo_btn = ttk.Button(controls, text="Start Demo", command=self.start_demo)
        self._demo_btn.pack(side="left", padx=(0, 6))
        self._live_btn = ttk.Button(
            controls, text="Start Live (local, timing-only)", command=self.start_live
        )
        self._live_btn.pack(side="left", padx=(0, 6))
        self._stop_btn = ttk.Button(controls, text="Stop", command=self.stop_feeds)
        self._stop_btn.pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Export Log", command=self._export_log).pack(side="left")

        self._status_var = tk.StringVar(
            value="Idle. Start the synthetic demo or opt-in live timing-only monitoring."
        )
        ttk.Label(self._live_frame, textvariable=self._status_var, wraplength=1080).pack(
            fill="x", pady=(0, 6)
        )

        self._stats_var = tk.StringVar(value="")
        ttk.Label(self._live_frame, textvariable=self._stats_var).pack(fill="x", pady=(0, 8))
        self._refresh_stats()

        columns = ("timestamp", "severity", "risk", "type", "source", "reason")
        self._tree = ttk.Treeview(self._live_frame, columns=columns, show="headings", height=22)
        widths = {
            "timestamp": 160,
            "severity": 80,
            "risk": 70,
            "type": 180,
            "source": 80,
            "reason": 520,
        }
        for col in columns:
            self._tree.heading(col, text=col.replace("_", " ").title())
            self._tree.column(col, width=widths[col], anchor="w")
        scrollbar = ttk.Scrollbar(self._live_frame, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=scrollbar.set)
        self._tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # -- Historical Analysis tab ---------------------------------------------------
    def _build_history_tab(self) -> None:
        frame = ttk.Frame(self._notebook, padding=10)
        self._notebook.add(frame, text="Historical Analysis")
        self._history_frame = frame

        top = ttk.Frame(frame)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="Log file (.xlsx/.csv):").pack(side="left", padx=(0, 6))
        self._history_path_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self._history_path_var, width=55).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Browse...", command=self._browse_history).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Load", command=self._load_history_from_entry).pack(side="left", padx=(0, 12))
        ttk.Label(top, text="Time filter:").pack(side="left", padx=(0, 6))
        self._filter_var = tk.StringVar(value="All")
        filter_combo = ttk.Combobox(
            top,
            textvariable=self._filter_var,
            values=list(_TIME_FILTERS),
            state="readonly",
            width=12,
        )
        filter_combo.pack(side="left")
        filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_history_filter())

        self._history_status_var = tk.StringVar(
            value="No log loaded. Load an .xlsx/.csv behavioural log to plot it."
        )
        ttk.Label(frame, textvariable=self._history_status_var).pack(fill="x", pady=(0, 6))

        self._figure = Figure(figsize=(10, 6.5), dpi=100)
        self._canvas = FigureCanvasTkAgg(self._figure, master=frame)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

    # -- queue draining (UI thread only) --------------------------------------------
    def _schedule_queue_drain(self) -> None:
        self._drain_after_id = self.root.after(120, self._drain_queue)

    def _cancel_drain(self) -> None:
        if self._drain_after_id is not None:
            with contextlib.suppress(Exception):
                self.root.after_cancel(self._drain_after_id)
            self._drain_after_id = None

    def _drain_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "alert":
                    self._insert_alert(payload)
                elif kind == "stats":
                    self._refresh_stats(payload)
                elif kind == "status":
                    self._status_var.set(str(payload))
                elif kind == "stop_live":
                    self._stop_live_collector()
                    self._status_var.set(str(payload))
                    self._refresh_stats()
        except queue.Empty:
            pass
        self._schedule_queue_drain()

    def _insert_alert(self, alert: Alert) -> None:
        detail = alert.reason
        if alert.contributing_features:
            detail = f"{detail} [{', '.join(alert.contributing_features)}]"
        self._tree.insert(
            "",
            "end",
            values=(
                alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                alert.severity,
                f"{alert.risk_score:.2f}",
                alert.alert_type,
                alert.source,
                detail,
            ),
        )
        children = self._tree.get_children()
        if len(children) > self._max_tree_rows:
            for old_item in children[: len(children) - self._max_tree_rows]:
                self._tree.delete(old_item)
            children = self._tree.get_children()
        if children:
            self._tree.see(children[-1])

    def _refresh_stats(self, summary: dict | None = None) -> None:
        s = summary or self.engine.get_summary()
        self._stats_var.set(
            f"Processed: {s['samples_processed']}   "
            f"Alerts emitted: {s['alerts_emitted']}   "
            f"Rule windows: {s['rule_alerts']}   "
            f"ML windows: {s['ml_alerts']}   "
            f"Both: {s['both_alerts']}   "
            f"Suppressed duplicates: {s['suppressed_duplicates']}   "
            f"Retrains: {s['retrain_count']}   "
            f"Dropped UI events: {self._dropped_events}"
        )

    # -- demo feed (worker thread -> queue only) --------------------------------------
    def start_demo(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_live_collector()
        self._stop_event.clear()
        seed = 7 + self._demo_run_index
        self._demo_run_index += 1
        self._status_var.set(
            "Synthetic demo running (generated feature windows only; no real input is captured)."
        )

        def _run() -> None:
            rng = np.random.default_rng(seed)
            while not self._stop_event.is_set():
                bot = bool(rng.random() < 0.25)
                window = synthetic.generate_one_window(rng, bot=bot)
                alert = self.engine.process_window(window)
                if alert is not None:
                    self._enqueue("alert", alert)
                self._enqueue("stats", self.engine.get_summary())
                self._stop_event.wait(0.8)

        self._worker = threading.Thread(target=_run, name="bids-demo", daemon=True)
        self._worker.start()

    # -- live feed (opt-in collectors; snapshots taken on the UI thread)---------------
    def start_live(self) -> None:
        from bids.collectors import (
            LocalBehaviorCollector,
            PynputUnavailableError,
            is_pynput_available,
        )

        if not is_pynput_available():
            messagebox.showerror(
                "Live mode unavailable",
                "The optional 'pynput' package is not installed, so live "
                "timing-only monitoring cannot start. Install it with "
                "pip install '.[live]' or use the synthetic demo instead.",
            )
            self._status_var.set("Live mode unavailable: optional dependency missing.")
            return
        self.stop_feeds()
        try:
            collector = LocalBehaviorCollector(
                on_escape=lambda: self._enqueue(
                    "stop_live", "ESC pressed: live monitoring stopped."
                )
            )
            collector.start()
            self._collector = collector
        except PynputUnavailableError as exc:
            messagebox.showerror("Live mode unavailable", str(exc))
            self._collector = None
            return
        self._status_var.set(
            "Live timing-only monitoring running. Press ESC to stop. "
            "Only timing/counts and cursor coordinates are used; typed content is never recorded."
        )
        self._live_after_id = self.root.after(2000, self._poll_live_window)

    def _poll_live_window(self) -> None:
        if self._collector is None or not self._collector.running:
            return
        features = self._collector.snapshot_features()
        alert = self.engine.process_window(features)
        if alert is not None:
            self._insert_alert(alert)
        self._refresh_stats()
        self._live_after_id = self.root.after(2000, self._poll_live_window)

    def _stop_live_collector(self) -> None:
        if self._live_after_id is not None:
            with contextlib.suppress(Exception):
                self.root.after_cancel(self._live_after_id)
            self._live_after_id = None
        if self._collector is not None:
            with contextlib.suppress(Exception):
                self._collector.stop()
            self._collector = None

    def stop_feeds(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        self._stop_live_collector()
        self._status_var.set("Stopped.")
        self._refresh_stats()

    # -- export ----------------------------------------------------------------------
    def _export_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export behavioural log",
            defaultextension=".xlsx",
            filetypes=[("Excel workbook", "*.xlsx"), ("CSV", "*.csv")],
            initialfile="behavioral_log.xlsx",
        )
        if not path:
            return
        try:
            write_log(self.engine.log_dataframe(), path)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self._status_var.set(f"Log exported to {path}")

    # -- history loading / plotting -----------------------------------------------------
    def _browse_history(self) -> None:
        path = filedialog.askopenfilename(
            title="Open behavioural log",
            filetypes=[("Excel workbook", "*.xlsx"), ("CSV", "*.csv")],
        )
        if path:
            self._history_path_var.set(path)
            self._load_history(Path(path))

    def _load_history_from_entry(self) -> None:
        raw = self._history_path_var.get().strip()
        if raw:
            self._load_history(Path(raw))

    def _load_history(self, path: Path) -> None:
        try:
            df = load_log(path, max_file_bytes=self.config.max_log_file_bytes)
        except Exception as exc:
            messagebox.showerror("Could not load log", str(exc))
            return
        self._history_df = df
        self._history_path_var.set(str(path))
        self._notebook.select(self._history_frame)
        self._apply_history_filter()

    def _apply_history_filter(self) -> None:
        if self._history_df is None:
            return
        df = self._history_df
        window = _TIME_FILTERS.get(self._filter_var.get())
        if window is not None and not df.empty and df["timestamp"].notna().any():
            cutoff = df["timestamp"].max() - window
            df = df[df["timestamp"] >= cutoff]
        anomalies = int(df["anomaly"].sum()) if not df.empty else 0
        self._history_status_var.set(
            f"Showing {len(df)} window(s), {anomalies} anomalous. "
            "Charts: anomaly timeline; cursor straightness & Shannon entropy; alert counts by reason."
        )
        self._render_history(df)

    def _render_history(self, df: pd.DataFrame) -> None:
        fig = self._figure
        fig.clear()
        ax_timeline, ax_paths, ax_reasons = fig.subplots(3, 1)

        if df.empty:
            ax_timeline.text(0.5, 0.5, "No rows in this range.", ha="center", va="center")
            ax_timeline.set_title("Anomaly timeline")
            ax_paths.set_title("Cursor straightness & Shannon entropy trends")
            ax_reasons.set_title("Alert counts by reason")
            fig.tight_layout()
            self._canvas.draw_idle()
            return

        times = df["timestamp"]
        ax_timeline.plot(times, df["anomaly"].astype(int), marker="o", markersize=3, linewidth=1)
        ax_timeline.set_ylim(-0.1, 1.1)
        ax_timeline.set_yticks([0, 1], ["normal", "anomalous"])
        ax_timeline.set_title("Anomaly timeline")
        ax_timeline.tick_params(axis="x", rotation=30)

        ax_paths.plot(times, df["cursor_straightness"], label="Cursor straightness", linewidth=1)
        twin = ax_paths.twinx()
        twin.plot(times, df["shannon_entropy"], label="Shannon entropy", color="tab:orange", linewidth=1)
        ax_paths.set_title("Cursor straightness & Shannon entropy trends")
        ax_paths.tick_params(axis="x", rotation=30)
        lines = ax_paths.get_lines() + twin.get_lines()
        ax_paths.legend(lines, [line.get_label() for line in lines], loc="best")

        flagged = df[df["anomaly"] & (df["reason"] != "")]
        if len(flagged):
            counts = flagged["reason"].value_counts()
            short = [text if len(text) <= 48 else text[:45] + "..." for text in counts.index]
            ax_reasons.barh(short[::-1], counts.to_numpy()[::-1])
            ax_reasons.set_xlabel("Alerts")
        else:
            ax_reasons.text(0.5, 0.5, "No anomalous rows with a reason.", ha="center", va="center")
        ax_reasons.set_title("Alert counts by reason")

        fig.tight_layout()
        self._canvas.draw_idle()

    # -- shutdown ------------------------------------------------------------------------
    def _on_close(self) -> None:
        self._cancel_drain()
        self.stop_feeds()
        self.root.destroy()


def launch_dashboard(
    *,
    config: BIDSConfig | None = None,
    history_path: str | Path | None = None,
    start_mode: str | None = None,
) -> None:
    """Create the Tk root and run the dashboard main loop (blocking)."""
    root = tk.Tk()
    BehavioralDashboard(root, config=config, history_path=history_path, start_mode=start_mode)
    root.mainloop()

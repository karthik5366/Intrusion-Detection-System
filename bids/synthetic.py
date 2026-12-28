"""Safe synthetic behavioural data (no input events are ever generated).

Produces fake feature windows that look statistically human-like or
automated-like. This module only manufactures numbers for demos, tests
and the bundled sample file; it never synthesises real keystrokes,
mouse events or any other input.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from bids.logger import LOG_COLUMNS, write_log

_EPOCH = pd.Timestamp("2026-01-01 09:00:00")


def _human_window(rng: np.random.Generator) -> dict:
    cpm = float(rng.normal(240.0, 50.0))
    cpm = float(np.clip(cpm, 120.0, 420.0))
    interval_mean = 60.0 / cpm
    interval_std = float(rng.normal(0.05, 0.015))
    interval_std = float(np.clip(interval_std, 0.02, 0.09))
    return {
        "cpm": cpm,
        "backspace_count": float(rng.integers(1, 10)),
        "modifier_count": float(rng.integers(2, 12)),
        "interval_mean": float(interval_mean),
        "interval_std": interval_std,
        "interval_variance": float(interval_std**2),
        "interval_cv": float(interval_std / interval_mean),
        "cursor_straightness": float(rng.uniform(0.55, 0.85)),
        "shannon_entropy": float(rng.uniform(1.5, 2.6)),
        "mouse_speed_mean": float(max(0.0, rng.normal(350.0, 80.0))),
        "mouse_speed_std": float(max(0.0, rng.normal(140.0, 40.0))),
        "click_interval_std": float(rng.uniform(0.25, 0.8)),
        "interval_count": float(rng.integers(40, 90)),
        "cursor_point_count": float(rng.integers(20, 55)),
    }


def _bot_window(rng: np.random.Generator) -> dict:
    cpm = float(np.clip(rng.normal(1500.0, 400.0), 900.0, 2600.0))
    interval_mean = 60.0 / cpm
    interval_std = float(rng.uniform(0.0001, 0.0015))
    return {
        "cpm": cpm,
        "backspace_count": float(rng.integers(0, 2)),
        "modifier_count": float(rng.integers(0, 2)),
        "interval_mean": float(interval_mean),
        "interval_std": interval_std,
        "interval_variance": float(interval_std**2),
        "interval_cv": float(interval_std / interval_mean),
        "cursor_straightness": float(rng.uniform(0.99, 1.0)),
        "shannon_entropy": float(rng.uniform(0.0, 0.3)),
        "mouse_speed_mean": float(max(0.0, rng.normal(450.0, 60.0))),
        "mouse_speed_std": float(rng.uniform(1.0, 12.0)),
        "click_interval_std": float(rng.uniform(0.001, 0.02)),
        "interval_count": float(rng.integers(60, 130)),
        "cursor_point_count": float(rng.integers(30, 65)),
    }


_BOT_REASONS = [
    "Unrealistically high typing rate (synthetic automated-like window)",
    "Machine-constant key timing (synthetic automated-like window)",
    "Near-perfectly straight cursor path (synthetic automated-like window)",
]


def generate_synthetic(
    n_human: int = 120,
    n_bot: int = 30,
    *,
    seed: int = 42,
    start: pd.Timestamp = _EPOCH,
    step_seconds: float = 2.0,
) -> pd.DataFrame:
    """Deterministic mixed human/automated-like log in the strict schema.

    Rows are shuffled with the same seeded generator, so equal seeds give
    equal frames and different seeds give different frames.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for _ in range(n_human):
        row = _human_window(rng)
        row.update(anomaly=False, reason="", severity="", source="synthetic")
        rows.append(row)
    for i in range(n_bot):
        row = _bot_window(rng)
        row.update(
            anomaly=True,
            reason=_BOT_REASONS[i % len(_BOT_REASONS)],
            severity="high",
            source="synthetic",
        )
        rows.append(row)
    order: list[int] = [int(i) for i in rng.permutation(len(rows))] if rows else []
    shuffled = [rows[i] for i in order]
    for idx, row in enumerate(shuffled):
        row["timestamp"] = start + pd.Timedelta(seconds=step_seconds * idx)
    frame = pd.DataFrame(shuffled, columns=LOG_COLUMNS)
    frame["anomaly"] = frame["anomaly"].astype(bool)
    return frame


def generate_one_window(rng: np.random.Generator, *, bot: bool = False) -> dict:
    """One feature window (features only, no verdict columns)."""
    return _bot_window(rng) if bot else _human_window(rng)


def iter_synthetic_windows(
    *,
    seed: int = 42,
    bot_fraction: float = 0.25,
    n: int | None = None,
) -> Iterator[dict]:
    """Yield feature windows indefinitely (or ``n`` of them) for live demos."""
    rng = np.random.default_rng(seed)
    produced = 0
    while n is None or produced < n:
        bot = bool(rng.random() < bot_fraction)
        window = generate_one_window(rng, bot=bot)
        window["_synthetic_bot"] = bot
        yield window
        produced += 1


def generate_sample_file(
    path: str | Path,
    *,
    n_human: int = 120,
    n_bot: int = 30,
    seed: int = 42,
) -> Path:
    """Write a clean synthetic sample log (100% fake data) to ``path``."""
    frame = generate_synthetic(n_human=n_human, n_bot=n_bot, seed=seed)
    return write_log(frame, path)

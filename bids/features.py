"""Pure feature-extraction functions.

Everything in this module is a pure function of its inputs: no I/O, no
clock access, no global state. The keyboard side of a feature window is
timing/count data only (inter-key intervals, presses per minute,
backspace and modifier counts). Typed characters are never represented.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence

# Feature columns used by the ML model, in a fixed order. The log schema
# (bids.logger.LOG_COLUMNS) is built from this list.
FEATURE_COLUMNS: list[str] = [
    "cpm",
    "backspace_count",
    "modifier_count",
    "interval_mean",
    "interval_std",
    "interval_variance",
    "interval_cv",
    "cursor_straightness",
    "shannon_entropy",
    "mouse_speed_mean",
    "mouse_speed_std",
    "click_interval_std",
]

# Default deadzone (pixels) below which tiny sensor jitter steps are
# ignored when computing cursor direction bins for Shannon entropy.
DEFAULT_MIN_STEP_PX = 0.5


def finite_float(value: object, default: float = 0.0) -> float:
    """Convert ``value`` to a finite float, returning ``default`` otherwise."""
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _finite_points(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    clean: list[tuple[float, float]] = []
    for pt in points:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            clean.append((x, y))
    return clean


def _finite_non_negative(values: Sequence[float]) -> list[float]:
    clean: list[float] = []
    for v in values:
        try:
            num = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num) and num >= 0.0:
            clean.append(num)
    return clean


def shannon_entropy(values: Sequence[object]) -> float:
    """Shannon entropy (bits) of the empirical distribution of ``values``.

    A constant sequence has entropy 0.0, two equally frequent symbols give
    1.0 bit, and ``k`` equally frequent symbols give ``log2(k)`` bits.
    An empty sequence has entropy 0.0.
    """
    items = [v for v in values]
    if not items:
        return 0.0
    counts = Counter(items)
    total = len(items)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return float(entropy)


def cursor_path_straightness(points: Sequence[tuple[float, float]]) -> float:
    """Straightness of a cursor path: displacement / total path length.

    A perfectly straight path scores 1.0; a zigzag or detour scores less.
    Non-finite coordinates are ignored. Paths with fewer than two distinct
    positions score 0.0 (there is no meaningful path to judge).
    """
    pts = _finite_points(points)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:], strict=False):
        total += math.hypot(x2 - x1, y2 - y1)
    if total <= 0.0:
        return 0.0
    displacement = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
    return float(min(displacement / total, 1.0))


def direction_bins(
    points: Sequence[tuple[float, float]],
    *,
    min_step_px: float = DEFAULT_MIN_STEP_PX,
) -> list[int]:
    """Bin each step's heading into 8 compass sectors (0-7).

    Used as the symbol stream for cursor Shannon entropy: a rigid
    straight-line path always heads the same way (entropy ~0), while a
    human path visits several headings (higher entropy).

    Steps shorter than ``min_step_px`` are ignored so sub-pixel sensor
    jitter does not artificially inflate entropy.
    """
    deadzone = finite_float(min_step_px, DEFAULT_MIN_STEP_PX)
    if deadzone < 0.0:
        deadzone = 0.0
    bins: list[int] = []
    pts = _finite_points(points)
    for (x1, y1), (x2, y2) in zip(pts, pts[1:], strict=False):
        dx = x2 - x1
        dy = y2 - y1
        if math.hypot(dx, dy) <= deadzone:
            continue
        angle = math.degrees(math.atan2(dy, dx))  # -180..180
        bins.append(int(((angle + 180.0) // 45.0) % 8))
    return bins


def interval_stats(intervals: Sequence[float]) -> dict[str, float]:
    """Summary statistics for a sequence of inter-event intervals (seconds).

    Non-finite (``NaN`` / ``±inf``) and negative values are filtered out.
    Uses the population standard deviation so single-sample windows are
    well defined. Empty (or fully filtered) input returns all zeros.
    """
    vals = _finite_non_negative(intervals)
    if not vals:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "variance": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    mean = statistics.fmean(vals)
    variance = statistics.pvariance(vals) if len(vals) > 1 else 0.0
    return {
        "count": float(len(vals)),
        "mean": float(mean),
        "std": float(math.sqrt(variance)),
        "variance": float(variance),
        "median": float(statistics.median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def extract_feature_vector(
    *,
    key_intervals: Sequence[float] = (),
    cpm: float | None = None,
    backspace_count: float = 0.0,
    modifier_count: float = 0.0,
    cursor_points: Sequence[tuple[float, float]] = (),
    click_intervals: Sequence[float] = (),
    mouse_speeds: Sequence[float] = (),
    min_step_px: float = DEFAULT_MIN_STEP_PX,
) -> dict[str, float]:
    """Build one behavioural feature window from raw timing/movement data.

    Returns every column in ``FEATURE_COLUMNS`` plus the auxiliary counts
    ``interval_count`` and ``cursor_point_count`` (used by the rules to
    avoid judging sparse windows; excluded from the ML feature set).

    Non-finite and negative timing/speed values are filtered cleanly.
    ``cpm`` is derived as ``60 / mean_interval`` when not supplied.
    """
    stats = interval_stats(key_intervals)
    mean_interval = stats["mean"]
    if cpm is None:
        cpm_value = (60.0 / mean_interval) if mean_interval > 0 else 0.0
    else:
        cpm_value = max(0.0, finite_float(cpm, 0.0))

    points = _finite_points(cursor_points)
    straightness = cursor_path_straightness(points)
    entropy = (
        shannon_entropy(direction_bins(points, min_step_px=min_step_px))
        if len(points) >= 2
        else 0.0
    )

    speeds = _finite_non_negative(mouse_speeds)
    speed_std = float(statistics.pstdev(speeds)) if len(speeds) > 1 else 0.0
    speed_mean = float(statistics.fmean(speeds)) if speeds else 0.0

    clicks = _finite_non_negative(click_intervals)
    click_std = float(statistics.pstdev(clicks)) if len(clicks) > 1 else 0.0

    cv = (stats["std"] / mean_interval) if mean_interval > 0 else 0.0

    return {
        "cpm": float(cpm_value),
        "backspace_count": max(0.0, finite_float(backspace_count, 0.0)),
        "modifier_count": max(0.0, finite_float(modifier_count, 0.0)),
        "interval_mean": float(mean_interval),
        "interval_std": float(stats["std"]),
        "interval_variance": float(stats["variance"]),
        "interval_cv": float(cv),
        "cursor_straightness": float(straightness),
        "shannon_entropy": float(entropy),
        "mouse_speed_mean": float(speed_mean),
        "mouse_speed_std": float(speed_std),
        "click_interval_std": float(click_std),
        "interval_count": float(stats["count"]),
        "cursor_point_count": float(len(points)),
    }

"""Deterministic rule checks and per-type alert cooldown.

Rules judge a single extracted feature window (see ``bids.features``).
They never look at raw input events. Sparse windows are skipped by the
count guards in ``RuleThresholds`` so idle machines do not alert.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from bids.config import DEFAULT_COOLDOWN_SECONDS, RuleThresholds

SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class RuleHit:
    """One rule that fired on a feature window."""

    alert_type: str
    reason: str
    severity: str = "medium"


def _f(features: dict, key: str) -> float:
    try:
        return float(features.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def evaluate_rules(
    features: dict, thresholds: RuleThresholds | None = None
) -> list[RuleHit]:
    """Return every rule that fires on ``features`` (possibly empty)."""
    t = thresholds or RuleThresholds()
    hits: list[RuleHit] = []

    interval_count = _f(features, "interval_count")
    cursor_count = _f(features, "cursor_point_count")
    cpm = _f(features, "cpm")

    if cpm > t.high_cpm_threshold:
        hits.append(
            RuleHit(
                alert_type="high_cpm",
                reason=f"Unrealistically high typing rate: {cpm:.0f} CPM "
                f"(threshold {t.high_cpm_threshold:.0f})",
                severity="high",
            )
        )

    if cursor_count >= t.min_cursor_points:
        entropy = _f(features, "shannon_entropy")
        if entropy < t.low_entropy_threshold:
            hits.append(
                RuleHit(
                    alert_type="low_entropy",
                    reason=f"Suspiciously low cursor-path entropy: {entropy:.2f} bits "
                    f"(threshold {t.low_entropy_threshold:.2f})",
                    severity="medium",
                )
            )
        straightness = _f(features, "cursor_straightness")
        if straightness > t.straightness_threshold:
            hits.append(
                RuleHit(
                    alert_type="rigid_path",
                    reason=f"Near-perfectly straight cursor path: {straightness:.3f} "
                    f"(threshold {t.straightness_threshold:.2f})",
                    severity="medium",
                )
            )

    if interval_count >= t.min_interval_count:
        variance = _f(features, "interval_variance")
        mean_interval = _f(features, "interval_mean")
        if mean_interval > 0 and variance < t.interval_variance_threshold:
            hits.append(
                RuleHit(
                    alert_type="zero_variance_timing",
                    reason=f"Machine-constant key timing: interval variance "
                    f"{variance:.2e} (threshold {t.interval_variance_threshold:.0e})",
                    severity="high",
                )
            )
        cv = _f(features, "interval_cv")
        if cv > 0 and cv < t.bursty_cv_threshold and cpm > t.bursty_cpm_threshold:
            hits.append(
                RuleHit(
                    alert_type="bursty_intervals",
                    reason=f"Metronomic bursty key intervals at {cpm:.0f} CPM "
                    f"(interval CV {cv:.3f})",
                    severity="medium",
                )
            )

    return hits


@dataclass
class AlertCooldown:
    """Per-alert-type suppression window with an injectable clock.

    ``clock`` is a zero-argument callable returning seconds (monotonic by
    default). Tests inject a fake clock to control expiry precisely.
    """

    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    clock: Callable[[], float] | None = field(default=time.monotonic)
    _last_alert_at: dict[str, float] = field(default_factory=dict, repr=False)
    _suppressed: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.clock is None:
            self.clock = time.monotonic

    def is_suppressed(self, alert_type: str) -> bool:
        """True if ``alert_type`` fired within the cooldown window."""
        last = self._last_alert_at.get(alert_type)
        if last is None:
            return False
        return (self.clock() - last) < self.cooldown_seconds

    def try_acquire(self, alert_type: str) -> bool:
        """Allow and record an alert, or suppress it and count the duplicate.

        Returns True when the alert may be emitted. Returns False (and
        increments the per-type suppressed counter) during cooldown.
        """
        if self.is_suppressed(alert_type):
            self._suppressed[alert_type] = self._suppressed.get(alert_type, 0) + 1
            return False
        self._last_alert_at[alert_type] = self.clock()
        return True

    # Readable alias used by the engine.
    def check_and_record(self, alert_type: str) -> bool:
        return self.try_acquire(alert_type)

    @property
    def suppressed_counts(self) -> dict[str, int]:
        return dict(self._suppressed)

    @property
    def total_suppressed(self) -> int:
        return sum(self._suppressed.values())

    def suppressed_count(self, alert_type: str) -> int:
        return self._suppressed.get(alert_type, 0)

    def reset(self) -> None:
        self._last_alert_at.clear()
        self._suppressed.clear()

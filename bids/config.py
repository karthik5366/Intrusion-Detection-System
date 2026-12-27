"""Typed configuration for the Behavioral Intrusion Detection System.

All thresholds live here so rules, the ML detector, the engine and the
dashboard share one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Retrain the IsolationForest at most this often (seconds), unless enough
# new rows have accumulated sooner (see ModelConfig.retrain_growth_fraction).
RETRAIN_INTERVAL_SECONDS = 300

# Default per-alert-type suppression window (seconds).
DEFAULT_COOLDOWN_SECONDS = 10.0


@dataclass(frozen=True)
class RuleThresholds:
    """Thresholds for the deterministic rule checks in ``bids.rules``."""

    # Characters/keypresses per minute above which typing is implausible
    # for a human in a sustained window.
    high_cpm_threshold: float = 800.0
    # Shannon entropy (bits, over cursor direction bins) below which a
    # cursor path is treated as machine-regular.
    low_entropy_threshold: float = 0.8
    # Cursor straightness (displacement / path length) above which a path
    # is treated as a rigid straight line.
    straightness_threshold: float = 0.98
    # Interval variance below which key timing is treated as constant.
    interval_variance_threshold: float = 1e-4
    # Coefficient of variation below which intervals are machine-regular
    # ("bursty"/metronomic) when combined with a high CPM.
    bursty_cv_threshold: float = 0.05
    bursty_cpm_threshold: float = 300.0
    # Minimum sample counts before the corresponding rule may fire, so
    # sparse/idle windows never alert on missing data.
    min_interval_count: int = 5
    min_cursor_points: int = 5


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the IsolationForest behavioural detector."""

    contamination: float = 0.05
    random_state: int = 42
    n_estimators: int = 100
    retrain_interval_seconds: float = float(RETRAIN_INTERVAL_SECONDS)
    # Retrain early when new rows since the last fit reach this fraction
    # of the fit-set size (i.e. +20% growth).
    retrain_growth_fraction: float = 0.20


@dataclass(frozen=True)
class BIDSConfig:
    """Top-level configuration consumed by the engine and dashboard."""

    thresholds: RuleThresholds = field(default_factory=RuleThresholds)
    model: ModelConfig = field(default_factory=ModelConfig)
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    retrain_interval_seconds: float = float(RETRAIN_INTERVAL_SECONDS)
    # Local-only log destinations (created on demand by the logger).
    log_path: Path = Path("data") / "behavioral_log.xlsx"
    sample_path: Path = Path("samples") / "synthetic_demo.xlsx"

    @property
    def effective_retrain_interval_seconds(self) -> float:
        """Retrain interval: the top-level override wins over the model default."""
        return float(self.retrain_interval_seconds)

"""Typed configuration for the Behavioral Intrusion Detection System.

All thresholds live here so rules, the ML detector, the engine and the
dashboard share one source of truth.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# Retrain the IsolationForest at most this often (seconds), unless enough
# new rows have accumulated sooner (see ModelConfig.retrain_growth_fraction).
RETRAIN_INTERVAL_SECONDS = 300.0

# Default per-alert-type suppression window (seconds).
DEFAULT_COOLDOWN_SECONDS = 10.0


def _check_positive_finite(name: str, value: float, *, allow_zero: bool = False) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}.")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")


def _check_positive_int(name: str, value: int, *, allow_zero: bool = False) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}.")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}.")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")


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
    # Ignore sub-pixel sensor jitter below this step distance when binning
    # cursor direction angles for Shannon entropy.
    min_step_px: float = 0.5

    def __post_init__(self) -> None:
        _check_positive_finite("high_cpm_threshold", self.high_cpm_threshold)
        _check_positive_finite("low_entropy_threshold", self.low_entropy_threshold, allow_zero=True)
        _check_positive_finite("straightness_threshold", self.straightness_threshold)
        if not (0.0 < self.straightness_threshold <= 1.0):
            raise ValueError(
                f"straightness_threshold must be in (0, 1], got {self.straightness_threshold!r}."
            )
        _check_positive_finite(
            "interval_variance_threshold", self.interval_variance_threshold, allow_zero=True
        )
        _check_positive_finite("bursty_cv_threshold", self.bursty_cv_threshold)
        _check_positive_finite("bursty_cpm_threshold", self.bursty_cpm_threshold)
        _check_positive_int("min_interval_count", self.min_interval_count, allow_zero=True)
        _check_positive_int("min_cursor_points", self.min_cursor_points, allow_zero=True)
        _check_positive_finite("min_step_px", self.min_step_px, allow_zero=True)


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
    # Sliding-window cap for retained training samples so memory and refit
    # cost remain strictly bounded during long-running sessions.
    max_train_samples: int = 1000
    # Minimum rows buffered before auto-fitting an unfitted detector.
    min_initial_samples: int = 10

    def __post_init__(self) -> None:
        _check_positive_finite("contamination", self.contamination)
        if not (0.0 < self.contamination <= 0.5):
            raise ValueError(f"contamination must be in (0, 0.5], got {self.contamination!r}.")
        _check_positive_int("n_estimators", self.n_estimators)
        _check_positive_finite("retrain_interval_seconds", self.retrain_interval_seconds)
        _check_positive_finite("retrain_growth_fraction", self.retrain_growth_fraction)
        _check_positive_int("max_train_samples", self.max_train_samples)
        _check_positive_int("min_initial_samples", self.min_initial_samples)


@dataclass(frozen=True)
class BIDSConfig:
    """Top-level configuration consumed by the engine and dashboard."""

    thresholds: RuleThresholds = field(default_factory=RuleThresholds)
    model: ModelConfig = field(default_factory=ModelConfig)
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    retrain_interval_seconds: float | None = None
    # Prevent rule-flagged anomalous windows from poisoning future retrains.
    exclude_anomalous_from_retrain: bool = True
    # Optional: also exclude ML-only anomalies from retrains. Defaults to False
    # so legitimate gradual user drift is not frozen out of the baseline;
    # enable when guarding against slow, sub-rule-threshold poisoning attacks.
    exclude_ml_anomalies_from_retrain: bool = False
    # Bounded in-memory retention limits.
    max_rows_in_memory: int = 5000
    max_alerts_in_memory: int = 1000
    # Optional file size limit when loading logs (50 MiB default).
    max_log_file_bytes: int = 50 * 1024 * 1024
    # Local-only log destinations (created on demand by the logger).
    log_path: Path = Path("data") / "behavioral_log.xlsx"
    sample_path: Path = Path("samples") / "synthetic_demo.xlsx"

    def __post_init__(self) -> None:
        if not isinstance(self.exclude_anomalous_from_retrain, bool):
            raise ValueError(
                "exclude_anomalous_from_retrain must be a bool, "
                f"got {type(self.exclude_anomalous_from_retrain).__name__}."
            )
        if not isinstance(self.exclude_ml_anomalies_from_retrain, bool):
            raise ValueError(
                "exclude_ml_anomalies_from_retrain must be a bool, "
                f"got {type(self.exclude_ml_anomalies_from_retrain).__name__}."
            )
        _check_positive_finite("cooldown_seconds", self.cooldown_seconds, allow_zero=True)
        _check_positive_int("max_rows_in_memory", self.max_rows_in_memory)
        _check_positive_int("max_alerts_in_memory", self.max_alerts_in_memory)
        _check_positive_int("max_log_file_bytes", self.max_log_file_bytes)
        object.__setattr__(self, "log_path", Path(self.log_path))
        object.__setattr__(self, "sample_path", Path(self.sample_path))

        # Single source of truth: if a top-level retrain_interval_seconds
        # override is given, propagate it directly into self.model so both
        # always agree. Otherwise mirror self.model.retrain_interval_seconds.
        if self.retrain_interval_seconds is not None:
            _check_positive_finite("retrain_interval_seconds", self.retrain_interval_seconds)
            effective = float(self.retrain_interval_seconds)
            if self.model.retrain_interval_seconds != effective:
                object.__setattr__(
                    self, "model", replace(self.model, retrain_interval_seconds=effective)
                )
        else:
            object.__setattr__(
                self, "retrain_interval_seconds", float(self.model.retrain_interval_seconds)
            )

    @property
    def effective_retrain_interval_seconds(self) -> float:
        """Effective retrain interval shared by top-level config and model."""
        return float(self.model.retrain_interval_seconds)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "thresholds": {
                "high_cpm_threshold": self.thresholds.high_cpm_threshold,
                "low_entropy_threshold": self.thresholds.low_entropy_threshold,
                "straightness_threshold": self.thresholds.straightness_threshold,
                "interval_variance_threshold": self.thresholds.interval_variance_threshold,
                "bursty_cv_threshold": self.thresholds.bursty_cv_threshold,
                "bursty_cpm_threshold": self.thresholds.bursty_cpm_threshold,
                "min_interval_count": self.thresholds.min_interval_count,
                "min_cursor_points": self.thresholds.min_cursor_points,
                "min_step_px": self.thresholds.min_step_px,
            },
            "model": {
                "contamination": self.model.contamination,
                "random_state": self.model.random_state,
                "n_estimators": self.model.n_estimators,
                "retrain_interval_seconds": self.model.retrain_interval_seconds,
                "retrain_growth_fraction": self.model.retrain_growth_fraction,
                "max_train_samples": self.model.max_train_samples,
                "min_initial_samples": self.model.min_initial_samples,
            },
            "cooldown_seconds": self.cooldown_seconds,
            "retrain_interval_seconds": self.retrain_interval_seconds,
            "exclude_anomalous_from_retrain": self.exclude_anomalous_from_retrain,
            "exclude_ml_anomalies_from_retrain": self.exclude_ml_anomalies_from_retrain,
            "max_rows_in_memory": self.max_rows_in_memory,
            "max_alerts_in_memory": self.max_alerts_in_memory,
            "max_log_file_bytes": self.max_log_file_bytes,
            "log_path": str(self.log_path),
            "sample_path": str(self.sample_path),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BIDSConfig:
        """Build a validated ``BIDSConfig`` from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Configuration root must be a JSON object.")
        allowed_top = {
            "thresholds",
            "model",
            "cooldown_seconds",
            "retrain_interval_seconds",
            "exclude_anomalous_from_retrain",
            "exclude_ml_anomalies_from_retrain",
            "max_rows_in_memory",
            "max_alerts_in_memory",
            "max_log_file_bytes",
            "log_path",
            "sample_path",
        }
        unknown_top = set(data) - allowed_top
        if unknown_top:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown_top)}")

        thresholds_raw = data.get("thresholds", {})
        if not isinstance(thresholds_raw, dict):
            raise ValueError("'thresholds' must be a JSON object.")
        thresholds = RuleThresholds(**thresholds_raw)

        model_raw = data.get("model", {})
        if not isinstance(model_raw, dict):
            raise ValueError("'model' must be a JSON object.")
        model = ModelConfig(**model_raw)

        kwargs: dict[str, Any] = {"thresholds": thresholds, "model": model}
        for key in allowed_top - {"thresholds", "model"}:
            if key in data:
                kwargs[key] = data[key]
        return cls(**kwargs)


def load_config(path: str | Path) -> BIDSConfig:
    """Load and validate a ``BIDSConfig`` from a local JSON file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    raw = json.loads(text)
    return BIDSConfig.from_dict(raw)

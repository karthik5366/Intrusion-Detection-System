"""Pipeline orchestration: features -> rules + IsolationForest -> cooldown.

For every feature window the engine records a verdict log row, emits at
most one structured ``Alert`` (subject to the per-type cooldown), feeds
the window to the detector's retraining buffer, and can flush all rows
to a local .xlsx/.csv log via ``bids.logger``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bids.config import BIDSConfig
from bids.features import FEATURE_COLUMNS
from bids.logger import LogWriter
from bids.model import BehavioralAnomalyDetector
from bids.rules import SEVERITY_RANK, AlertCooldown, evaluate_rules


@dataclass(frozen=True)
class Alert:
    """A single emitted (post-cooldown) detection."""

    timestamp: datetime
    alert_type: str
    reason: str
    severity: str
    source: str  # "rule" | "ml" | "both"
    features: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(timespec="seconds"),
            "alert_type": self.alert_type,
            "severity": self.severity,
            "source": self.source,
            "reason": self.reason,
        }


class BehavioralEngine:
    """Stateful detector pipeline. Safe to drive headless (no GUI)."""

    def __init__(
        self,
        config: BIDSConfig | None = None,
        *,
        model: BehavioralAnomalyDetector | None = None,
        cooldown: AlertCooldown | None = None,
        clock: Callable[[], float] | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.config = config or BIDSConfig()
        self.clock = clock
        self.model = model or BehavioralAnomalyDetector(
            self.config.model, clock=clock
        )
        self.cooldown = cooldown or AlertCooldown(
            cooldown_seconds=self.config.cooldown_seconds, clock=clock
        )
        self.log_path = Path(log_path) if log_path else None
        self._writer = LogWriter(self.log_path) if self.log_path else None
        self._rows: list[dict] = []
        self.alerts: list[Alert] = []
        self.samples_processed = 0
        self.rule_alert_windows = 0
        self.ml_alert_windows = 0
        self.both_alert_windows = 0
        self.alerts_emitted = 0
        self._retrains_observed = 0

    # -- training -------------------------------------------------------------
    def fit(self, X) -> "BehavioralEngine":
        """Train the ML detector on historical feature rows."""
        self.model.fit(X)
        self._retrains_observed = self.model.retrain_count
        return self

    fit_initial = fit

    # -- per-window pipeline -----------------------------------------------------
    def process_window(
        self, features: dict, *, timestamp: datetime | None = None
    ) -> Alert | None:
        """Judge one feature window; returns the emitted Alert or None.

        Every window is logged. An anomalous window that falls inside its
        alert type's cooldown is logged but not emitted again, and the
        suppressed duplicate is counted.
        """
        ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None)
        feats = {
            col: float(features.get(col, 0.0) or 0.0) for col in FEATURE_COLUMNS
        }
        for aux in ("interval_count", "cursor_point_count"):
            feats[aux] = float(features.get(aux, 0.0) or 0.0)

        hits = evaluate_rules(feats, self.config.thresholds)
        ml_anomaly = bool(self.model.is_fitted and self.model.predict_one(feats) == -1)
        rule_alert = bool(hits)
        anomaly = rule_alert or ml_anomaly

        if rule_alert:
            self.rule_alert_windows += 1
        if ml_anomaly:
            self.ml_alert_windows += 1
        if rule_alert and ml_anomaly:
            self.both_alert_windows += 1

        if rule_alert:
            source = "both" if ml_anomaly else "rule"
            alert_type = hits[0].alert_type
            reason = "; ".join(h.reason for h in hits)
            severity = max(
                (h.severity for h in hits), key=lambda s: SEVERITY_RANK.get(s, 0)
            )
        elif ml_anomaly:
            source = "ml"
            alert_type = "ml_anomaly"
            reason = "IsolationForest anomaly (ML)"
            severity = "medium"
        else:
            source = ""
            alert_type = ""
            reason = ""
            severity = ""

        row = {
            "timestamp": ts,
            **feats,
            "anomaly": anomaly,
            "reason": reason,
            "severity": severity,
            "source": source,
        }
        self._rows.append(row)
        if self._writer is not None:
            self._writer.append(row)
        self.samples_processed += 1

        # Feed the window to the retraining buffer (may refit the model).
        retrained = self.model.add_samples(feats)
        if retrained:
            self._retrains_observed = self.model.retrain_count

        if not anomaly:
            return None
        if not self.cooldown.try_acquire(alert_type):
            return None  # suppressed duplicate; counted by the cooldown
        alert = Alert(
            timestamp=ts,
            alert_type=alert_type,
            reason=reason,
            severity=severity,
            source=source,
            features=dict(feats),
        )
        self.alerts.append(alert)
        self.alerts_emitted += 1
        return alert

    # Alias matching the "process a window" naming used by callers/tests.
    process = process_window

    def process_batch(self, rows, *, start: datetime | None = None) -> list[Alert]:
        """Process an iterable of feature dicts or a DataFrame of windows."""
        if isinstance(rows, pd.DataFrame):
            records = rows.to_dict("records")
        else:
            records = list(rows)
        emitted: list[Alert] = []
        base = start
        for idx, rec in enumerate(records):
            ts = base
            if base is not None:
                ts = base + pd.Timedelta(seconds=idx)
                ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
            alert = self.process_window(rec, timestamp=ts)
            if alert is not None:
                emitted.append(alert)
        return emitted

    # -- introspection / persistence --------------------------------------------
    @property
    def suppressed_duplicates(self) -> int:
        return self.cooldown.total_suppressed

    @property
    def retrain_count(self) -> int:
        return self.model.retrain_count

    def get_summary(self) -> dict:
        return {
            "samples_processed": self.samples_processed,
            "rule_alerts": self.rule_alert_windows,
            "ml_alerts": self.ml_alert_windows,
            "both_alerts": self.both_alert_windows,
            "alerts_emitted": self.alerts_emitted,
            "suppressed_duplicates": self.suppressed_duplicates,
            "retrain_count": self.model.retrain_count,
            "retraining_triggered": self.model.retrain_count > 0,
            "model_fitted": self.model.is_fitted,
        }

    summary = get_summary

    def log_dataframe(self) -> pd.DataFrame:
        if self._writer is not None:
            return self._writer.to_dataframe()
        from bids.logger import _normalise

        return _normalise(pd.DataFrame(self._rows)) if self._rows else _normalise(
            pd.DataFrame(columns=["timestamp"] + FEATURE_COLUMNS)
        )

    def flush(self) -> Path | None:
        """Write accumulated rows to the configured log path, if any."""
        if self._writer is None:
            return None
        return self._writer.flush()

    def close(self) -> Path | None:
        return self.flush()

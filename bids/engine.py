"""Pipeline orchestration: features -> rules + IsolationForest -> cooldown.

For every feature window the engine records a verdict log row, emits at
most one structured ``Alert`` (subject to the per-type cooldown across all
co-firing rules), feeds eligible windows to the detector's retraining
buffer (excluding rule-flagged anomalies by default to prevent baseline
poisoning), and can flush rows to a local .xlsx/.csv log via ``bids.logger``.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from bids.config import BIDSConfig
from bids.features import FEATURE_COLUMNS, finite_float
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
    ml_score: float = 0.0
    risk_score: float = 0.0
    contributing_features: tuple[str, ...] = ()
    features: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(timespec="seconds"),
            "alert_type": self.alert_type,
            "severity": self.severity,
            "source": self.source,
            "ml_score": round(self.ml_score, 4),
            "risk_score": round(self.risk_score, 4),
            "contributing_features": list(self.contributing_features),
            "reason": self.reason,
        }


class BehavioralEngine:
    """Thread-safe stateful detector pipeline. Safe to drive headless (no GUI)."""

    def __init__(
        self,
        config: BIDSConfig | None = None,
        *,
        model: BehavioralAnomalyDetector | None = None,
        cooldown: AlertCooldown | None = None,
        clock: Callable[[], float] | None = None,
        log_path: str | Path | None = None,
        log_auto_flush_every: int = 0,
    ) -> None:
        self.config = config or BIDSConfig()
        self.clock = clock
        self._lock = threading.RLock()
        self.model = model or BehavioralAnomalyDetector(
            self.config.model, clock=clock
        )
        self.cooldown = cooldown or AlertCooldown(
            cooldown_seconds=self.config.cooldown_seconds, clock=clock
        )
        self.log_path = Path(log_path) if log_path else None
        self._writer = (
            LogWriter(
                self.log_path,
                auto_flush_every=log_auto_flush_every,
                max_rows_in_memory=self.config.max_rows_in_memory,
            )
            if self.log_path
            else None
        )
        # Keep only one in-memory row buffer: delegate to _writer when configured.
        self._rows: deque[dict] = deque(maxlen=self.config.max_rows_in_memory)
        self.alerts: deque[Alert] = deque(maxlen=self.config.max_alerts_in_memory)
        self.samples_processed = 0
        self.rule_alert_windows = 0
        self.ml_alert_windows = 0
        self.both_alert_windows = 0
        self.alerts_emitted = 0

    # -- training -------------------------------------------------------------
    def fit(self, X) -> BehavioralEngine:
        """Train the ML detector on historical feature rows."""
        with self._lock:
            self.model.fit(X)
        return self

    fit_initial = fit

    # -- per-window pipeline -----------------------------------------------------
    def process_window(
        self, features: dict, *, timestamp: datetime | None = None
    ) -> Alert | None:
        """Judge one feature window; returns the emitted Alert or None.

        Every window is logged. Anomalous windows inside their alert type's
        cooldown are logged but not emitted again, and suppressed duplicates
        are counted. Co-firing rule types are evaluated independently so one
        cooled-down rule does not mask another active rule type.
        """
        ts = timestamp or datetime.now(UTC).replace(tzinfo=None)
        raw_features = features if isinstance(features, dict) else {}

        # Preserve raw values for rule non-finite checks so NaN/inf never fail open.
        hits = evaluate_rules(raw_features, self.config.thresholds)

        feats = {
            col: finite_float(raw_features.get(col, 0.0), 0.0) for col in FEATURE_COLUMNS
        }
        for aux in ("interval_count", "cursor_point_count"):
            feats[aux] = finite_float(raw_features.get(aux, 0.0), 0.0)

        with self._lock:
            ml_label, ml_score, risk_score = self.model.score_and_predict_one(feats)
            ml_anomaly = bool(self.model.is_fitted and ml_label == -1)
            rule_alert = bool(hits)
            anomaly = rule_alert or ml_anomaly

            if rule_alert:
                self.rule_alert_windows += 1
            if ml_anomaly:
                self.ml_alert_windows += 1
            if rule_alert and ml_anomaly:
                self.both_alert_windows += 1

            contributing: tuple[str, ...] = ()
            if anomaly and self.model.is_fitted:
                contributing = tuple(self.model.explain_features(feats, top_k=3))

            if rule_alert:
                source = "both" if ml_anomaly else "rule"
                reason = "; ".join(h.reason for h in hits)
                severity = max(
                    (h.severity for h in hits), key=lambda s: SEVERITY_RANK.get(s, 0)
                )
            elif ml_anomaly:
                source = "ml"
                reason = (
                    f"IsolationForest anomaly (score {ml_score:.3f}): "
                    + ", ".join(contributing)
                    if contributing
                    else f"IsolationForest anomaly (score {ml_score:.3f})"
                )
                severity = "medium"
            else:
                source = ""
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
            if self._writer is not None:
                self._writer.append(row)
            else:
                self._rows.append(row)
            self.samples_processed += 1

            # Prevent rule-flagged (and optionally ML-flagged) anomalies from
            # poisoning the retrain baseline.
            skip_retrain = (
                (self.config.exclude_anomalous_from_retrain and rule_alert)
                or (self.config.exclude_ml_anomalies_from_retrain and ml_anomaly)
            )
            if not skip_retrain:
                self.model.add_samples(feats)

            if not anomaly:
                return None

            if rule_alert:
                # Evaluate cooldown across ALL co-firing rule types so one
                # suppressed type does not hide a newly firing type.
                # Order by severity desc while keeping rule order for ties.
                ordered = sorted(
                    hits, key=lambda h: SEVERITY_RANK.get(h.severity, 0), reverse=True
                )
                unsuppressed = [
                    h for h in ordered if not self.cooldown.is_suppressed(h.alert_type)
                ]
                if not unsuppressed:
                    # Record exactly one suppressed duplicate for this window.
                    self.cooldown.try_acquire(ordered[0].alert_type)
                    return None
                for h in unsuppressed:
                    self.cooldown.try_acquire(h.alert_type)
                emitted_hits = unsuppressed
                alert_type = emitted_hits[0].alert_type
                emit_reason = "; ".join(h.reason for h in emitted_hits)
                emit_severity = max(
                    (h.severity for h in emitted_hits),
                    key=lambda s: SEVERITY_RANK.get(s, 0),
                )
                emit_risk = max(risk_score, 0.75 if emit_severity == "high" else 0.55)
            else:
                alert_type = "ml_anomaly"
                if not self.cooldown.try_acquire(alert_type):
                    return None
                emit_reason = reason
                emit_severity = severity
                emit_risk = risk_score

            alert = Alert(
                timestamp=ts,
                alert_type=alert_type,
                reason=emit_reason,
                severity=emit_severity,
                source=source,
                ml_score=ml_score,
                risk_score=emit_risk,
                contributing_features=contributing,
                features=dict(feats),
            )
            self.alerts.append(alert)
            self.alerts_emitted += 1
            return alert

    # Alias matching the "process a window" naming used by callers/tests.
    process = process_window

    def process_batch(self, rows, *, start: datetime | None = None) -> list[Alert]:
        """Process an iterable of feature dicts or a DataFrame of windows."""
        records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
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
        with self._lock:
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
                "train_window_size": self.model.fit_row_count,
            }

    summary = get_summary

    def log_dataframe(self) -> pd.DataFrame:
        with self._lock:
            if self._writer is not None:
                return self._writer.to_dataframe()
            from bids.logger import LOG_COLUMNS, _normalise

            return (
                _normalise(pd.DataFrame(list(self._rows)))
                if self._rows
                else _normalise(pd.DataFrame(columns=LOG_COLUMNS))
            )

    def flush(self) -> Path | None:
        """Write accumulated rows to the configured log path, if any."""
        with self._lock:
            if self._writer is None:
                return None
            return self._writer.flush()

    def close(self) -> Path | None:
        return self.flush()

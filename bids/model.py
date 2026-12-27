"""IsolationForest behavioural anomaly detector with periodic retraining.

Scikit-learn convention used throughout: ``predict`` returns ``-1`` for an
anomaly and ``1`` for normal. An unfitted detector never touches the
scaler; it safely reports every window as normal (``1``) so the rule
engine can run before any training data exists.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from bids.config import RETRAIN_INTERVAL_SECONDS, ModelConfig
from bids.features import FEATURE_COLUMNS


class BehavioralAnomalyDetector:
    """StandardScaler + IsolationForest detector over behavioural features.

    Retraining policy: refit when at least ``retrain_interval_seconds``
    (default 300s) have elapsed since the last fit *and* new rows have
    been observed, or when new rows since the last fit reach
    ``retrain_growth_fraction`` (default +20%) of the fit-set size.
    ``clock`` is injectable for deterministic tests.
    """

    RETRAIN_INTERVAL_SECONDS = RETRAIN_INTERVAL_SECONDS

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or ModelConfig()
        self._clock: Callable[[], float] = clock or time.monotonic
        self.scaler = StandardScaler()
        self.forest = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
        )
        self.is_fitted: bool = False
        self.last_fit_time: float | None = None
        self.fit_row_count: int = 0
        self.rows_since_fit: int = 0
        self.retrain_count: int = 0
        self._train_X: pd.DataFrame | None = None
        self._pending_X: pd.DataFrame | None = None

    # -- input normalisation -------------------------------------------------
    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        """Coerce DataFrame / array / dict input to a FEATURE_COLUMNS frame."""
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        elif isinstance(X, dict):
            frame = pd.DataFrame([X])
        else:
            frame = pd.DataFrame(X, columns=FEATURE_COLUMNS)
        for col in FEATURE_COLUMNS:
            if col not in frame.columns:
                frame[col] = 0.0
        frame = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        return frame.fillna(0.0).reset_index(drop=True)

    # -- fitting --------------------------------------------------------------
    def fit(self, X) -> "BehavioralAnomalyDetector":
        """Fit scaler + forest on ``X`` and reset retrain bookkeeping."""
        frame = self._to_frame(X)
        if frame.empty:
            raise ValueError("Cannot fit BehavioralAnomalyDetector on empty data.")
        scaled = self.scaler.fit_transform(frame.to_numpy(dtype=float))
        self.forest.fit(scaled)
        self._train_X = frame
        self._pending_X = frame.iloc[0:0].copy()
        self.is_fitted = True
        self.last_fit_time = self._clock()
        self.fit_row_count = len(frame)
        self.rows_since_fit = 0
        return self

    def _refit_on_buffer(self) -> None:
        assert self._train_X is not None
        combined = (
            pd.concat([self._train_X, self._pending_X], ignore_index=True)
            if self._pending_X is not None and len(self._pending_X)
            else self._train_X
        )
        scaled = self.scaler.fit_transform(combined.to_numpy(dtype=float))
        self.forest.fit(scaled)
        self._train_X = combined
        self._pending_X = combined.iloc[0:0].copy()
        self.last_fit_time = self._clock()
        self.fit_row_count = len(combined)
        self.rows_since_fit = 0
        self.retrain_count += 1

    # -- retraining ------------------------------------------------------------
    def should_retrain(self) -> bool:
        """True when the 300s interval or the +20% growth trigger has fired."""
        if not self.is_fitted or self.rows_since_fit <= 0:
            return False
        if self.last_fit_time is not None:
            elapsed = self._clock() - self.last_fit_time
            if elapsed >= self.config.retrain_interval_seconds:
                return True
        if self.fit_row_count > 0:
            growth_needed = self.config.retrain_growth_fraction * self.fit_row_count
            if self.rows_since_fit >= growth_needed:
                return True
        return False

    def add_samples(self, X) -> bool:
        """Buffer new rows; retrain if a trigger fires. Returns True if retrained.

        Before the first fit, rows are buffered and the detector fits once
        at least 10 rows are available.
        """
        frame = self._to_frame(X)
        if frame.empty:
            return False
        if not self.is_fitted:
            buffered = (
                frame
                if self._pending_X is None or len(self._pending_X) == 0
                else pd.concat([self._pending_X, frame], ignore_index=True)
            )
            self._pending_X = buffered
            if len(buffered) >= 10:
                self.fit(buffered)
                return True
            return False
        self._pending_X = (
            frame
            if self._pending_X is None or len(self._pending_X) == 0
            else pd.concat([self._pending_X, frame], ignore_index=True)
        )
        self.rows_since_fit += len(frame)
        if self.should_retrain():
            self._refit_on_buffer()
            return True
        return False

    # Alias with a name that reads naturally at call sites.
    def observe(self, X) -> bool:
        return self.add_samples(X)

    def maybe_retrain(self) -> bool:
        """Retrain from buffered rows if a trigger has fired."""
        if self.should_retrain():
            self._refit_on_buffer()
            return True
        return False

    # -- prediction --------------------------------------------------------------
    def predict(self, X) -> list[int]:
        """Predict per-row labels: -1 = anomaly, 1 = normal.

        Safe before fitting: returns all-normal (1) without touching the
        scaler, instead of raising a not-fitted error.
        """
        frame = self._to_frame(X)
        if frame.empty:
            return []
        if not self.is_fitted:
            return [1] * len(frame)
        scaled = self.scaler.transform(frame.to_numpy(dtype=float))
        return [int(v) for v in self.forest.predict(scaled)]

    def predict_one(self, features: dict) -> int:
        """Predict a single feature dict: -1 = anomaly, 1 = normal."""
        return self.predict(features)[0]

    def is_anomaly(self, X) -> list[bool]:
        return [v == -1 for v in self.predict(X)]

    def decision_function(self, X) -> list[float]:
        """Anomaly scores (lower = more anomalous); zeros before fitting."""
        frame = self._to_frame(X)
        if frame.empty:
            return []
        if not self.is_fitted:
            return [0.0] * len(frame)
        scaled = self.scaler.transform(frame.to_numpy(dtype=float))
        return [float(v) for v in self.forest.decision_function(scaled)]

    # Backwards-friendly alias.
    def anomaly_scores(self, X) -> list[float]:
        return self.decision_function(X)

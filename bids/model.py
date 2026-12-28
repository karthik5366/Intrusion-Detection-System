"""IsolationForest behavioural anomaly detector with periodic retraining.

Scikit-learn convention used throughout: ``predict`` returns ``-1`` for an
anomaly and ``1`` for normal. An unfitted detector never touches the
scaler; it safely reports every window as normal (``1``) so the rule
engine can run before any training data exists.

Performance & safety notes:
- Single-row prediction (``predict_one``, ``decision_function_one``) uses a
  direct NumPy path that bypasses per-call DataFrame construction.
- ``±inf`` and ``NaN`` values are sanitized to ``0.0`` on both batch and
  single-row paths.
- Training and pending buffers are bounded by ``config.max_train_samples``
  (sliding window) so memory and refit cost stay bounded indefinitely.
- Constant-variance baseline columns are detected and excluded from
  z-score explainability without breaking ``IsolationForest``.
- Zero pickle/joblib: ``export_metadata()`` returns a plain JSON-safe dict.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from bids.config import RETRAIN_INTERVAL_SECONDS, ModelConfig
from bids.features import FEATURE_COLUMNS

_N_FEATURES = len(FEATURE_COLUMNS)


def _average_path_length(n: float) -> float:
    """Exact average path length c(n) of an unsuccessful BST search."""
    if n <= 1.0:
        return 0.0
    if n == 2.0:
        return 1.0
    return 2.0 * (math.log(n - 1.0) + float(np.euler_gamma)) - 2.0 * (n - 1.0) / n


def _safe_float(value: object) -> float:
    if value is None:
        return 0.0
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) else 0.0


def _sigmoid_risk(decision_score: float) -> float:
    """Map IsolationForest decision_function score to a monotonic [0, 1] risk.

    Negative decision_function scores indicate anomalies (risk > 0.5).
    Positive scores indicate normal inliers (risk < 0.5).
    """
    if not math.isfinite(decision_score):
        return 1.0
    # Scale factor of 10 gives crisp separation across typical IF score ranges
    # (-0.30..+0.20) while remaining smooth and strictly monotonic.
    x = max(-60.0, min(60.0, -10.0 * decision_score))
    return float(1.0 / (1.0 + math.exp(-x)))


class BehavioralAnomalyDetector:
    """Thread-safe StandardScaler + IsolationForest behavioural detector.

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
        self._lock = threading.RLock()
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
        self._train_arr: np.ndarray | None = None
        self._pending_arr: np.ndarray = np.empty((0, _N_FEATURES), dtype=float)
        # Cached scaler statistics for fast 1-row scaling & explainability.
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._constant_mask: np.ndarray | None = None
        # Compiled read-only tree tables for fast single-row inference
        # (bypasses joblib.Parallel overhead per window).
        self._compiled_trees: list[tuple[list[int], list[int], list[int], list[float], list[float]]] = []
        self._inv_denom: float = 0.0
        self._forest_offset: float = 0.0

    @property
    def _train_X(self) -> pd.DataFrame | None:
        """Read-only DataFrame view of the retained training window."""
        with self._lock:
            if self._train_arr is None:
                return None
            return pd.DataFrame(self._train_arr, columns=FEATURE_COLUMNS)

    # -- input normalisation -------------------------------------------------
    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        """Coerce DataFrame / array / dict input to a finite FEATURE_COLUMNS frame."""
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
        frame = frame.replace([np.inf, -np.inf], np.nan)
        return frame.fillna(0.0).reset_index(drop=True)

    @staticmethod
    def _to_row_array(features: dict) -> np.ndarray:
        """Fast 1-row conversion to a finite (1, n_features) float64 array."""
        row = np.empty((1, _N_FEATURES), dtype=float)
        for idx, col in enumerate(FEATURE_COLUMNS):
            row[0, idx] = _safe_float(features.get(col, 0.0))
        return row

    def _to_array(self, X) -> np.ndarray:
        if isinstance(X, dict):
            return self._to_row_array(X)
        frame = self._to_frame(X)
        if frame.empty:
            return np.empty((0, _N_FEATURES), dtype=float)
        arr = frame.to_numpy(dtype=float, copy=True)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _scale_row(self, row: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._scale is not None
        return (row - self._mean) / self._scale

    def _cache_scaler_stats(self) -> None:
        mean = np.asarray(self.scaler.mean_, dtype=float)
        var = np.asarray(self.scaler.var_, dtype=float)
        scale_raw = np.asarray(self.scaler.scale_, dtype=float)
        # StandardScaler replaces zero scale_ with 1.0, so detect constant
        # columns from var_ (true pre-replacement variance).
        self._constant_mask = var <= 1e-24
        self._mean = mean
        self._scale = np.where(self._constant_mask | (scale_raw <= 1e-12), 1.0, scale_raw)

    def _compile_forest_fast_path(self) -> None:
        """Flatten fitted IsolationForest trees for sub-millisecond 1-row scoring."""
        f = self.forest
        c_max = _average_path_length(float(f.max_samples_))
        compiled: list[tuple[list[int], list[int], list[int], list[float], list[float]]] = []
        for tree, feat_idx in zip(f.estimators_, f.estimators_features_, strict=False):
            tr = tree.tree_
            cl = tr.children_left.tolist()
            cr = tr.children_right.tolist()
            fe = tr.feature.tolist()
            th = tr.threshold.tolist()
            ns = tr.n_node_samples
            leaf_val = [0.0] * tr.node_count
            stack = [(0, 0)]
            while stack:
                nid, depth = stack.pop()
                if cl[nid] == -1:
                    leaf_val[nid] = float(depth) + _average_path_length(float(ns[nid]))
                else:
                    stack.append((cl[nid], depth + 1))
                    stack.append((cr[nid], depth + 1))
            fi = feat_idx.tolist() if hasattr(feat_idx, "tolist") else list(feat_idx)
            fe_mapped = [fi[i] if i >= 0 else -1 for i in fe]
            compiled.append((cl, cr, fe_mapped, th, leaf_val))
        self._compiled_trees = compiled
        self._inv_denom = -1.0 / (len(compiled) * c_max) if compiled and c_max > 0 else 0.0
        self._forest_offset = float(f.offset_)

    def _fast_decision_score(self, scaled_row: np.ndarray) -> float:
        x32 = scaled_row[0].astype(np.float32, copy=False).tolist()
        total = 0.0
        for cl, cr, fe, th, lv in self._compiled_trees:
            n = 0
            while cl[n] != -1:
                n = cl[n] if x32[fe[n]] <= th[n] else cr[n]
            total += lv[n]
        return float(-(2.0 ** (total * self._inv_denom)) - self._forest_offset)

    def _trim_to_cap(self, arr: np.ndarray) -> np.ndarray:
        cap = self.config.max_train_samples
        if len(arr) > cap:
            return arr[-cap:].copy()
        return arr

    # -- fitting --------------------------------------------------------------
    def fit(self, X) -> BehavioralAnomalyDetector:
        """Fit scaler + forest on ``X`` and reset retrain bookkeeping."""
        arr = self._to_array(X)
        if len(arr) == 0:
            raise ValueError("Cannot fit BehavioralAnomalyDetector on empty data.")
        arr = self._trim_to_cap(arr)
        with self._lock:
            scaled = self.scaler.fit_transform(arr)
            self._cache_scaler_stats()
            self.forest.fit(scaled)
            self._compile_forest_fast_path()
            self._train_arr = arr
            self._pending_arr = np.empty((0, _N_FEATURES), dtype=float)
            self.is_fitted = True
            self.last_fit_time = self._clock()
            self.fit_row_count = len(arr)
            self.rows_since_fit = 0
        return self

    def _refit_on_buffer(self) -> None:
        assert self._train_arr is not None
        if len(self._pending_arr) > 0:
            combined = np.vstack([self._train_arr, self._pending_arr])
        else:
            combined = self._train_arr
        combined = self._trim_to_cap(combined)
        scaled = self.scaler.fit_transform(combined)
        self._cache_scaler_stats()
        self.forest.fit(scaled)
        self._compile_forest_fast_path()
        self._train_arr = combined
        self._pending_arr = np.empty((0, _N_FEATURES), dtype=float)
        self.last_fit_time = self._clock()
        self.fit_row_count = len(combined)
        self.rows_since_fit = 0
        self.retrain_count += 1

    # -- retraining ------------------------------------------------------------
    def should_retrain(self) -> bool:
        """True when the interval or growth trigger has fired."""
        with self._lock:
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
        at least ``config.min_initial_samples`` rows are available.
        """
        arr = self._to_array(X)
        if len(arr) == 0:
            return False
        with self._lock:
            if len(self._pending_arr) == 0:
                self._pending_arr = self._trim_to_cap(arr)
            else:
                self._pending_arr = self._trim_to_cap(np.vstack([self._pending_arr, arr]))

            if not self.is_fitted:
                if len(self._pending_arr) >= self.config.min_initial_samples:
                    self.fit(self._pending_arr)
                    return True
                return False

            self.rows_since_fit += len(arr)
            if self.should_retrain():
                self._refit_on_buffer()
                return True
            return False

    # Alias with a name that reads naturally at call sites.
    def observe(self, X) -> bool:
        return self.add_samples(X)

    def maybe_retrain(self) -> bool:
        """Retrain from buffered rows if a trigger has fired."""
        with self._lock:
            if self.should_retrain():
                self._refit_on_buffer()
                return True
            return False

    # -- fast single-row & batch prediction -----------------------------------
    def predict(self, X) -> list[int]:
        """Predict per-row labels: -1 = anomaly, 1 = normal.

        Safe before fitting: returns all-normal (1) without touching the
        scaler, instead of raising a not-fitted error.
        """
        arr = self._to_array(X)
        if len(arr) == 0:
            return []
        with self._lock:
            if not self.is_fitted:
                return [1] * len(arr)
            scaled = self.scaler.transform(arr)
            return [int(v) for v in self.forest.predict(scaled)]

    def predict_one(self, features: dict) -> int:
        """Fast single-window prediction: -1 = anomaly, 1 = normal."""
        label, _, _ = self.score_and_predict_one(features)
        return label

    def decision_function_one(self, features: dict) -> float:
        """Fast single-window anomaly score (lower = more anomalous)."""
        _, score, _ = self.score_and_predict_one(features)
        return score

    def score_and_predict_one(self, features: dict) -> tuple[int, float, float]:
        """Single locked fast-path pass returning ``(label, ml_score, risk_score)``.

        Matches scikit-learn's ``IsolationForest.decision_function`` to
        machine precision while bypassing per-call ``joblib.Parallel``
        dispatch overhead.
        """
        row = self._to_row_array(features)
        with self._lock:
            if not self.is_fitted:
                return 1, 0.0, 0.0
            scaled = self._scale_row(row)
            if self._compiled_trees:
                score = self._fast_decision_score(scaled)
            else:
                score = float(self.forest.decision_function(scaled)[0])
        label = -1 if score < 0.0 else 1
        return label, score, _sigmoid_risk(score)

    def risk_score_one(self, features: dict, *, ml_score: float | None = None) -> float:
        """Normalized monotonic risk score in ``[0.0, 1.0]``."""
        score = self.decision_function_one(features) if ml_score is None else ml_score
        return _sigmoid_risk(score)

    def explain_features(self, features: dict, *, top_k: int = 3) -> list[str]:
        """Top-k human-readable z-score deviations vs. the training baseline.

        Example: ``["cpm (+11.2σ)", "cursor_straightness (+4.8σ)"]``.
        Constant-variance baseline columns are skipped safely.
        """
        with self._lock:
            if not self.is_fitted or self._mean is None or self._scale is None:
                return []
            mean = self._mean.copy()
            scale = self._scale.copy()
            const_mask = (
                self._constant_mask.copy()
                if self._constant_mask is not None
                else np.zeros(_N_FEATURES, dtype=bool)
            )
        row = self._to_row_array(features)[0]
        deviations: list[tuple[float, str]] = []
        for idx, col in enumerate(FEATURE_COLUMNS):
            if const_mask[idx]:
                continue
            z = float((row[idx] - mean[idx]) / scale[idx])
            if abs(z) < 0.5:
                continue
            deviations.append((abs(z), f"{col} ({z:+.1f}σ)"))
        deviations.sort(key=lambda item: item[0], reverse=True)
        return [label for _, label in deviations[: max(0, top_k)]]

    def is_anomaly(self, X) -> list[bool]:
        return [v == -1 for v in self.predict(X)]

    def decision_function(self, X) -> list[float]:
        """Anomaly scores (lower = more anomalous); zeros before fitting."""
        arr = self._to_array(X)
        if len(arr) == 0:
            return []
        with self._lock:
            if not self.is_fitted:
                return [0.0] * len(arr)
            scaled = self.scaler.transform(arr)
            return [float(v) for v in self.forest.decision_function(scaled)]

    # Backwards-friendly alias.
    def anomaly_scores(self, X) -> list[float]:
        return self.decision_function(X)

    # -- safe metadata snapshot (NO pickle/joblib) ----------------------------
    def export_metadata(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the fitted baseline."""
        with self._lock:
            if not self.is_fitted or self._mean is None or self._scale is None:
                return {
                    "is_fitted": False,
                    "fit_row_count": 0,
                    "retrain_count": self.retrain_count,
                    "feature_columns": list(FEATURE_COLUMNS),
                    "mean_": {},
                    "scale_": {},
                    "constant_columns": [],
                    "config": {
                        "contamination": self.config.contamination,
                        "random_state": self.config.random_state,
                        "n_estimators": self.config.n_estimators,
                        "retrain_interval_seconds": self.config.retrain_interval_seconds,
                        "retrain_growth_fraction": self.config.retrain_growth_fraction,
                        "max_train_samples": self.config.max_train_samples,
                    },
                }
            const_cols = [
                col
                for idx, col in enumerate(FEATURE_COLUMNS)
                if self._constant_mask is not None and self._constant_mask[idx]
            ]
            return {
                "is_fitted": True,
                "fit_row_count": self.fit_row_count,
                "retrain_count": self.retrain_count,
                "feature_columns": list(FEATURE_COLUMNS),
                "mean_": {col: float(self._mean[i]) for i, col in enumerate(FEATURE_COLUMNS)},
                "scale_": {col: float(self.scaler.scale_[i]) for i, col in enumerate(FEATURE_COLUMNS)},
                "constant_columns": const_cols,
                "config": {
                    "contamination": self.config.contamination,
                    "random_state": self.config.random_state,
                    "n_estimators": self.config.n_estimators,
                    "retrain_interval_seconds": self.config.retrain_interval_seconds,
                    "retrain_growth_fraction": self.config.retrain_growth_fraction,
                    "max_train_samples": self.config.max_train_samples,
                },
            }

import pandas as pd
import pytest

from bids.model import BehavioralAnomalyDetector
from bids.synthetic import generate_synthetic


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


BOT_ROW = {
    "cpm": 5000.0,
    "backspace_count": 0.0,
    "modifier_count": 0.0,
    "interval_mean": 0.012,
    "interval_std": 0.0005,
    "interval_variance": 2.5e-7,
    "interval_cv": 0.04,
    "cursor_straightness": 1.0,
    "shannon_entropy": 0.0,
    "mouse_speed_mean": 450.0,
    "mouse_speed_std": 2.0,
    "click_interval_std": 0.005,
}


def human_rows(n: int, seed: int = 1) -> pd.DataFrame:
    return generate_synthetic(n_human=n, n_bot=0, seed=seed).head(n)


def test_unfitted_detector_safely_predicts_normal():
    detector = BehavioralAnomalyDetector(clock=FakeClock())
    frame = human_rows(5)
    # Must not raise a not-fitted error from the scaler.
    assert detector.predict(frame) == [1, 1, 1, 1, 1]
    assert detector.predict_one(BOT_ROW) == 1
    assert detector.decision_function(frame) == [0.0] * 5
    assert detector.is_fitted is False


def test_fit_then_extreme_bot_row_is_anomaly():
    detector = BehavioralAnomalyDetector(clock=FakeClock())
    detector.fit(human_rows(200, seed=3))
    assert detector.is_fitted is True
    # IsolationForest convention: -1 == anomaly, 1 == normal.
    assert detector.predict_one(BOT_ROW) == -1
    assert detector.predict(BOT_ROW) == [-1]
    # A central (per-feature median) human window is unambiguously normal.
    # (An arbitrary training row is not used: with contamination=0.05 the
    # forest legitimately flags ~5% of training points.)
    train = human_rows(200, seed=3)
    from bids.features import FEATURE_COLUMNS

    normal_row = {col: float(train[col].median()) for col in FEATURE_COLUMNS}
    assert detector.predict_one(normal_row) == 1


def test_fit_on_empty_raises():
    detector = BehavioralAnomalyDetector(clock=FakeClock())
    with pytest.raises(ValueError):
        detector.fit(pd.DataFrame(columns=["cpm"]))


def test_retrain_after_300_seconds_with_new_rows():
    clock = FakeClock()
    detector = BehavioralAnomalyDetector(clock=clock)
    detector.fit(human_rows(100, seed=5))
    assert detector.add_samples(human_rows(5, seed=6)) is False
    assert detector.retrain_count == 0
    clock.advance(300.0)
    assert detector.should_retrain() is True
    assert detector.maybe_retrain() is True
    assert detector.retrain_count == 1
    assert detector.rows_since_fit == 0
    # No new rows since the retrain -> no further retrain.
    clock.advance(300.0)
    assert detector.maybe_retrain() is False


def test_retrain_on_twenty_percent_growth():
    clock = FakeClock()  # clock never advances: growth must trigger alone
    detector = BehavioralAnomalyDetector(clock=clock)
    detector.fit(human_rows(100, seed=7))
    assert detector.add_samples(human_rows(19, seed=8)) is False
    assert detector.retrain_count == 0
    assert detector.add_samples(human_rows(1, seed=9)) is True
    assert detector.retrain_count == 1
    assert detector.fit_row_count == 120


def test_add_samples_before_fit_buffers_until_ten_rows():
    detector = BehavioralAnomalyDetector(clock=FakeClock())
    assert detector.add_samples(human_rows(5, seed=10)) is False
    assert detector.is_fitted is False
    assert detector.add_samples(human_rows(5, seed=11)) is True
    assert detector.is_fitted is True

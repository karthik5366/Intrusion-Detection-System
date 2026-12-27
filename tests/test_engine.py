import pandas as pd

from bids.engine import BehavioralEngine
from bids.logger import load_log
from bids.synthetic import generate_synthetic


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


HUMAN = {
    "cpm": 240.0, "backspace_count": 4.0, "modifier_count": 5.0,
    "interval_mean": 0.25, "interval_std": 0.05, "interval_variance": 0.0025,
    "interval_cv": 0.2, "cursor_straightness": 0.7, "shannon_entropy": 2.0,
    "mouse_speed_mean": 350.0, "mouse_speed_std": 140.0,
    "click_interval_std": 0.5, "interval_count": 50.0, "cursor_point_count": 30.0,
}

BOT = {
    "cpm": 1800.0, "backspace_count": 0.0, "modifier_count": 0.0,
    "interval_mean": 0.033, "interval_std": 0.0005, "interval_variance": 2.5e-7,
    "interval_cv": 0.015, "cursor_straightness": 0.995, "shannon_entropy": 0.1,
    "mouse_speed_mean": 450.0, "mouse_speed_std": 5.0,
    "click_interval_std": 0.01, "interval_count": 60.0, "cursor_point_count": 40.0,
}


def trained_engine(clock=None, **kwargs):
    engine = BehavioralEngine(clock=clock, **kwargs)
    engine.fit(generate_synthetic(n_human=120, n_bot=30, seed=42))
    return engine


def test_human_window_emits_no_alert():
    engine = trained_engine(clock=FakeClock())
    assert engine.process_window(dict(HUMAN)) is None
    summary = engine.get_summary()
    assert summary["samples_processed"] == 1
    assert summary["alerts_emitted"] == 0


def test_bot_window_emits_structured_alert():
    engine = trained_engine(clock=FakeClock())
    alert = engine.process_window(dict(BOT))
    assert alert is not None
    assert alert.alert_type == "high_cpm"
    assert alert.severity == "high"
    assert alert.source in {"rule", "both"}
    assert alert.reason  # non-empty human-readable reason
    summary = engine.get_summary()
    assert summary["alerts_emitted"] == 1
    assert summary["rule_alerts"] >= 1


def test_duplicate_bot_window_suppressed_then_emitted_after_cooldown():
    clock = FakeClock()
    engine = trained_engine(clock=clock)
    first = engine.process_window(dict(BOT))
    second = engine.process_window(dict(BOT))  # same instant: suppressed
    assert first is not None
    assert second is None
    assert engine.suppressed_duplicates == 1
    clock.advance(11.0)
    third = engine.process_window(dict(BOT))
    assert third is not None
    assert engine.get_summary()["alerts_emitted"] == 2


def test_engine_writes_excel_log(tmp_path):
    log_path = tmp_path / "engine_log.xlsx"
    engine = trained_engine(clock=FakeClock(), log_path=log_path)
    engine.process_window(dict(HUMAN))
    engine.process_window(dict(BOT))
    engine.process_window(dict(HUMAN))
    engine.flush()
    assert log_path.exists()
    loaded = load_log(log_path)
    assert len(loaded) == 3
    assert int(loaded["anomaly"].sum()) == 1


def test_engine_retrains_on_growth():
    engine = BehavioralEngine(clock=FakeClock())
    engine.fit(generate_synthetic(n_human=50, n_bot=0, seed=5))
    for _ in range(10):  # 10 new rows == +20% of the 50-row fit set
        engine.process_window(dict(HUMAN))
    assert engine.retrain_count >= 1
    assert engine.get_summary()["retraining_triggered"] is True


def test_process_batch_counts():
    engine = trained_engine(clock=FakeClock())
    emitted = engine.process_batch([dict(HUMAN), dict(BOT), dict(HUMAN)])
    assert len(emitted) == 1
    assert engine.get_summary()["samples_processed"] == 3
    frame = engine.log_dataframe()
    assert isinstance(frame, pd.DataFrame) and len(frame) == 3

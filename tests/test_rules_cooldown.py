import pytest

from bids.rules import AlertCooldown, evaluate_rules


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def human_features(**overrides):
    feats = {
        "cpm": 240.0,
        "backspace_count": 4.0,
        "modifier_count": 5.0,
        "interval_mean": 0.25,
        "interval_std": 0.05,
        "interval_variance": 0.0025,
        "interval_cv": 0.2,
        "cursor_straightness": 0.7,
        "shannon_entropy": 2.0,
        "mouse_speed_mean": 350.0,
        "mouse_speed_std": 140.0,
        "click_interval_std": 0.5,
        "interval_count": 50.0,
        "cursor_point_count": 30.0,
    }
    feats.update(overrides)
    return feats


def types_of(feats):
    return {hit.alert_type for hit in evaluate_rules(feats)}


def test_normal_window_has_no_rule_hits():
    assert evaluate_rules(human_features()) == []


def test_high_cpm_rule():
    hits = evaluate_rules(human_features(cpm=1500.0))
    assert types_of(human_features(cpm=1500.0)) == {"high_cpm"}
    assert hits[0].severity == "high"


def test_low_entropy_and_rigid_path_rules():
    feats = human_features(shannon_entropy=0.1, cursor_straightness=0.995)
    assert types_of(feats) == {"low_entropy", "rigid_path"}


def test_zero_variance_timing_rule():
    feats = human_features(interval_variance=0.0, interval_cv=0.0)
    assert types_of(feats) == {"zero_variance_timing"}


def test_bursty_intervals_rule():
    # CV 0.02 at 400 CPM: metronomic timing (also near-zero variance).
    feats = human_features(cpm=400.0, interval_mean=0.15, interval_std=0.003,
                           interval_variance=9e-6, interval_cv=0.02)
    assert "bursty_intervals" in types_of(feats)


def test_sparse_windows_do_not_trigger_cursor_or_timing_rules():
    feats = human_features(
        shannon_entropy=0.0, cursor_straightness=1.0, cursor_point_count=2.0,
        interval_variance=0.0, interval_count=2.0,
    )
    assert evaluate_rules(feats) == []


def test_cooldown_suppresses_same_type_within_window():
    clock = FakeClock()
    cooldown = AlertCooldown(cooldown_seconds=10.0, clock=clock)
    assert cooldown.try_acquire("high_cpm") is True
    assert cooldown.is_suppressed("high_cpm") is True
    assert cooldown.try_acquire("high_cpm") is False
    assert cooldown.suppressed_count("high_cpm") == 1
    assert cooldown.total_suppressed == 1


def test_cooldown_is_per_type():
    clock = FakeClock()
    cooldown = AlertCooldown(cooldown_seconds=10.0, clock=clock)
    assert cooldown.try_acquire("high_cpm") is True
    # A different alert type is not affected by high_cpm's cooldown.
    assert cooldown.try_acquire("rigid_path") is True
    assert cooldown.total_suppressed == 0


def test_cooldown_expires_after_window():
    clock = FakeClock()
    cooldown = AlertCooldown(cooldown_seconds=10.0, clock=clock)
    assert cooldown.try_acquire("high_cpm") is True
    clock.advance(9.9)
    assert cooldown.try_acquire("high_cpm") is False
    clock.advance(0.2)  # now past the 10s window
    assert cooldown.is_suppressed("high_cpm") is False
    assert cooldown.try_acquire("high_cpm") is True
    assert cooldown.suppressed_counts == {"high_cpm": 1}

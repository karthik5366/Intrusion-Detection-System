import math

import pytest

from bids.features import (
    FEATURE_COLUMNS,
    cursor_path_straightness,
    extract_feature_vector,
    interval_stats,
    shannon_entropy,
)


def test_entropy_constant_sequence_is_zero():
    assert shannon_entropy([7, 7, 7, 7]) == 0.0


def test_entropy_empty_is_zero():
    assert shannon_entropy([]) == 0.0


def test_entropy_two_equal_symbols_is_one_bit():
    assert shannon_entropy(["a", "b", "a", "b"]) == pytest.approx(1.0)


def test_entropy_four_equal_symbols_is_two_bits():
    assert shannon_entropy([1, 2, 3, 4]) == pytest.approx(2.0)


def test_entropy_skewed_distribution_between_zero_and_max():
    value = shannon_entropy([1, 1, 1, 2])
    assert 0.0 < value < 1.0


def test_straight_line_is_one():
    points = [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert cursor_path_straightness(points) == pytest.approx(1.0)


def test_zigzag_is_less_than_one():
    points = [(0, 0), (1, 1), (2, 0), (3, 1), (4, 0)]
    assert cursor_path_straightness(points) < 1.0
    assert cursor_path_straightness(points) == pytest.approx(4 / (4 * math.sqrt(2)))


def test_straightness_edge_cases_are_zero():
    assert cursor_path_straightness([]) == 0.0
    assert cursor_path_straightness([(5, 5)]) == 0.0
    assert cursor_path_straightness([(5, 5), (5, 5), (5, 5)]) == 0.0


def test_right_angle_path():
    points = [(0, 0), (4, 0), (4, 4)]
    assert cursor_path_straightness(points) == pytest.approx(math.sqrt(32) / 8)


def test_interval_stats_known_values():
    stats = interval_stats([0.1, 0.2, 0.3, 0.4])
    assert stats["count"] == 4.0
    assert stats["mean"] == pytest.approx(0.25)
    assert stats["variance"] == pytest.approx(0.0125)
    assert stats["std"] == pytest.approx(math.sqrt(0.0125))
    assert stats["median"] == pytest.approx(0.25)
    assert stats["min"] == pytest.approx(0.1)
    assert stats["max"] == pytest.approx(0.4)


def test_interval_stats_empty_is_zeros():
    stats = interval_stats([])
    assert stats["count"] == 0.0
    assert stats["mean"] == 0.0
    assert stats["variance"] == 0.0


def test_extract_feature_vector_keys_and_derived_cpm():
    feats = extract_feature_vector(
        key_intervals=[0.25] * 10,
        backspace_count=3,
        modifier_count=2,
        cursor_points=[(0, 0), (4, 0), (4, 4)],
        click_intervals=[0.5, 0.7, 0.6],
        mouse_speeds=[100.0, 120.0, 110.0],
    )
    for col in FEATURE_COLUMNS:
        assert col in feats
    assert feats["cpm"] == pytest.approx(240.0)  # 60 / 0.25
    assert feats["interval_count"] == 10.0
    assert feats["cursor_point_count"] == 3.0
    assert feats["interval_cv"] == 0.0
    assert feats["cursor_straightness"] == pytest.approx(math.sqrt(32) / 8)
    # East then south: two equally frequent direction bins -> 1 bit.
    assert feats["shannon_entropy"] == pytest.approx(1.0)
    assert feats["backspace_count"] == 3.0
    assert feats["modifier_count"] == 2.0


def test_extract_feature_vector_empty_window():
    feats = extract_feature_vector()
    assert feats["cpm"] == 0.0
    assert feats["cursor_straightness"] == 0.0
    assert feats["shannon_entropy"] == 0.0

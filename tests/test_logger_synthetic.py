import pandas as pd
import pytest

from bids.logger import LOG_COLUMNS, load_log, write_log
from bids.synthetic import generate_sample_file, generate_synthetic

FORBIDDEN = {"src_ip", "dst_ip", "src_port", "dst_port", "key", "typed_text"}


def test_no_forbidden_columns_in_schema():
    assert not (set(LOG_COLUMNS) & FORBIDDEN)
    assert "timestamp" in LOG_COLUMNS
    assert "anomaly" in LOG_COLUMNS and "reason" in LOG_COLUMNS


def test_xlsx_round_trip(tmp_path):
    frame = generate_synthetic(n_human=20, n_bot=5, seed=42)
    path = write_log(frame, tmp_path / "log.xlsx")
    loaded = load_log(path)
    assert list(loaded.columns) == LOG_COLUMNS
    assert len(loaded) == 25
    assert int(loaded["anomaly"].sum()) == 5
    pd.testing.assert_frame_equal(
        loaded[["cpm", "cursor_straightness"]].reset_index(drop=True),
        frame[["cpm", "cursor_straightness"]].reset_index(drop=True),
        check_dtype=False,
    )


def test_csv_round_trip(tmp_path):
    frame = generate_synthetic(n_human=10, n_bot=0, seed=2)
    path = write_log(frame, tmp_path / "log.csv")
    loaded = load_log(path)
    assert len(loaded) == 10
    assert int(loaded["anomaly"].astype(bool).sum()) == 0


def test_load_arbitrary_log_missing_optional_columns(tmp_path):
    raw = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 09:00:00", "2026-01-01 09:00:02"],
            "cpm": [210.0, 190.0],
            "cursor_straightness": [0.7, 0.65],
            "src_ip": ["10.0.0.1", "10.0.0.2"],  # must be discarded, never kept
            "notes": ["free text", "more text"],
        }
    )
    src = tmp_path / "arbitrary.csv"
    raw.to_csv(src, index=False)
    loaded = load_log(src)
    assert list(loaded.columns) == LOG_COLUMNS
    assert "src_ip" not in loaded.columns
    assert loaded["anomaly"].tolist() == [False, False]
    assert loaded["reason"].tolist() == ["", ""]
    assert loaded["cpm"].tolist() == [210.0, 190.0]


def test_write_refuses_network_address_columns(tmp_path):
    frame = generate_synthetic(n_human=2, n_bot=0, seed=3)
    frame["src_ip"] = "10.0.0.1"
    with pytest.raises(ValueError):
        write_log(frame, tmp_path / "bad.xlsx")


def test_synthetic_determinism_same_seed():
    a = generate_synthetic(n_human=30, n_bot=10, seed=99)
    b = generate_synthetic(n_human=30, n_bot=10, seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_different_seed_differs():
    a = generate_synthetic(n_human=30, n_bot=10, seed=99)
    b = generate_synthetic(n_human=30, n_bot=10, seed=100)
    assert not a["cpm"].equals(b["cpm"])


def test_generate_sample_file(tmp_path):
    out = generate_sample_file(tmp_path / "sample.xlsx", n_human=10, n_bot=5, seed=42)
    assert out.exists()
    loaded = load_log(out)
    assert len(loaded) == 15
    assert int(loaded["anomaly"].sum()) == 5
    assert not (set(loaded.columns) & FORBIDDEN)

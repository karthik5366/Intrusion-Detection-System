"""Tests for hardening features: non-finite safety, sanitization, collectors,
concurrency, config validation, explainability, CLI, and dashboard lifecycle.
"""

from __future__ import annotations

import json
import math
import threading
import time
import types

import numpy as np
import openpyxl
import pandas as pd
import pytest

from bids.__main__ import main as cli_main
from bids.collectors import KeyboardTimingCollector, MouseMovementCollector
from bids.config import BIDSConfig, ModelConfig, RuleThresholds, load_config
from bids.engine import BehavioralEngine
from bids.features import direction_bins, extract_feature_vector, interval_stats
from bids.logger import LOG_COLUMNS, LogWriter, load_log, sanitize_formula_text, write_log
from bids.model import BehavioralAnomalyDetector
from bids.rules import AlertCooldown, evaluate_rules
from bids.synthetic import generate_one_window, generate_synthetic


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# -- F-01 / F-09: Non-finite and jitter deadzone -----------------------------
def test_interval_stats_filters_nonfinite_and_negative():
    stats = interval_stats([0.2, float("nan"), float("inf"), float("-inf"), -0.5, 0.4])
    assert stats["count"] == 2.0
    assert stats["mean"] == pytest.approx(0.3)
    assert stats["min"] == pytest.approx(0.2)
    assert stats["max"] == pytest.approx(0.4)


def test_direction_bins_deadzone_ignores_subpixel_jitter():
    # Alternating +0.2px/-0.2px jitter stays under default 0.5px deadzone.
    jitter = [(0.0, 0.0), (0.2, 0.1), (0.0, 0.0), (0.1, -0.2), (0.0, 0.0)]
    assert direction_bins(jitter, min_step_px=0.5) == []
    # Without deadzone, those tiny steps produce noisy bins.
    assert len(direction_bins(jitter, min_step_px=0.0)) == 4


def test_extract_feature_vector_sanitizes_bad_inputs():
    feats = extract_feature_vector(
        key_intervals=[0.1, float("nan"), -1.0, float("inf"), 0.3],
        cpm=float("inf"),
        backspace_count=float("nan"),
        modifier_count=-5.0,
        cursor_points=[(0, 0), (float("nan"), 1), (10, 0), (20, 0)],
        click_intervals=[0.5, float("nan"), -0.2],
        mouse_speeds=[100.0, float("inf"), -10.0, 200.0],
    )
    assert all(math.isfinite(v) for v in feats.values())
    assert feats["interval_count"] == 2.0
    assert feats["cursor_point_count"] == 3.0
    assert feats["cpm"] == 0.0
    assert feats["backspace_count"] == 0.0
    assert feats["modifier_count"] == 0.0


def test_rules_flag_nonfinite_instead_of_failing_open():
    hits_nan = evaluate_rules({"cpm": float("nan"), "interval_count": 20.0})
    assert any(h.alert_type == "non_finite_feature" for h in hits_nan)

    hits_inf = evaluate_rules({"cpm": float("inf"), "interval_count": 20.0})
    assert any(h.alert_type == "non_finite_feature" for h in hits_inf)


def test_engine_handles_inf_and_nan_without_crashing():
    engine = BehavioralEngine(clock=FakeClock())
    engine.fit(generate_synthetic(n_human=60, n_bot=0, seed=1))
    alert_inf = engine.process_window({"cpm": float("inf"), "interval_count": 20.0})
    assert alert_inf is not None
    assert alert_inf.severity == "high"
    alert_nan = engine.process_window({"shannon_entropy": float("nan"), "cursor_point_count": 20.0})
    assert alert_nan is None or alert_nan.severity in {"medium", "high"}
    df = engine.log_dataframe()
    assert all(math.isfinite(v) for v in df["cpm"])


# -- F-02 / F-04 / F-10: Logger formula injection, formats, UTC, atomic ------
@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r", "\n"])
def test_formula_injection_sanitized_in_xlsx_and_csv(tmp_path, prefix):
    payload = f"{prefix}CMD('calc')"
    df = generate_synthetic(n_human=1, n_bot=0, seed=1)
    df["reason"] = payload
    original_reason = df["reason"].iloc[0]

    xlsx_path = write_log(df, tmp_path / "safe.xlsx")
    csv_path = write_log(df, tmp_path / "safe.csv")

    # Caller DataFrame must remain unmutated.
    assert df["reason"].iloc[0] == original_reason

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    assert ws is not None
    reason_col = LOG_COLUMNS.index("reason") + 1
    cell = ws.cell(row=2, column=reason_col)
    assert cell.data_type != "f"
    assert cell.data_type == "s"
    assert str(cell.value).startswith("'")
    wb.close()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_text = fh.read()
    assert sanitize_formula_text(payload) in csv_text


def test_logger_rejects_xls_and_unknown_formats(tmp_path):
    df = generate_synthetic(n_human=1, n_bot=0, seed=1)
    with pytest.raises(ValueError, match="only .xlsx and .csv"):
        write_log(df, tmp_path / "legacy.xls")
    with pytest.raises(ValueError, match="only .xlsx and .csv"):
        load_log(tmp_path / "legacy.xls")
    with pytest.raises(ValueError, match="only .xlsx and .csv"):
        write_log(df, tmp_path / "bad.parquet")


def test_logger_max_file_bytes_and_mixed_timezones(tmp_path):
    df = generate_synthetic(n_human=5, n_bot=0, seed=2)
    path = write_log(df, tmp_path / "sized.csv")
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        load_log(path, max_file_bytes=10)

    mixed = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01T09:00:00Z",
                "2026-01-01T14:30:00+05:30",
                "2026-01-01 09:00:04",
            ],
            "cpm": [200.0, 210.0, 220.0],
        }
    )
    mixed_path = tmp_path / "mixed_tz.csv"
    mixed.to_csv(mixed_path, index=False)
    loaded = load_log(mixed_path)
    assert len(loaded) == 3
    assert loaded["timestamp"].notna().all()
    assert loaded["timestamp"].dt.tz is None


def test_log_writer_csv_incremental_append_and_atomic_xlsx(tmp_path):
    csv_path = tmp_path / "stream.csv"
    writer = LogWriter(csv_path)
    base = generate_synthetic(n_human=3, n_bot=0, seed=3).to_dict("records")
    writer.append(base[0])
    writer.flush()
    writer.append(base[1])
    writer.flush()
    writer.append(base[2])
    writer.flush()
    loaded = load_log(csv_path)
    assert len(loaded) == 3

    xlsx_path = tmp_path / "atomic.xlsx"
    xwriter = LogWriter(xlsx_path)
    xwriter.append_many(base)
    xwriter.flush()
    assert len(load_log(xlsx_path)) == 3
    # No leftover temporary files.
    assert not list(tmp_path.glob(".bids_*.tmp"))


def test_log_writer_csv_bounds_memory_without_losing_disk_rows(tmp_path):
    csv_path = tmp_path / "bounded.csv"
    writer = LogWriter(csv_path, max_rows_in_memory=5)
    rows = generate_synthetic(n_human=20, n_bot=0, seed=11).to_dict("records")
    for row in rows:
        writer.append(row)
        writer.flush()
    assert len(writer) <= 5
    loaded = load_log(csv_path)
    assert len(loaded) == 20


# -- F-12: Mocked collectors (privacy, alignment, bounded ring, errors) ------
def test_keyboard_collector_never_stores_chars_or_vk():
    esc_called = []
    col = KeyboardTimingCollector(on_escape=lambda: esc_called.append(True), max_events=5)

    class CharKey:
        def __init__(self, char, vk):
            self.char = char
            self.vk = vk

    class SpecialKey:
        def __init__(self, name):
            self.name = name

    for ch in "SECRET_PASSWORD":
        col.on_press(CharKey(ch, ord(ch)))
    col.on_press(SpecialKey("backspace"))
    col.on_press(SpecialKey("shift"))
    snap = col.snapshot_counts()
    assert "SECRET_PASSWORD" not in str(snap)
    assert snap["backspace_count"] == 1.0
    assert snap["modifier_count"] == 1.0
    # Bounded ring buffer capped at max_events=5.
    assert snap["keypress_count"] == 5.0
    # Escape returns False and triggers callback.
    assert col.on_release(SpecialKey("esc")) is False
    assert esc_called == [True]


def test_mouse_collector_click_does_not_desync_move_speeds():
    col = MouseMovementCollector(max_events=10)
    col.on_move(0, 0)
    time.sleep(0.01)
    col.on_click(999, 999, "left", True)
    col.on_move(10, 0)
    snap = col.snapshot()
    assert len(snap["cursor_points"]) == 2
    assert len(snap["click_positions"]) == 1
    assert len(snap["mouse_speeds"]) == 1


def test_collector_callback_error_captured_safely():
    col = KeyboardTimingCollector()

    def bad_escape():
        raise RuntimeError("boom")

    col._on_escape = bad_escape
    key = types.SimpleNamespace(name="esc")
    col.on_release(key)
    assert col.last_error is not None and "boom" in col.last_error


# -- F-03 / F-14 / F-15: ML explainability, poison resistance, metadata ------
def test_clean_baseline_recall_and_risk_monotonicity():
    det = BehavioralAnomalyDetector(clock=FakeClock())
    det.fit(generate_synthetic(n_human=120, n_bot=0, seed=42))
    eval_df = generate_synthetic(n_human=120, n_bot=30, seed=123)
    preds = det.predict(eval_df)
    y_true = eval_df["anomaly"].to_numpy()
    tp = sum(1 for p, y in zip(preds, y_true, strict=False) if p == -1 and y)
    assert tp / 30 >= 0.90

    rng = np.random.default_rng(7)
    human = generate_one_window(rng, bot=False)
    bot = generate_one_window(rng, bot=True)
    _, h_score, h_risk = det.score_and_predict_one(human)
    _, b_score, b_risk = det.score_and_predict_one(bot)
    assert b_score < h_score
    assert 0.0 <= h_risk < b_risk <= 1.0

    explanations = det.explain_features(bot, top_k=3)
    assert len(explanations) > 0
    assert any("σ" in item for item in explanations)

    meta = det.export_metadata()
    assert meta["is_fitted"] is True
    assert meta["fit_row_count"] == 120
    # Must be strictly JSON-serializable.
    json.dumps(meta)

    # Fast compiled-tree path must match sklearn decision_function to machine precision.
    ref_human = det.decision_function([human])[0]
    ref_bot = det.decision_function([bot])[0]
    assert abs(h_score - ref_human) < 1e-12
    assert abs(b_score - ref_bot) < 1e-12


def test_constant_variance_baseline_columns_safe():
    df = generate_synthetic(n_human=30, n_bot=0, seed=4)
    df["click_interval_std"] = 0.5  # constant column
    det = BehavioralAnomalyDetector(clock=FakeClock())
    det.fit(df)
    meta = det.export_metadata()
    assert "click_interval_std" in meta["constant_columns"]
    row = df.iloc[0].to_dict()
    assert det.predict_one(row) in {-1, 1}
    assert all("click_interval_std" not in e for e in det.explain_features(row, top_k=12))


def test_engine_excludes_anomalous_windows_from_retrain_buffer():
    engine = BehavioralEngine(clock=FakeClock())
    engine.fit(generate_synthetic(n_human=50, n_bot=0, seed=5))
    bot = {
        "cpm": 2000.0, "backspace_count": 0.0, "modifier_count": 0.0,
        "interval_mean": 0.03, "interval_std": 0.0005, "interval_variance": 2.5e-7,
        "interval_cv": 0.016, "cursor_straightness": 0.995, "shannon_entropy": 0.1,
        "mouse_speed_mean": 450.0, "mouse_speed_std": 5.0, "click_interval_std": 0.01,
        "interval_count": 60.0, "cursor_point_count": 40.0,
    }
    for _ in range(15):
        engine.process_window(bot)
    assert engine.model.rows_since_fit == 0
    assert engine.retrain_count == 0


def test_engine_exclude_ml_anomalies_blocks_slow_ml_only_poisoning():
    # Construct a subtle sub-rule-threshold outlier that triggers ML anomaly only.
    train = generate_synthetic(n_human=80, n_bot=0, seed=17)
    probe_cfg = BIDSConfig(exclude_ml_anomalies_from_retrain=False)
    probe = BehavioralEngine(config=probe_cfg, clock=FakeClock())
    probe.fit(train)
    subtle = {
        "cpm": 750.0,  # below 800 rule threshold
        "backspace_count": 0.0,
        "modifier_count": 0.0,
        "interval_mean": 0.08,
        "interval_std": 0.02,
        "interval_variance": 0.0004,  # above 1e-4 rule threshold
        "interval_cv": 0.25,  # above 0.05 rule threshold
        "cursor_straightness": 0.96,  # below 0.98 rule threshold
        "shannon_entropy": 0.95,  # above 0.8 rule threshold
        "mouse_speed_mean": 1200.0,
        "mouse_speed_std": 5.0,
        "click_interval_std": 0.005,
        "interval_count": 20.0,
        "cursor_point_count": 20.0,
    }
    assert evaluate_rules(subtle, probe_cfg.thresholds) == []
    assert probe.model.predict_one(subtle) == -1

    # Default (False) allows ML-only windows into retrain buffer (user drift).
    probe.process_window(subtle)
    assert probe.model.rows_since_fit == 1

    # Opt-in (True) blocks slow ML-only poisoning windows from retrain buffer.
    strict_cfg = BIDSConfig(exclude_ml_anomalies_from_retrain=True)
    strict = BehavioralEngine(config=strict_cfg, clock=FakeClock())
    strict.fit(train)
    for _ in range(10):
        strict.process_window(subtle)
    assert strict.model.rows_since_fit == 0
    assert strict.retrain_count == 0


def test_co_firing_rules_not_hidden_by_first_hit_cooldown():
    clock = FakeClock()
    engine = BehavioralEngine(clock=clock)
    engine.fit(generate_synthetic(n_human=60, n_bot=0, seed=1))
    first = {
        "cpm": 1500.0, "cursor_straightness": 0.7, "shannon_entropy": 2.0,
        "interval_mean": 0.04, "interval_std": 0.01, "interval_variance": 0.0001,
        "interval_cv": 0.25, "interval_count": 30.0, "cursor_point_count": 30.0,
    }
    second = {
        "cpm": 1500.0, "cursor_straightness": 0.995, "shannon_entropy": 0.05,
        "interval_mean": 0.04, "interval_std": 0.01, "interval_variance": 0.0001,
        "interval_cv": 0.25, "interval_count": 30.0, "cursor_point_count": 30.0,
    }
    a1 = engine.process_window(first)
    a2 = engine.process_window(second)
    assert a1 is not None and a1.alert_type == "high_cpm"
    # high_cpm is cooled down, but rigid_path/low_entropy must still emit!
    assert a2 is not None
    assert a2.alert_type in {"rigid_path", "low_entropy"}


# -- F-06 / F-07: Sliding window cap, cooldown pruning, concurrency ----------
def test_model_max_train_samples_sliding_window():
    cfg = ModelConfig(max_train_samples=40, retrain_growth_fraction=0.25)
    det = BehavioralAnomalyDetector(config=cfg, clock=FakeClock())
    det.fit(generate_synthetic(n_human=35, n_bot=0, seed=1))
    det.add_samples(generate_synthetic(n_human=30, n_bot=0, seed=2))
    assert det.fit_row_count <= 40
    assert det._train_X is not None and len(det._train_X) <= 40


def test_cooldown_validation_and_pruning():
    with pytest.raises(ValueError):
        AlertCooldown(cooldown_seconds=-1.0)
    clock = FakeClock()
    cd = AlertCooldown(cooldown_seconds=5.0, clock=clock)
    assert cd.try_acquire("a") is True
    clock.advance(10.0)
    assert cd.try_acquire("b") is True
    assert "a" not in cd._last_alert_at


def test_engine_multithreaded_stress():
    engine = BehavioralEngine(clock=FakeClock())
    engine.fit(generate_synthetic(n_human=60, n_bot=0, seed=42))
    errors: list[Exception] = []

    def worker(seed: int) -> None:
        try:
            rng = np.random.default_rng(seed)
            for _ in range(25):
                win = generate_one_window(rng, bot=(rng.random() < 0.2))
                engine.process_window(win)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []
    assert engine.get_summary()["samples_processed"] == 100


# -- F-08 / F-11: Config validation & CLI ------------------------------------
def test_config_retrain_interval_wired_and_validation(tmp_path):
    cfg = BIDSConfig(retrain_interval_seconds=120.0)
    assert cfg.model.retrain_interval_seconds == 120.0
    assert cfg.effective_retrain_interval_seconds == 120.0

    with pytest.raises(ValueError):
        RuleThresholds(straightness_threshold=1.5)
    with pytest.raises(ValueError):
        ModelConfig(contamination=0.8)
    with pytest.raises(ValueError, match="exclude_anomalous_from_retrain"):
        BIDSConfig(exclude_anomalous_from_retrain="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exclude_ml_anomalies_from_retrain"):
        BIDSConfig(exclude_ml_anomalies_from_retrain=1)  # type: ignore[arg-type]

    cfg_file = tmp_path / "bids.json"
    cfg_file.write_text(json.dumps({"cooldown_seconds": 3.0, "retrain_interval_seconds": 90.0}))
    loaded = load_config(cfg_file)
    assert loaded.cooldown_seconds == 3.0
    assert loaded.model.retrain_interval_seconds == 90.0


def test_cli_headless_json_analyze_and_conflicts(tmp_path, capsys):
    assert cli_main(["--headless-demo", "--json", "--windows", "15", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["samples_processed"] == 15

    sample = tmp_path / "s.xlsx"
    assert cli_main(["--generate-sample", str(sample)]) == 0
    report = tmp_path / "report.json"
    assert cli_main(["--analyze", str(sample), "--out", str(report), "--json"]) == 0
    assert report.exists()
    rep_data = json.loads(report.read_text(encoding="utf-8"))
    assert rep_data["rows_loaded"] == 150

    with pytest.raises(SystemExit):
        cli_main(["--demo", "--live"])

    with pytest.raises(SystemExit):
        cli_main(["--version"])

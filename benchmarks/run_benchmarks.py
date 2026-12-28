"""Local-only reproducible benchmarks for Behavioral Intrusion Detection System.

Run with:
    python benchmarks/run_benchmarks.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from bids.engine import BehavioralEngine
from bids.logger import LogWriter
from bids.model import BehavioralAnomalyDetector
from bids.synthetic import generate_one_window, generate_synthetic


def main() -> None:
    train_clean = generate_synthetic(n_human=120, n_bot=0, seed=42)
    train_poisoned = generate_synthetic(n_human=120, n_bot=30, seed=42)

    # 1. Single-row prediction latency (x200)
    det = BehavioralAnomalyDetector()
    det.fit(train_clean)
    rng = np.random.default_rng(7)
    win = generate_one_window(rng, bot=False)
    t0 = time.perf_counter()
    for _ in range(200):
        det.predict_one(win)
    t1 = time.perf_counter()
    print(f"predict_one avg (x200): {(t1 - t0) / 200 * 1000:.3f} ms/call")

    # 2. Full engine throughput (x1000 mixed windows)
    eng = BehavioralEngine()
    eng.fit(train_clean)
    rng = np.random.default_rng(99)
    windows = [generate_one_window(rng, bot=(rng.random() < 0.25)) for _ in range(1000)]
    t0 = time.perf_counter()
    for w in windows:
        eng.process_window(w)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    train_len = len(eng.model._train_X) if eng.model._train_X is not None else 0
    print(
        f"process_window x1000: {elapsed:.3f} s ({1000 / elapsed:.1f} win/s), "
        f"final _train_X={train_len}"
    )

    # 3. LogWriter 100-row incremental flush (xlsx & csv)
    with tempfile.TemporaryDirectory() as td:
        w_xlsx = LogWriter(Path(td) / "inc.xlsx")
        t0 = time.perf_counter()
        for w in windows[:100]:
            w_xlsx.append(w)
            w_xlsx.flush()
        t1 = time.perf_counter()
        print(
            f"LogWriter xlsx 100 incremental flushes: {(t1 - t0) * 1000:.1f} ms "
            f"({(t1 - t0) * 10:.2f} ms/row)"
        )

        w_xlsx_batched = LogWriter(Path(td) / "batched.xlsx")
        t0 = time.perf_counter()
        w_xlsx_batched.append_many(windows[:100])
        w_xlsx_batched.flush()
        t1 = time.perf_counter()
        print(
            f"LogWriter xlsx 100 batched single flush: {(t1 - t0) * 1000:.1f} ms "
            f"({(t1 - t0) * 10:.2f} ms/row)"
        )

        w_csv = LogWriter(Path(td) / "inc.csv")
        t0 = time.perf_counter()
        for w in windows[:100]:
            w_csv.append(w)
            w_csv.flush()
        t1 = time.perf_counter()
        print(
            f"LogWriter csv 100 incremental flushes: {(t1 - t0) * 1000:.1f} ms "
            f"({(t1 - t0) * 10:.2f} ms/row)"
        )

    # 4. Mixed synthetic eval ML recall (120 human + 30 bot)
    eval_df = generate_synthetic(n_human=120, n_bot=30, seed=123)
    y_true = eval_df["anomaly"].to_numpy()

    det_poisoned = BehavioralAnomalyDetector()
    det_poisoned.fit(train_poisoned)
    preds_pois = det_poisoned.predict(eval_df)
    tp_p = sum(1 for p, y in zip(preds_pois, y_true, strict=False) if p == -1 and y)
    fp_p = sum(1 for p, y in zip(preds_pois, y_true, strict=False) if p == -1 and not y)

    preds_clean = det.predict(eval_df)
    tp_c = sum(1 for p, y in zip(preds_clean, y_true, strict=False) if p == -1 and y)
    fp_c = sum(1 for p, y in zip(preds_clean, y_true, strict=False) if p == -1 and not y)

    print(f"ML recall (poisoned baseline 120h+30b): {tp_p}/30 ({tp_p / 30 * 100:.1f}%), FP={fp_p}/120")
    print(f"ML recall (clean baseline 120h):        {tp_c}/30 ({tp_c / 30 * 100:.1f}%), FP={fp_c}/120")


if __name__ == "__main__":
    main()

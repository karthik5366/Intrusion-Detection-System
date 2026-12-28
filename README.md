# Behavioral Intrusion Detection System (BIDS)

A clean, modular, **100% defensive and local-only** behavioural intrusion
detection system. It judges short windows of human–computer interaction —
typing *timing* and cursor *movement* statistics — with deterministic
rules plus an Isolation Forest, and surfaces alerts in a Tkinter dashboard
and local Excel/CSV logs.

There is no networking anywhere in this project, no remote telemetry, and
no capability to inject input. It only *observes* (in opt-in live mode) or
*simulates* (in demo mode) and *classifies*.

![Synthetic Demo Analysis Overview](docs/images/synthetic-analysis-overview.png)

## Privacy & Security by Design

- **No typed content is ever recorded.** The keyboard collector keeps only
  inter-key intervals, presses-per-minute, backspace counts, modifier
  counts, and interval variance. It never reads `.char` or virtual-key codes.
- **No network identifiers.** The log schema is allowlist-enforced with no
  address/port columns — only behavioural features, the verdict (`anomaly`),
  `reason`, `severity`, and `source` (`rule` / `ml` / `both`).
- **Formula-injection defense & atomic writes.** String values starting with
  `=`, `+`, `-`, `@`, `\t`, `\r`, or `\n` are neutralized on disk (`'` prefix for
  CSV; explicit text cell `data_type='s'` and `@` number format for `.xlsx`).
  Writes use a same-directory temp file + `os.replace()`.
- **Strict format & size guards.** Only `.xlsx` and `.csv` are accepted
  (`.xls` is rejected with a clear `ValueError`), with a default 50 MiB size
  guard on `load_log()` and UTC timestamp normalization for mixed-timezone CSVs.
- **Zero unsafe deserialization.** No `pickle` / `joblib` / `marshal` / `yaml`;
  `BehavioralAnomalyDetector.export_metadata()` outputs plain JSON-safe stats.
- **Live mode is strictly opt-in** and needs the optional `pynput` extra.
  Without it, the collector reports a clear error and the synthetic demo
  still works. Pressing **ESC** stops a live listener cleanly on the UI thread.
- **Stricter AST safety gate** (`tests/test_no_banned_imports.py`) scans every
  module in `bids/` and verifies via negative tests that networking, input
  injection (`pynput.*.Controller`), screen capture, `os.system`/`popen`/
  `spawn*`/`exec*`, `read_pickle`, `allow_pickle=True`, unsafe deserialization,
  and dynamic execution are rejected. `importlib.import_module` is permitted
  only for constant `"pynput.*"` string arguments.

## Architecture

```
  raw timing/movement window          synthetic windows (demo/tests)
            │                                   │
            ▼                                   ▼
  bids/collectors.py  (opt-in,       bids/synthetic.py
   bounded deque ring buffers)          (deterministic, clipped)
            │                                   │
            └──────────────┬────────────────────┘
                           ▼
                  bids/features.py
        finite guards · deadzone entropy · intervals · straightness
                           │
                           ▼
                  bids/engine.py  (RLock, bounded deques, poison-resistant)
                    │              │            │
              bids/rules.py   bids/model.py     │
           (non-finite safe, (fast compiled     │
            co-firing rules,  tree scoring,     │
            thread-safe       risk score 0-1,   │
            cooldown+pruning) ±σ explainability,│
                              sliding window)   │
                    └──────┬───────┘            │
                           ▼                    ▼
              structured Alerts        bids/logger.py
                           │            (.xlsx / .csv, atomic, safe)
                           ▼
                  bids/dashboard.py
        Live Alerts tab ───── Historical Analysis tab (Matplotlib charts)
```

Worker threads communicate with the dashboard only through a bounded
`queue.Queue(maxsize=256)` (tracking dropped events) drained by
`root.after()` on the UI thread — widgets are never mutated from a worker.

## Detection Features & Explainability

| Feature | Meaning | Bot-like signal |
| --- | --- | --- |
| `cpm` | keypresses per minute | implausibly high rate |
| `interval_variance` / `interval_cv` | spread of key intervals | machine-constant (“metronomic”) timing |
| `backspace_count`, `modifier_count` | correction / modifier usage | near-zero in automated windows |
| `cursor_straightness` | displacement ÷ path length | rigid straight lines (≈ 1.0) |
| `shannon_entropy` | entropy of cursor direction bins (`min_step_px=0.5` deadzone) | near-zero on rigid paths |
| `mouse_speed_std`, `click_interval_std` | movement/click timing spread | unnaturally constant |

Each emitted `Alert` includes:
- `ml_score`: raw `IsolationForest.decision_function` score (lower = more anomalous)
- `risk_score`: normalized monotonic risk score in `[0.0, 1.0]`
- `contributing_features`: top `±σ` z-score deviations against the clean baseline (e.g., `cpm (+11.2σ), cursor_straightness (+4.8σ)`)

Initial baselines train on **clean human windows (`n_bot=0`)**, and
rule-flagged anomalies are excluded from the retraining buffer by default
(`exclude_anomalous_from_retrain=True`) to prevent baseline poisoning.
An optional `exclude_ml_anomalies_from_retrain` flag defaults to `False`
as a deliberate **drift-vs-poisoning tradeoff**: leaving it `False` allows
the baseline to adapt to legitimate gradual user drift (e.g., faster typing
or a new mouse), while setting it to `True` blocks slow ML-only poisoning
attacks at the cost of potentially freezing out genuine habit shifts.

## Benchmarks (Python 3.14.10, idle-CPU synthetic suite)

Independently reproduced side-by-side against a detached `main` (`0ca74cd`) worktree on AMD Ryzen 5 5600H / 15.3 GB RAM / Windows 11 Pro using the same `.venv` interpreter (`benchmarks/run_benchmarks.py` covers the 120-row clean `predict_one` and `seed=123` eval; extra 150-row mixed and `seed=42/2026` rows were measured with the same harness):

| Benchmark | `main` (`0ca74cd`) | `upgrade` (`e30e4e5`) | Same-Mode Comparison |
| --- | --- | --- | --- |
| `model.predict_one` ×200 (150-row mixed fit) | `11.566 ms/call` | **`0.119 ms/call`** | **97.2× faster** (exact to `<1e-12`) |
| `model.predict_one` ×200 (120-row clean fit) | `12.803 ms/call` | **`0.107 ms/call`** | **119.7× faster** |
| `engine.process_window` ×1000 | `16.651 s` (`60.1 win/s`), `_train_X=1078` | **`2.113 s` (`473.3 win/s`)**, `_train_X=748` | **7.88× faster**, `-330` rows |
| `LogWriter` `.xlsx` 100 rows (incremental flush) | `6,148.3 ms` (`61.48 ms/row`) | **`4,832.9 ms` (`48.33 ms/row`)** | **1.27× faster** |
| `LogWriter` `.xlsx` 100 rows (batched single flush) | `113.9 ms` (`1.14 ms/row`) | **`50.4 ms` (`0.50 ms/row`)** | **2.26× faster** (`95.9×` vs incremental) |
| `LogWriter` `.csv` 100 rows (incremental flush) | `1,758.6 ms` (`17.59 ms/row`) | **`800.9 ms` (`8.01 ms/row`)** | **2.20× faster** |
| Synthetic ML recall (120 human + 30 bot, seeds `42/123/2026`) | Mixed-fit: `4–5/30` (`13.3–16.7%`, `FP 3–4/120`)<br>Clean-fit: `30/30` (`100.0%`, `FP 6–9/120`) | Mixed-fit: `4–5/30` (`13.3–16.7%`, `FP 3–4/120`)<br>Clean-fit: `30/30` (`100.0%`, `FP 6–9/120`) | Recall gain comes from **clean-baseline training hygiene**, not an Isolation Forest change |

*Notes: Remaining time in `process_window ×1000` is dominated by periodic `IsolationForest.fit` retraining inside the loop, and timings vary with CPU load (earlier loaded run: `9.074 s` / `0.074 ms`). Synthetic ML recall uses separable generated distributions and does **not** represent real-world human/bot detection accuracy.*

## Setup

Requires Python 3.11+ (CI tests 3.12 and 3.14).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ".[dev]"        # pytest, pytest-cov, ruff, mypy
# optional, only for --live timing-only monitoring:
pip install -e ".[live]"
```

## Usage

```powershell
python -m bids                                        # synthetic demo dashboard (default)
python -m bids --demo                                 # same, explicitly
python -m bids --live                                 # opt-in local timing-only monitoring
python -m bids --history samples\synthetic_demo.xlsx  # open Historical Analysis tab
python -m bids --headless-demo --json                 # GUI-free smoke test (CI)
python -m bids --analyze samples\synthetic_demo.xlsx --out report.json --json
python -m bids --generate-sample samples\synthetic_demo.xlsx --seed 42
python -m bids --config path\to\bids.json --headless-demo
python -m bids --version
```

- **Live Alerts tab** — severity, normalized risk score, type, source, reason, and top `±σ` contributing features; running counts including dropped UI events and retrains; Start Demo / Start Live / Stop; Export Log (`.xlsx`/`.csv`).
- **Historical Analysis tab** — load any `.xlsx`/`.csv` log, filter by All / Last 5m / 15m / 1h / 24h, and view the anomaly timeline, cursor straightness & Shannon entropy trends, and alert counts by reason.

## Verification

```powershell
ruff check bids tests benchmarks
mypy bids --ignore-missing-imports
pytest --cov=bids --cov-report=term-missing -v
python -m bids --headless-demo --json
```

## Troubleshooting

- **`pynput` unavailable in `--live` mode:** Install the optional extra (`pip install -e ".[live]"`) or use `--demo` / `--headless-demo`.
- **`.xls` file rejected:** Convert legacy `.xls` files to `.xlsx` or `.csv`; only safe `openpyxl` (`.xlsx`) and CSV formats are supported.
- **File exceeds size guard:** Raise `max_log_file_bytes` in your JSON `--config` file if analyzing a verified local log larger than 50 MiB.

## Project Structure

```
bids/        config · features · rules · model · logger · collectors
             synthetic · engine · dashboard · __main__ (CLI)
tests/       pytest suite (125 tests including negative AST safety checks)
benchmarks/  run_benchmarks.py — reproducible local-only benchmark script
docs/images/ synthetic-analysis-overview.png — generated from synthetic demo
samples/     synthetic_demo.xlsx — 100% fake, generated data
.github/     CI: Python 3.12 & 3.14, ruff, mypy, pytest --cov, headless JSON
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Karthik Polisetti.

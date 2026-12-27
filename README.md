# Behavioral Intrusion Detection System (BIDS)

A clean, modular, **100% defensive and local-only** behavioural intrusion
detection system. It judges short windows of human–computer interaction —
typing *timing* and cursor *movement* statistics — with deterministic
rules plus an Isolation Forest, and surfaces alerts in a Tkinter dashboard
and local Excel/CSV logs.

There is no networking anywhere in this project, no remote telemetry, and
no capability to inject input. It only *observes* (in opt-in live mode) or
*simulates* (in demo mode) and *classifies*.

## Privacy by design

- **No typed content is ever recorded.** The keyboard collector keeps only
  inter-key intervals, presses-per-minute, backspace counts, modifier
  counts, and interval variance. It never stores characters or strings.
- **No network identifiers.** The log schema has no address/port columns —
  only behavioural features, the verdict (`anomaly`), `reason`,
  `severity`, and `source` (`rule` / `ml` / `both`).
- **Local-only logs.** Excel/CSV files are read and written on disk with
  safe parsers; loading a log never executes anything stored in it.
- **Live mode is strictly opt-in** and needs the optional `pynput` extra.
  Without it, the collector reports a clear error and the synthetic demo
  still works. Pressing **ESC** stops a live listener.
- A test (`tests/test_no_banned_imports.py`) AST-scans every module in
  `bids/` and fails if any networking, injection, capture, persistence, or
  dynamic-code-execution capability appears.

## Architecture

```
  raw timing/movement window          synthetic windows (demo/tests)
            │                                   │
            ▼                                   ▼
  bids/collectors.py  (opt-in)      bids/synthetic.py
            │                                   │
            └──────────────┬────────────────────┘
                           ▼
                  bids/features.py
        intervals · CPM · straightness · Shannon entropy · variances
                           │
                           ▼
                  bids/engine.py ───────────────┐
                    │              │            │
              bids/rules.py   bids/model.py     │
           (deterministic   (StandardScaler +   │
              thresholds +   IsolationForest,   │
               cooldown)      auto-retrain)     │
                    └──────┬───────┘            │
                           ▼                    ▼
              structured Alerts        bids/logger.py
                           │            (.xlsx / .csv, strict schema)
                           ▼
                  bids/dashboard.py
        Live Alerts tab ───── Historical Analysis tab (Matplotlib charts)
```

Worker threads communicate with the dashboard only through a
`queue.Queue` drained by `root.after()` on the UI thread — widgets are
never mutated from a worker.

## Detection features

| Feature | Meaning | Bot-like signal |
| --- | --- | --- |
| `cpm` | keypresses per minute | implausibly high rate |
| `interval_variance` / `interval_cv` | spread of key intervals | machine-constant (“metronomic”) timing |
| `backspace_count`, `modifier_count` | correction / modifier usage | near-zero in automated windows |
| `cursor_straightness` | displacement ÷ path length | rigid straight lines (≈ 1.0) |
| `shannon_entropy` | entropy of cursor direction bins | near-zero on rigid paths |
| `mouse_speed_std`, `click_interval_std` | movement/click timing spread | unnaturally constant |

Rules (thresholds in `bids/config.py`): high CPM, low cursor entropy,
rigid straight path, zero-variance timing, and bursty/metronomic
intervals — each guarded by minimum sample counts so idle windows never
alert. The ML side is a `StandardScaler` + `IsolationForest`
(`contamination=0.05`, `random_state=42`; prediction `-1` means anomaly)
that refits every 300 seconds when new data has arrived, or sooner after
+20% growth in buffered rows. A per-alert-type cooldown (default 10 s)
suppresses duplicate alerts and counts them.

## Setup

Requires Python 3.11+ (CI uses 3.12).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ".[dev]"        # also installs pytest
# optional, only for --live timing-only monitoring:
pip install -e ".[live]"
```

On macOS/Linux use `python3 -m venv .venv`, `source .venv/bin/activate`,
and `.venv/bin/...` paths instead.

## Usage

```powershell
python -m bids                                  # synthetic demo dashboard (default)
python -m bids --demo                           # same, explicitly
python -m bids --live                           # opt-in local timing-only monitoring
python -m bids --history samples\synthetic_demo.xlsx
python -m bids --headless-demo                  # GUI-free pipeline smoke test (CI)
python -m bids --generate-sample samples\synthetic_demo.xlsx
```

- **Live Alerts tab** — severity, type, reason, and source (`rule`/`ml`/
  `both`) per alert; running counts of processed windows, emitted and
  suppressed-duplicate alerts, and retrains; Start Demo / Start Live /
  Stop controls; Export Log to `.xlsx` or `.csv`.
- **Historical Analysis tab** — load any `.xlsx`/`.csv` log, filter by
  All / Last 5m / 15m / 1h / 24h, and view the anomaly timeline, cursor
  straightness & Shannon entropy trends, and alert counts by reason.
  Missing optional verdict columns in a log are handled gracefully.

`--headless-demo` trains on synthetic data, streams fresh synthetic
windows through rules + ML + cooldown, writes a temporary log, and prints
a metrics summary — no display required.

## Tests

```powershell
pytest -v
python -m bids --headless-demo
```

The suite covers feature math (entropy, straightness, interval stats),
rule triggers and cooldown expiry under a fake clock, IsolationForest
semantics including the safe unfitted fallback and both retrain triggers,
log round-trips and schema guarantees, synthetic-data determinism, the
end-to-end engine, and the zero-banned-imports AST scan.

## Project structure

```
bids/        config · features · rules · model · logger · collectors
             synthetic · engine · dashboard · __main__ (CLI)
tests/       pytest suite mirroring the requirements above
samples/     synthetic_demo.xlsx — 100% fake, generated data
.github/     CI: Python 3.12, pytest, headless demo
```

`samples/synthetic_demo.xlsx` contains only generated numbers — no real
captures of any kind. Regenerate it any time with `--generate-sample`.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Karthik Polisetti.

"""Strict local log schema: Excel (.xlsx) and CSV read/write.

The schema is timing/behaviour features plus the detector verdict only.
There are no network-address columns and no typed-content columns, and
loading never executes anything stored in a file: spreadsheets are read
with the openpyxl engine and CSVs with the standard parser. Arbitrary
third-party logs missing the optional ``anomaly``/``reason`` columns (or
carrying irrelevant columns) load cleanly with documented defaults.

Security & durability guarantees:
- Formula-injection defense: string values beginning with ``=``, ``+``,
  ``-``, ``@``, ``\\t``, ``\\r``, or ``\\n`` are neutralized on disk (prefixed
  with ``'`` for CSV, and stored as explicit text cells ``data_type='s'``
  with a leading ``'`` for Excel) without mutating caller DataFrames.
- Atomic writes: outputs are written to a temporary file in the same
  directory and swapped in via ``os.replace()``.
- Format allowlist: strictly ``.xlsx`` and ``.csv`` (``.xls`` is rejected
  with a clear ``ValueError``).
- Optional maximum file size guard on ``load_log()``.
- UTC timestamp normalization so mixed-timezone CSVs never crash.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

import openpyxl
import pandas as pd

from bids.features import FEATURE_COLUMNS

OPTIONAL_COLUMNS = ["anomaly", "reason", "severity", "source"]

LOG_COLUMNS: list[str] = (
    ["timestamp"]
    + list(FEATURE_COLUMNS)
    + ["interval_count", "cursor_point_count"]
    + list(OPTIONAL_COLUMNS)
)

SUPPORTED_SUFFIXES = frozenset({".xlsx", ".csv"})
DEFAULT_MAX_LOG_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_ROWS_IN_MEMORY = 5000
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")
_TEXT_COLUMNS = ("reason", "severity", "source")

# Anything outside LOG_COLUMNS (including network-address columns that a
# foreign log might carry) is dropped on load and refused on write: the
# schema is enforced by allowlist, not by denylist.


def sanitize_formula_text(value: str) -> str:
    """Neutralize spreadsheet formula injection without altering safe text."""
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def _validate_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported log format {path.suffix!r}; only .xlsx and .csv are supported."
        )
    return suffix


def _reject_extra_columns(frame: pd.DataFrame) -> None:
    extra = set(frame.columns) - set(LOG_COLUMNS)
    if extra:
        raise ValueError(
            f"Refusing to write columns outside the strict log schema: {sorted(extra)}"
        )


def _normalise_timestamps(series: pd.Series) -> pd.Series:
    try:
        parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    except ValueError:
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(None)


def _normalise(frame: pd.DataFrame, *, for_write: bool = False) -> pd.DataFrame:
    if for_write:
        _reject_extra_columns(frame)
    df = frame.copy()
    # Drop anything outside the strict schema (including forbidden columns).
    df = df[[c for c in df.columns if c in LOG_COLUMNS]]
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp.now(tz="UTC").tz_convert(None)
    df["timestamp"] = _normalise_timestamps(df["timestamp"])
    for col in FEATURE_COLUMNS + ["interval_count", "cursor_point_count"]:
        if col not in df.columns:
            df[col] = 0.0
        numeric = pd.to_numeric(df[col], errors="coerce")
        numeric = numeric.replace([float("inf"), float("-inf")], float("nan"))
        df[col] = numeric.fillna(0.0)
    if "anomaly" not in df.columns:
        df["anomaly"] = False
    df["anomaly"] = df["anomaly"].fillna(False).astype(bool)
    for col in _TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].apply(lambda v: "" if pd.isna(v) else str(v))
    return df[LOG_COLUMNS].reset_index(drop=True)


def _atomic_write_csv(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    safe = df.copy()
    for col in _TEXT_COLUMNS:
        safe[col] = safe[col].apply(lambda v: sanitize_formula_text(str(v)))
    fd, tmp_name = tempfile.mkstemp(prefix=".bids_", suffix=".csv.tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            safe.to_csv(fh, index=False, quoting=csv.QUOTE_MINIMAL)
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_xlsx(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "behavioral_log"

    # Header row
    for col_idx, col_name in enumerate(LOG_COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.data_type = "s"

    text_col_set = set(_TEXT_COLUMNS)
    # Write row-by-row with explicit text typing for string columns so
    # spreadsheet applications never evaluate formulas on open.
    for row_idx, row_vals in enumerate(df.itertuples(index=False, name=None), start=2):
        for col_idx, (col_name, val) in enumerate(zip(LOG_COLUMNS, row_vals, strict=False), start=1):
            if col_name in text_col_set:
                text = sanitize_formula_text("" if pd.isna(val) else str(val))
                cell = ws.cell(row=row_idx, column=col_idx, value=text)
                cell.data_type = "s"
                cell.number_format = "@"
            elif col_name == "timestamp":
                if pd.isna(val):
                    ws.cell(row=row_idx, column=col_idx, value=None)
                else:
                    py_dt = val.to_pydatetime() if hasattr(val, "to_pydatetime") else val
                    ws.cell(row=row_idx, column=col_idx, value=py_dt)
            elif col_name == "anomaly":
                ws.cell(row=row_idx, column=col_idx, value=bool(val))
            else:
                ws.cell(row=row_idx, column=col_idx, value=float(val))

    fd, tmp_name = tempfile.mkstemp(prefix=".bids_", suffix=".xlsx.tmp", dir=str(out.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        wb.save(tmp_path)
        wb.close()
        os.replace(tmp_path, out)
    except Exception:
        wb.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_log(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write ``df`` to ``path`` as .xlsx or .csv per its suffix."""
    out = Path(path)
    suffix = _validate_suffix(out)
    normalised = _normalise(df, for_write=True)
    if suffix == ".csv":
        _atomic_write_csv(normalised, out)
    else:
        _atomic_write_xlsx(normalised, out)
    return out


def load_log(
    path: str | Path,
    *,
    max_file_bytes: int | None = DEFAULT_MAX_LOG_FILE_BYTES,
) -> pd.DataFrame:
    """Load a .xlsx/.csv behavioural log into the strict schema.

    Missing optional columns are filled with defaults (anomaly=False,
    empty strings) so historical charts can plot arbitrary exports.
    Columns outside the schema are discarded.
    """
    src = Path(path)
    suffix = _validate_suffix(src)
    if not src.exists():
        raise FileNotFoundError(f"Log file not found: {src}")
    if max_file_bytes is not None:
        size = src.stat().st_size
        if size > max_file_bytes:
            raise ValueError(
                f"Log file {src} exceeds maximum allowed size "
                f"({size} bytes > {max_file_bytes} bytes)."
            )
    raw = pd.read_csv(src) if suffix == ".csv" else pd.read_excel(src, engine="openpyxl")
    return _normalise(raw)


class LogWriter:
    """Buffered log writer supporting CSV append mode and atomic .xlsx flush.

    For ``.csv`` destinations, already-flushed rows are trimmed to
    ``max_rows_in_memory`` so incremental streaming keeps RAM bounded even
    across long-running sessions (all rows remain persisted on disk).

    For ``.xlsx`` destinations, ``openpyxl`` rewrites the full workbook on
    every flush, so in-memory rows must be retained until flushed; use
    ``.csv`` for unbounded streaming or batched ``.xlsx`` flushes.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        auto_flush_every: int = 0,
        max_rows_in_memory: int = DEFAULT_MAX_ROWS_IN_MEMORY,
    ) -> None:
        if not isinstance(max_rows_in_memory, int) or isinstance(max_rows_in_memory, bool) or max_rows_in_memory <= 0:
            raise ValueError(
                f"max_rows_in_memory must be a positive int, got {max_rows_in_memory!r}."
            )
        self.path = Path(path)
        self._suffix = _validate_suffix(self.path)
        self._auto_flush_every = max(0, int(auto_flush_every))
        self._max_rows_in_memory = max_rows_in_memory
        self._rows: list[dict] = []
        self._pending_count = 0
        self._csv_header_written = False

    def append(self, row: dict) -> None:
        self._rows.append(dict(row))
        self._pending_count += 1
        auto_due = self._auto_flush_every > 0 and self._pending_count >= self._auto_flush_every
        csv_cap_due = (
            self._suffix == ".csv"
            and len(self._rows) > self._max_rows_in_memory
            and self._pending_count >= self._max_rows_in_memory
        )
        if auto_due or csv_cap_due:
            self.flush()

    def append_many(self, rows) -> None:
        if isinstance(rows, pd.DataFrame):
            records = rows.to_dict("records")
        else:
            records = [dict(row) for row in rows]
        self._rows.extend(records)
        self._pending_count += len(records)
        auto_due = self._auto_flush_every > 0 and self._pending_count >= self._auto_flush_every
        csv_cap_due = self._suffix == ".csv" and self._pending_count >= self._max_rows_in_memory
        if auto_due or csv_cap_due:
            self.flush()

    @property
    def rows(self) -> list[dict]:
        return list(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def to_dataframe(self) -> pd.DataFrame:
        return (
            _normalise(pd.DataFrame(self._rows))
            if self._rows
            else _normalise(pd.DataFrame(columns=LOG_COLUMNS))
        )

    def _trim_csv_memory(self) -> None:
        if len(self._rows) > self._max_rows_in_memory:
            self._rows = self._rows[-self._max_rows_in_memory :]

    def _flush_csv_incremental(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # First flush or file removed externally: write atomically in full.
        if not self._csv_header_written or not self.path.exists():
            df = self.to_dataframe()
            _atomic_write_csv(df, self.path)
            self._csv_header_written = True
            self._pending_count = 0
            self._trim_csv_memory()
            return self.path
        if self._pending_count <= 0:
            self._trim_csv_memory()
            return self.path
        pending = self._rows[-self._pending_count :]
        chunk = _normalise(pd.DataFrame(pending), for_write=True)
        for col in _TEXT_COLUMNS:
            chunk[col] = chunk[col].apply(lambda v: sanitize_formula_text(str(v)))
        with self.path.open("a", encoding="utf-8", newline="") as fh:
            chunk.to_csv(fh, header=False, index=False, quoting=csv.QUOTE_MINIMAL)
        self._pending_count = 0
        self._trim_csv_memory()
        return self.path

    def flush(self) -> Path:
        """Persist accumulated rows to disk."""
        if self._suffix == ".csv":
            return self._flush_csv_incremental()
        return write_log(self.to_dataframe(), self.path)

    def close(self) -> Path:
        return self.flush()

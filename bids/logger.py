"""Strict local log schema: Excel (.xlsx) and CSV read/write.

The schema is timing/behaviour features plus the detector verdict only.
There are no network-address columns and no typed-content columns, and
loading never executes anything stored in a file: spreadsheets are read
with the openpyxl engine and CSVs with the standard parser. Arbitrary
third-party logs missing the optional ``anomaly``/``reason`` columns (or
carrying irrelevant columns) load cleanly with documented defaults.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bids.features import FEATURE_COLUMNS

OPTIONAL_COLUMNS = ["anomaly", "reason", "severity", "source"]

LOG_COLUMNS: list[str] = (
    ["timestamp"]
    + list(FEATURE_COLUMNS)
    + ["interval_count", "cursor_point_count"]
    + list(OPTIONAL_COLUMNS)
)

# Anything outside LOG_COLUMNS (including network-address columns that a
# foreign log might carry) is dropped on load and refused on write: the
# schema is enforced by allowlist, not by denylist.


def _normalise(frame: pd.DataFrame, *, for_write: bool = False) -> pd.DataFrame:
    df = frame.copy()
    # Drop anything outside the strict schema (including forbidden columns).
    df = df[[c for c in df.columns if c in LOG_COLUMNS]]
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp.now()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in FEATURE_COLUMNS + ["interval_count", "cursor_point_count"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "anomaly" not in df.columns:
        df["anomaly"] = False
    df["anomaly"] = df["anomaly"].astype(bool)
    if "reason" not in df.columns:
        df["reason"] = ""
    if "severity" not in df.columns:
        df["severity"] = ""
    if "source" not in df.columns:
        df["source"] = ""
    for col in ["reason", "severity", "source"]:
        df[col] = df[col].apply(lambda v: "" if pd.isna(v) else str(v))
    if for_write:
        extra = set(frame.columns) - set(LOG_COLUMNS)
        if extra:
            raise ValueError(
                f"Refusing to write columns outside the strict log schema: {sorted(extra)}"
            )
    return df[LOG_COLUMNS].reset_index(drop=True)


def write_log(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to ``path`` as .xlsx or .csv per its suffix."""
    out = Path(path)
    extra = set(df.columns) - set(LOG_COLUMNS)
    if extra:
        raise ValueError(
            f"Refusing to write columns outside the strict log schema: {sorted(extra)}"
        )
    normalised = _normalise(df, for_write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".csv":
        normalised.to_csv(out, index=False)
    elif suffix in {".xlsx", ".xls"}:
        normalised.to_excel(out, index=False, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported log format {out.suffix!r}; use .xlsx or .csv.")
    return out


def load_log(path: str | Path) -> pd.DataFrame:
    """Load a .xlsx/.csv behavioural log into the strict schema.

    Missing optional columns are filled with defaults (anomaly=False,
    empty strings) so historical charts can plot arbitrary exports.
    Columns outside the schema are discarded.
    """
    src = Path(path)
    suffix = src.suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(src)
    elif suffix in {".xlsx", ".xls"}:
        raw = pd.read_excel(src, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported log format {src.suffix!r}; use .xlsx or .csv.")
    return _normalise(raw)


class LogWriter:
    """Accumulates verdict rows in memory and flushes them to disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._rows: list[dict] = []

    def append(self, row: dict) -> None:
        self._rows.append(dict(row))

    def append_many(self, rows) -> None:
        if isinstance(rows, pd.DataFrame):
            self._rows.extend(rows.to_dict("records"))
        else:
            for row in rows:
                self._rows.append(dict(row))

    @property
    def rows(self) -> list[dict]:
        return list(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def to_dataframe(self) -> pd.DataFrame:
        return _normalise(pd.DataFrame(self._rows)) if self._rows else _normalise(
            pd.DataFrame(columns=LOG_COLUMNS)
        )

    def flush(self) -> Path:
        return write_log(self.to_dataframe(), self.path)

    # The file is (re)written in full on flush/close; appends only queue rows.
    def close(self) -> Path:
        return self.flush()

"""
This file will be responsible for ingesting and understanding/summarising data files.
It assumes that the file is already downloaded and available locally,
and that the file can be read by pandas (e.g. csv, json, xlsx, etc.).
It is assumed that the file is too large to fit in memory, so it will be read in chunks
and processed iteratively. Therefore, the direct output will be none and
the some summary statistics will be printed to the console.

Design: each summary statistic is a Stat descriptor that owns its compute/accumulate/finalize
logic. process_chunk and the aggregation loop in ingest_data iterate over the STATS registry
with no knowledge of individual stat semantics. Adding a new stat requires only a new class
and one line in STATS — no changes to process_chunk or ingest_data.
"""

import os
import sqlite3
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Stat descriptor base class
# ---------------------------------------------------------------------------


class Stat(ABC):
    """A single summary statistic with its own compute/accumulate/finalize logic."""

    name: str

    @abstractmethod
    def compute(self, chunk: pd.DataFrame) -> Any:
        """Extract the stat value from a single chunk. Return None to skip."""

    # acc is the running accumulator for this stat
    # value is the stat value computed for the current chunk
    # chunk_rows is the number of rows in the current chunk (for weighted stats like mean/median/std)
    @abstractmethod
    def accumulate(self, acc: Any, value: Any, chunk_rows: int) -> Any:
        """Merge a chunk's stat value into the running accumulator."""

    @abstractmethod
    def finalize(self, acc: Any, n_rows: int) -> Any:
        """Convert the accumulator to the final reported value."""


# ---------------------------------------------------------------------------
# Concrete stat implementations
# ---------------------------------------------------------------------------


class ColumnCount(Stat):
    name = "column_counts"

    def compute(self, chunk):
        return chunk.count().to_dict()

    def accumulate(self, acc, value, _chunk_rows):
        result = acc if acc is not None else Counter()
        result.update(value)
        return result

    def finalize(self, acc, _n_rows):
        return dict(acc)


class MissingValues(Stat):
    name = "missing_values"

    def compute(self, chunk):
        return chunk.isna().sum().to_dict()

    def accumulate(self, acc, value, _chunk_rows):
        result = acc if acc is not None else Counter()
        result.update(value)
        return result

    def finalize(self, acc, _n_rows):
        return dict(acc)


class DataTypes(Stat):
    name = "data_types"

    def compute(self, chunk):
        return chunk.dtypes.astype(str).to_dict()

    def accumulate(self, _acc, value, _chunk_rows):
        return value  # stable across chunks, keep latest

    def finalize(self, acc, _n_rows):
        return acc


class UniqueValues(Stat):
    name = "unique_values"

    def compute(self, chunk):
        return chunk.nunique().to_dict()

    def accumulate(self, acc, value, _chunk_rows):
        result = acc if acc is not None else Counter()
        result.update(value)
        return result

    def finalize(self, acc, _n_rows):
        return dict(acc)  # approximate upper bound across chunks


class Mean(Stat):
    name = "mean"

    def compute(self, chunk):
        numeric = chunk.select_dtypes(include="number")
        return numeric.mean().to_dict() if not numeric.empty else None

    def accumulate(self, acc, value, chunk_rows):
        result = acc if acc is not None else {}
        for col, val in value.items():
            result[col] = result.get(col, 0.0) + val * chunk_rows
        return result

    def finalize(self, acc, n_rows):
        return {col: val / n_rows for col, val in acc.items()}


class Median(Stat):
    """Weighted median-of-medians — approximate; exact median requires storing all values."""

    name = "median"

    def compute(self, chunk):
        numeric = chunk.select_dtypes(include="number")
        return numeric.median().to_dict() if not numeric.empty else None

    def accumulate(self, acc, value, chunk_rows):
        result = acc if acc is not None else {}
        for col, val in value.items():
            result[col] = result.get(col, 0.0) + val * chunk_rows
        return result

    def finalize(self, acc, n_rows):
        return {col: val / n_rows for col, val in acc.items()}


class Std(Stat):
    """
    Exact combined standard deviation via the parallel variance formula.

    Accumulates Σ nᵢ(σᵢ² + μᵢ²) and Σ nᵢμᵢ per column so finalization is
    self-contained with no dependency on the Mean stat's output.

    σ_combined = sqrt(Σnᵢ(σᵢ²+μᵢ²)/N − μ_combined²)
    """

    name = "std"

    def compute(self, chunk):
        numeric = chunk.select_dtypes(include="number")
        if numeric.empty:
            return None
        return {"std": numeric.std().to_dict(), "mean": numeric.mean().to_dict()}

    def accumulate(self, acc, value, chunk_rows):
        result = acc if acc is not None else {"sq": {}, "mean": {}}
        for col, col_std in value["std"].items():
            col_mean = value["mean"].get(col, 0.0)
            result["sq"][col] = result["sq"].get(col, 0.0) + chunk_rows * (
                col_std**2 + col_mean**2
            )
            result["mean"][col] = result["mean"].get(col, 0.0) + chunk_rows * col_mean
        return result

    def finalize(self, acc, n_rows):
        combined_mean = {col: v / n_rows for col, v in acc["mean"].items()}
        return {
            col: ((acc["sq"][col] / n_rows) - combined_mean[col] ** 2) ** 0.5
            for col in acc["sq"]
        }


class CategoryCounts(Stat):
    name = "category_counts"

    def compute(self, chunk):
        cat_cols = chunk.select_dtypes(include=["category", "object"])
        if cat_cols.empty:
            return None
        # Detect and exclude datetime-like object columns
        datetime_cols = set()
        for col in cat_cols.columns:
            series = cat_cols[col]
            parsed = pd.to_datetime(series, errors="coerce")
            non_null = series.notna().sum()
            if non_null > 0 and parsed.notna().sum() / non_null >= 0.5:
                datetime_cols.add(col)
        keep = [c for c in cat_cols.columns if c not in datetime_cols]
        if not keep:
            return None
        return {col: cat_cols[col].value_counts().to_dict() for col in keep}

    def accumulate(self, acc, value, _chunk_rows):
        result = acc if acc is not None else {}
        for col, counts in value.items():
            result.setdefault(col, Counter()).update(counts)
        return result

    def finalize(self, acc, _n_rows):
        return {col: dict(counts) for col, counts in acc.items()}


class DatetimeStat(Stat):
    """
    Detects datetime columns (including object columns storing ISO-format strings)
    and reports min, max, and span in days.

    A column is treated as datetime if ≥50% of non-null values parse successfully.
    """

    name = "datetime_stats"
    _PARSE_THRESHOLD = 0.5

    def compute(self, chunk):
        result = {}
        for col in chunk.columns:
            series = chunk[col]
            # Already a datetime dtype
            if pd.api.types.is_datetime64_any_dtype(series):
                parsed = series
            elif series.dtype == object:
                parsed = pd.to_datetime(series, errors="coerce")
                non_null = series.notna().sum()
                if (
                    non_null == 0
                    or parsed.notna().sum() / non_null < self._PARSE_THRESHOLD
                ):
                    continue
            else:
                continue
            col_min = parsed.min()
            col_max = parsed.max()
            if pd.isna(col_min) or pd.isna(col_max):
                continue
            result[col] = {"min": col_min, "max": col_max}
        return result if result else None

    def accumulate(self, acc, value, _chunk_rows):
        result = acc if acc is not None else {}
        for col, bounds in value.items():
            if col not in result:
                result[col] = {"min": bounds["min"], "max": bounds["max"]}
            else:
                result[col]["min"] = min(result[col]["min"], bounds["min"])
                result[col]["max"] = max(result[col]["max"], bounds["max"])
        return result

    def finalize(self, acc, _n_rows):
        out = {}
        for col, bounds in acc.items():
            span = (bounds["max"] - bounds["min"]).days
            out[col] = {
                "min": str(bounds["min"]),
                "max": str(bounds["max"]),
                "span_days": span,
            }
        return out


# Registry — add new stats here only; no other changes needed
STATS: list[Stat] = [
    ColumnCount(),
    MissingValues(),
    DataTypes(),
    UniqueValues(),
    Mean(),
    Median(),
    Std(),
    CategoryCounts(),
    DatetimeStat(),
]


# ---------------------------------------------------------------------------
# File reader dispatch
# ---------------------------------------------------------------------------


def _json_reader(path: str, chunk_size: int):
    try:
        return pd.read_json(path, lines=True, chunksize=chunk_size)
    except ValueError:
        return [pd.read_json(path)]


def _parquet_reader(path: str, chunk_size: int):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    return (batch.to_pandas() for batch in pf.iter_batches(batch_size=chunk_size))


def _sqlite_reader(path: str, chunk_size: int, table_name: str | None, _headers=None):
    conn = sqlite3.connect(path)
    return pd.read_sql_query(f"SELECT * FROM {table_name}", conn, chunksize=chunk_size)


# Dispatch table mapping file extension → callable(path, chunk_size, table_name, headers).
# All entries share the same four-argument signature so _get_reader can call
# any of them uniformly. chunk_size is rows for tabular formats, ignored for Excel.
#
# Chunking support by format:
#   .csv      — native pandas chunksize, truly streamed
#   .json     — native chunksize when newline-delimited (lines=True); full read fallback
#   .xls/.xlsx — NO chunking: pandas has no chunked Excel reader; full file loaded
#   .parquet  — chunked via pyarrow row groups (iter_batches), truly streamed
#   .sqlite/.db — native SQL chunksize, truly streamed
#
# headers: only used by .csv — pass a list to name headerless files, or None to treat
#          the first row as the header (standard pandas default).
_READERS = {
    ".csv": lambda p, n, t, h: pd.read_csv(
        p, chunksize=n, names=h, header=None if h else 0
    ),
    ".json": lambda p, n, t, h: _json_reader(p, n),
    ".xls": lambda p, n, t, h: [
        pd.read_excel(p)
    ],  # full file — no chunked reader exists
    ".xlsx": lambda p, n, t, h: [
        pd.read_excel(p)
    ],  # full file — no chunked reader exists
    ".parquet": lambda p, n, t, h: _parquet_reader(p, n),
    ".sqlite": _sqlite_reader,
    ".db": _sqlite_reader,
}


def _get_reader(
    file_path: str,
    ext: str,
    chunk_size: int,
    table_name: str | None,
    headers: list[str] | None,
):
    if ext not in _READERS:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext in (".sqlite", ".db") and not table_name:
        raise ValueError("table_name is required for SQLite/DB files")
    return _READERS[ext](file_path, chunk_size, table_name, headers)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _print_summary(meta: dict, n_rows: int) -> None:
    cols = list(meta.get("data_types", {}).keys())
    W = 60  # section separator width

    print(f"\n{'═' * W}")
    print(f"  Ingestion Summary  ·  {n_rows:,} rows")
    print(f"{'═' * W}")

    if "data_types" in meta:
        print("\nData Types")
        for col, dtype in meta["data_types"].items():
            print(f"  {col:<28} {dtype}")

    if cols and ("column_counts" in meta or "missing_values" in meta):
        print("\nColumn Counts & Missing Values")
        print(f"  {'Column':<28} {'Rows':>8}  {'Missing':>8}")
        print(f"  {'─' * 48}")
        for col in cols:
            count = meta.get("column_counts", {}).get(col, "—")
            missing = meta.get("missing_values", {}).get(col, "—")
            print(f"  {col:<28} {count:>8}  {missing:>8}")

    numeric_cols = [c for c in cols if c in meta.get("mean", {})]
    if numeric_cols:
        print("\nNumeric Statistics")
        print(f"  {'Column':<28} {'Mean':>10} {'Median':>10} {'Std':>10} {'Unique':>8}")
        print(f"  {'─' * 70}")
        for col in numeric_cols:
            mean = meta.get("mean", {}).get(col)
            median = meta.get("median", {}).get(col)
            std = meta.get("std", {}).get(col)
            unique = meta.get("unique_values", {}).get(col, "—")
            print(
                f"  {col:<28}"
                f" {f'{mean:.4f}':>10}"
                f" {f'{median:.4f}':>10}"
                f" {f'{std:.4f}':>10}"
                f" {unique:>8}"
            )

    if "category_counts" in meta:
        print("\nValue Counts")
        for col, counts in meta["category_counts"].items():
            print(f"  {col}")
            total = sum(counts.values())
            for val, count in sorted(counts.items(), key=lambda x: -x[1]):
                pct = 100 * count / total if total else 0
                print(f"    {str(val):<30} {count:>6}  ({pct:.1f}%)")

    if "datetime_stats" in meta:
        print("\nDatetime Statistics")
        print(f"  {'Column':<28} {'Min':<22} {'Max':<22} {'Span (days)':>12}")
        print(f"  {'─' * 86}")
        for col, info in meta["datetime_stats"].items():
            print(
                f"  {col:<28} {info['min']:<22} {info['max']:<22} {info['span_days']:>12,}"
            )

    print()


def process_chunk(chunk: pd.DataFrame) -> dict:
    """
    Compute all registered stats for a single chunk.

    Returns a dict keyed by stat name. Stats that do not apply to this chunk
    (e.g. numeric stats when there are no numeric columns) are omitted.
    """
    return {
        stat.name: value for stat in STATS if (value := stat.compute(chunk)) is not None
    }


def ingest_data(
    file_path: str,
    chunk_size: int = 10000,
    table_name: str | None = None,
    headers: list[str] | None = None,
) -> None:
    """
    Ingest data from a file in chunks and print summary statistics.

    Parameters:
    - file_path (str): The path to the data file.
    - chunk_size (int): The number of rows per chunk. Default is 10000.
    - table_name (str | None): Required for .sqlite / .db files.
    - headers (list[str] | None): Column names for headerless CSV files. If None,
      the first row is used as the header (standard CSV behaviour).
    """

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    reader = _get_reader(file_path, ext, chunk_size, table_name, headers)

    acc = {}
    n_rows = 0

    for chunk in reader:
        chunk_meta = process_chunk(chunk)
        chunk_rows = len(chunk)
        n_rows += chunk_rows

        for stat in STATS:
            if stat.name in chunk_meta:
                acc[stat.name] = stat.accumulate(
                    acc.get(stat.name), chunk_meta[stat.name], chunk_rows
                )

    total_meta_data = {
        stat.name: stat.finalize(acc[stat.name], n_rows)
        for stat in STATS
        if stat.name in acc
    }

    _print_summary(total_meta_data, n_rows)

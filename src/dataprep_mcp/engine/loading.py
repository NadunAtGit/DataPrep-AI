import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".parquet"}
CSV_CHUNK_ROWS = 200_000

class UnsupportedFormatError(ValueError):
    pass


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise UnsupportedFormatError(
        f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}"
    )


def column_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    total = len(df)
    summary = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        summary.append(
            {
                "name": str(col),
                "dtype": str(series.dtype),
                "non_null": total - missing,
                "missing": missing,
                "missing_pct": round(missing / total * 100, 2) if total else 0.0,
                "unique": int(series.nunique(dropna=True)),
            }
        )
    return summary


def sample_records(df: pd.DataFrame, n: int = 5) -> list[dict[str, Any]]:
    # to_json makes NaN, dates and numpy types JSON-safe
    return json.loads(df.head(n).to_json(orient="records", date_format="iso"))


def memory_mb(df: pd.DataFrame) -> float:
    return round(df.memory_usage(deep=True).sum() / 1024**2, 3)





def iter_csv_chunks(
    path: Path, chunk_rows: int = CSV_CHUNK_ROWS
) -> Iterator[tuple[pd.DataFrame, int, int]]:
    """Yield (chunk, bytes_read, total_bytes) so callers can report progress."""
    total_bytes = path.stat().st_size
    with path.open("rb") as handle:
        for chunk in pd.read_csv(handle, chunksize=chunk_rows):
            yield chunk, handle.tell(), total_bytes


def combine_chunks(chunks: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
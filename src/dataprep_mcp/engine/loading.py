import json
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".parquet"}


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
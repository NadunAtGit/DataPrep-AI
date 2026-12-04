"""Dataset profiling. Pure pandas, no MCP imports."""

import math
import re
import warnings
from collections import Counter
from typing import Any

import pandas as pd

from dataprep_mcp.engine.loading import memory_mb

NEAR_CONSTANT_SHARE = 0.95
ID_UNIQUE_RATIO = 0.9
ID_MIN_ROWS_WITHOUT_NAME_HINT = 20
TYPE_SAMPLE_SIZE = 500
TYPE_MATCH_SHARE = 0.9

ID_NAME_PATTERN = re.compile(
    r"(^|[_\s-])(id|uuid|guid|key)$|^(id|uuid|guid)([_\s-]|$)", re.IGNORECASE
)
CAMEL_ID_PATTERN = re.compile(r"[a-z]Id$")


def pct(part: float, whole: float) -> float:
    return round(float(part) / float(whole) * 100, 2) if whole else 0.0


def clean_number(value: Any) -> float | None:
    """Convert numpy numbers to plain floats; NaN and infinity become None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 6)


def check_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if not columns:
        return [str(c) for c in df.columns]
    available = [str(c) for c in df.columns]
    unknown = [c for c in columns if c not in available]
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}. Available columns: {available[:50]}")
    return list(columns)


def column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def looks_like_id(name: str, series: pd.Series) -> bool:
    kind = column_kind(series)
    if kind not in ("numeric", "categorical"):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    if pd.api.types.is_float_dtype(series) and not (non_null % 1 == 0).all():
        return False  # real decimals are measurements, not IDs

    ratio = non_null.nunique() / len(non_null)
    if ID_NAME_PATTERN.search(name) or CAMEL_ID_PATTERN.search(name):
        return ratio >= ID_UNIQUE_RATIO
    # Without a name hint, only text columns that are fully unique count as IDs
    return (
        kind == "categorical"
        and ratio == 1.0
        and len(non_null) >= ID_MIN_ROWS_WITHOUT_NAME_HINT
    )


def detect_text_type(series: pd.Series) -> str | None:
    """For a text column, guess whether it really holds numbers or dates."""
    values = series.dropna().astype(str).str.strip()
    values = values[values != ""].head(TYPE_SAMPLE_SIZE)
    if values.empty:
        return None
    if pd.to_numeric(values, errors="coerce").notna().mean() >= TYPE_MATCH_SHARE:
        return "numeric"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dates = pd.to_datetime(values, errors="coerce", format="mixed")
    if dates.notna().mean() >= TYPE_MATCH_SHARE:
        return "datetime"
    return None


def inconsistent_label_groups(series: pd.Series, limit: int = 5) -> list[list[str]]:
    """Find labels that become identical after trimming spaces and lower-casing."""
    values = series.dropna().astype(str)
    if values.empty:
        return []
    normalized = values.str.strip().str.lower()
    grouped = values.groupby(normalized).unique()
    groups = [sorted(str(v) for v in group) for group in grouped if len(group) > 1]
    return groups[:limit]


def numeric_stats(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"zeros": 0, "negatives": 0}
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75]).tolist()
    return {
        "min": clean_number(values.min()),
        "max": clean_number(values.max()),
        "mean": clean_number(values.mean()),
        "std": clean_number(values.std()),
        "median": clean_number(median),
        "q1": clean_number(q1),
        "q3": clean_number(q3),
        "skew": clean_number(values.skew()) if len(values) > 2 else None,
        "zeros": int((values == 0).sum()),
        "negatives": int((values < 0).sum()),
    }


def categorical_stats(series: pd.Series, top_n: int = 5) -> dict[str, Any]:
    values = series.dropna().astype(str)
    if values.empty:
        return {"top_values": [], "avg_length": None}
    counts = values.value_counts().head(top_n)
    return {
        "top_values": [
            {"value": value, "count": int(count), "pct": pct(count, len(values))}
            for value, count in counts.items()
        ],
        "avg_length": clean_number(values.str.len().mean()),
    }


def profile_column(name: str, series: pd.Series, total_rows: int) -> dict[str, Any]:
    non_null = int(series.notna().sum())
    unique = int(series.nunique(dropna=True))
    kind = column_kind(series)
    top_share = (
        float(series.value_counts(normalize=True, dropna=True).iloc[0]) if non_null else 0.0
    )

    profile: dict[str, Any] = {
        "name": name,
        "dtype": str(series.dtype),
        "kind": kind,
        "non_null": non_null,
        "missing": total_rows - non_null,
        "missing_pct": pct(total_rows - non_null, total_rows),
        "unique": unique,
        "unique_pct": pct(unique, non_null),
        "top_value_pct": round(top_share * 100, 2),
        "is_constant": unique <= 1,
        "is_near_constant": unique > 1 and top_share >= NEAR_CONSTANT_SHARE,
        "looks_like_id": looks_like_id(name, series),
        "suggested_type": None,
        "inconsistent_labels": [],
        "numeric": None,
        "categorical": None,
    }
    if kind == "numeric":
        profile["numeric"] = numeric_stats(series)
    elif kind == "categorical":
        profile["categorical"] = categorical_stats(series)
        profile["suggested_type"] = detect_text_type(series)
        profile["inconsistent_labels"] = inconsistent_label_groups(series)
    return profile


def summarize_profile(
    df: pd.DataFrame, column_profiles: list[dict[str, Any]]
) -> dict[str, Any]:
    """Dataset-level summary around already-computed column profiles."""
    rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())
    return {
        "rows": rows,
        "columns": df.shape[1],
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": pct(duplicate_rows, rows),
        "missing_cells": missing_cells,
        "missing_cells_pct": pct(missing_cells, rows * df.shape[1]),
        "memory_mb": memory_mb(df),
        "column_kinds": dict(Counter(p["kind"] for p in column_profiles)),
        "column_profiles": column_profiles,
    }


def profile_dataframe(df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
    selected = check_columns(df, columns)
    return summarize_profile(df, [profile_column(c, df[c], len(df)) for c in selected])


def id_like_columns(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if looks_like_id(str(c), df[c])]
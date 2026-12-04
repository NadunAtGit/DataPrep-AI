"""Outlier detection with IQR or z-score. Pure pandas, no MCP imports."""

from typing import Any

import numpy as np
import pandas as pd

from dataprep_mcp.engine.profiling import (
    check_columns,
    clean_number,
    column_kind,
    id_like_columns,
    pct,
)

DEFAULT_THRESHOLDS = {"iqr": 1.5, "zscore": 3.0}
MIN_VALUES = 4


def _bounds(values: pd.Series, method: str, factor: float) -> tuple[float, float] | None:
    if method == "iqr":
        q1, q3 = values.quantile([0.25, 0.75]).tolist()
        spread = q3 - q1
        if spread == 0:
            return None  # most values identical: IQR would flag everything else
        return q1 - factor * spread, q3 + factor * spread
    mean, std = values.mean(), values.std()
    if not std or np.isnan(std):
        return None
    return mean - factor * std, mean + factor * std


def _column_outliers(
    series: pd.Series, name: str, method: str, factor: float, max_examples: int
) -> dict[str, Any] | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) < MIN_VALUES:
        return None
    bounds = _bounds(values, method, factor)
    if bounds is None:
        return None
    lower, upper = bounds
    mask = (values < lower) | (values > upper)
    flagged = values[mask]
    return {
        "column": name,
        "method": method,
        "threshold": factor,
        "lower_bound": clean_number(lower),
        "upper_bound": clean_number(upper),
        "outlier_count": int(mask.sum()),
        "outlier_pct": pct(mask.sum(), len(values)),
        "examples": [
            {
                "row": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                "value": clean_number(value),
            }
            for idx, value in flagged.head(max_examples).items()
        ],
    }


def detect_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "iqr",
    threshold: float | None = None,
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    if method not in DEFAULT_THRESHOLDS:
        raise ValueError(f"Unknown method '{method}'. Use 'iqr' or 'zscore'.")
    factor = DEFAULT_THRESHOLDS[method] if threshold is None else float(threshold)
    if factor <= 0:
        raise ValueError("threshold must be greater than 0.")

    if columns:
        selected = check_columns(df, columns)
        not_numeric = [c for c in selected if column_kind(df[c]) != "numeric"]
        if not_numeric:
            raise ValueError(
                f"Outlier detection needs numeric columns; these are not numeric: {not_numeric}"
            )
    else:
        # By default, skip ID-like columns: their "outliers" are meaningless
        skip = set(id_like_columns(df))
        selected = [
            str(c) for c in df.columns
            if column_kind(df[c]) == "numeric" and str(c) not in skip
        ]

    results = []
    for name in selected:
        result = _column_outliers(df[name], name, method, factor, max_examples)
        if result is not None:
            results.append(result)
    return results
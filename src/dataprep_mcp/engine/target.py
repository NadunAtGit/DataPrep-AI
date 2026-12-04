"""Target column analysis: what kind of ML task a column implies. No MCP imports."""

from typing import Any

import pandas as pd

from dataprep_mcp.engine.profiling import (
    check_columns,
    column_kind,
    looks_like_id,
    numeric_stats,
    pct,
)

MAX_CLASSES = 50
MAX_INTEGER_CLASSES = 20
MAX_CLASS_UNIQUE_RATIO = 0.5  # classes repeat; measurements are mostly unique
MINORITY_WARNING_PCT = 10.0
TOP_CLASSES_SHOWN = 10


def _class_distribution(values: pd.Series) -> list[dict[str, Any]]:
    counts = values.astype(str).value_counts()
    return [
        {"value": value, "count": int(count), "pct": pct(count, len(values))}
        for value, count in counts.head(TOP_CLASSES_SHOWN).items()
    ]


def analyze_target(df: pd.DataFrame, column: str) -> dict[str, Any]:
    check_columns(df, [column])  # ValueError on unknown column
    series = df[column]
    values = series.dropna()
    kind = column_kind(series)
    unique = int(values.nunique())
    missing = len(series) - len(values)
    warnings: list[str] = []
    task: str | None = None

    if unique <= 1:
        warnings.append(f"'{column}' has {unique} distinct value(s), so there is nothing to predict.")
    elif kind == "boolean" or unique == 2:
        task = "binary_classification"
    elif kind == "numeric":
        is_integer = bool((values % 1 == 0).all())
        repeats = unique / len(values) <= MAX_CLASS_UNIQUE_RATIO
        if is_integer and unique <= MAX_INTEGER_CLASSES and repeats:
            task = "multiclass_classification"
            warnings.append(
                f"'{column}' holds {unique} whole-number values. Treated as classes; "
                "if the order matters (for example ratings), regression may also fit."
            )
        else:
            task = "regression"
    elif kind == "categorical":
        task = "multiclass_classification"
        if unique > MAX_CLASSES:
            warnings.append(
                f"'{column}' has {unique} classes. Consider grouping rare classes first."
            )
    else:
        warnings.append(f"'{column}' is a {kind} column; it cannot be a target directly.")

    if missing:
        rows_text = "1 row has" if missing == 1 else f"{missing:,} rows have"
        warnings.append(
            f"{rows_text} no target value ({pct(missing, len(series))}%); "
            "they cannot be used for training."
        )
    if looks_like_id(column, series):
        warnings.append(f"'{column}' looks like an identifier, which is rarely a real target.")

    distribution: list[dict[str, Any]] = []
    if task in ("binary_classification", "multiclass_classification"):
        distribution = _class_distribution(values)
        smallest = values.astype(str).value_counts(normalize=True).min() * 100
        if smallest < MINORITY_WARNING_PCT:
            warnings.append(
                f"Classes are imbalanced: the smallest class is {smallest:.1f}% of rows. "
                "Prefer F1, recall or PR-AUC over accuracy."
            )

    return {
        "column": column,
        "kind": kind,
        "missing": missing,
        "missing_pct": pct(missing, len(series)),
        "unique": unique,
        "suggested_task": task,
        "class_distribution": distribution,
        "numeric": numeric_stats(series) if task == "regression" else None,
        "warnings": warnings,
    }
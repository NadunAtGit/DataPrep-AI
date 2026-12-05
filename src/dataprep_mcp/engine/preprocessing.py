"""Preprocessing: recommend operations and apply approved ones. No MCP imports.

Two kinds of recommendation:
- cleaning operations fix the data itself and learn nothing from it (dropping a
  constant column, fixing types, normalising labels). They are safe to apply to
  the whole dataset, so they can be approved and applied here.
- model pipeline steps (imputation, encoding, scaling, outlier capping) learn
  statistics from the data. To avoid data leakage they must be fitted on the
  training split only, so they are recommended here but applied at training time.
"""

from collections.abc import Callable
from typing import Any

import pandas as pd

from dataprep_mcp.engine.profiling import pct

# Order matters: dropping an ID column or normalising labels can reveal new
# duplicates, so duplicate removal runs last.
OPERATION_ORDER = [
    "drop_column",
    "convert_numeric",
    "convert_datetime",
    "normalize_labels",
    "drop_rows_missing_target",
    "drop_duplicates",
]
MAX_ONE_HOT_CATEGORIES = 20


def _op(op: str, columns: list[str], reason: str, issue_code: str | None) -> dict[str, Any]:
    op_id = op if not columns else f"{op}:{columns[0]}"
    return {"id": op_id, "op": op, "columns": columns, "reason": reason, "issue_code": issue_code}


def _step(step: str, columns: list[str], reason: str) -> dict[str, Any]:
    return {"step": step, "columns": columns, "reason": reason}


def recommend_operations(
    profile: dict[str, Any], quality_report: dict[str, Any], target: str | None = None
) -> dict[str, Any]:
    kinds = {c["name"]: c["kind"] for c in profile["column_profiles"]}
    cleaning: dict[str, dict[str, Any]] = {}
    dropped: set[str] = set()
    notes: list[str] = []

    for issue in quality_report["issues"]:
        code = issue["code"]
        column = issue["columns"][0] if issue["columns"] else None

        if code == "DUPLICATE_ROWS":
            op = _op("drop_duplicates", [], "Exact duplicate rows add no information and can "
                     "leak between training and test sets.", code)
            cleaning[op["id"]] = op
        elif code in ("CONSTANT_COLUMN", "ID_LIKE_COLUMN", "HIGH_MISSING") and column:
            if column == target:
                notes.append(f"'{column}' is the target, so it is not dropped despite {code}.")
                continue
            op = _op("drop_column", [column], issue["message"], code)
            cleaning[op["id"]] = op
            dropped.add(column)
        elif code == "INCONSISTENT_LABELS" and column:
            op = _op("normalize_labels", [column], issue["message"], code)
            cleaning[op["id"]] = op
        elif code == "DATE_AS_TEXT" and column:
            op = _op("convert_datetime", [column], issue["message"], code)
            cleaning[op["id"]] = op
        elif code == "NUMERIC_AS_TEXT" and column:
            op = _op("convert_numeric", [column], issue["message"], code)
            cleaning[op["id"]] = op
        elif code == "MISSING_VALUES" and column == target and target:
            op = _op("drop_rows_missing_target", [target],
                     "Rows without a target value cannot be used for training.", code)
            cleaning[op["id"]] = op

    # Operations on a column that is being dropped are pointless.
    cleaning = {
        k: v for k, v in cleaning.items()
        if v["op"] == "drop_column" or not set(v["columns"]) & dropped
    }

    features = [c for c in kinds if c not in dropped and c != target]
    pipeline: list[dict[str, Any]] = []

    missing_numeric = [
        c["name"] for c in profile["column_profiles"]
        if c["name"] in features and c["kind"] == "numeric" and c["missing"] > 0
    ]
    missing_categorical = [
        c["name"] for c in profile["column_profiles"]
        if c["name"] in features and c["kind"] == "categorical"
        and c["suggested_type"] is None and c["missing"] > 0
    ]
    if missing_numeric:
        pipeline.append(_step("impute_median", missing_numeric,
                              "Fill missing numbers with the training-set median."))
    if missing_categorical:
        pipeline.append(_step("impute_most_frequent", missing_categorical,
                              "Fill missing categories with the training-set most frequent value."))

    categorical = [
        c["name"] for c in profile["column_profiles"]
        if c["name"] in features and c["kind"] == "categorical" and c["suggested_type"] is None
    ]
    small = [c for c in categorical if _unique(profile, c) <= MAX_ONE_HOT_CATEGORIES]
    large = [c for c in categorical if c not in small]
    if small:
        pipeline.append(_step("one_hot_encode", small,
                              "Turn categories into indicator columns the model can use."))
    if large:
        pipeline.append(_step("frequency_encode", large,
                              "Too many categories for one-hot encoding; encode by frequency."))

    outlier_columns = [
        i["columns"][0] for i in quality_report["issues"]
        if i["code"] == "OUTLIERS" and i["columns"][0] in features
    ]
    if outlier_columns:
        pipeline.append(_step("clip_outliers", outlier_columns,
                              "Optionally cap extreme values at bounds learned from training data, "
                              "after checking they are not real values."))

    numeric = [c for c in features if kinds[c] == "numeric"]
    if numeric:
        pipeline.append(_step("scale_numeric", numeric,
                              "Standardise numbers for distance-based or linear models; "
                              "tree models do not need it."))

    ordered = sorted(cleaning.values(), key=lambda o: (OPERATION_ORDER.index(o["op"]), o["id"]))
    return {"cleaning": ordered, "pipeline": pipeline, "notes": notes}


def _unique(profile: dict[str, Any], column: str) -> int:
    return next(c["unique"] for c in profile["column_profiles"] if c["name"] == column)


# ---------- Applying cleaning operations ----------

def _drop_duplicates(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = df.drop_duplicates().reset_index(drop=True)
    return result, {"rows_removed": len(df) - len(result)}


def _drop_column(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    present = [c for c in op["columns"] if c in df.columns]
    return df.drop(columns=present), {"dropped": present}


def _normalize_labels(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    column = op["columns"][0]
    series = df[column]
    mask = series.notna()
    original = series[mask].astype(str)
    stripped = original.str.strip()
    keys = stripped.str.lower()
    # Each group of equivalent labels becomes its most frequent (trimmed) spelling.
    canonical = stripped.groupby(keys).agg(lambda v: v.value_counts().idxmax())
    new_values = keys.map(canonical)

    pairs = pd.DataFrame({"from": original, "to": new_values}).drop_duplicates()
    changed = pairs[pairs["from"] != pairs["to"]]
    result = df.copy()
    result.loc[mask, column] = new_values
    return result, {
        "labels_before": int(series.nunique()),
        "labels_after": int(new_values.nunique()),
        "mapping": dict(zip(changed["from"].head(20), changed["to"].head(20), strict=True)),
    }


def _convert(converter: Callable[[pd.Series], pd.Series]):
    def apply(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
        column = op["columns"][0]
        converted = converter(df[column])
        failed = int((converted.isna() & df[column].notna()).sum())
        result = df.copy()
        result[column] = converted
        return result, {"dtype_after": str(converted.dtype), "values_failed_to_convert": failed}
    return apply


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _drop_rows_missing_target(
    df: pd.DataFrame, op: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    column = op["columns"][0]
    result = df[df[column].notna()].reset_index(drop=True)
    return result, {"rows_removed": len(df) - len(result)}


APPLIERS = {
    "drop_duplicates": _drop_duplicates,
    "drop_column": _drop_column,
    "normalize_labels": _normalize_labels,
    "convert_datetime": _convert(_to_datetime),
    "convert_numeric": _convert(_to_numeric),
    "drop_rows_missing_target": _drop_rows_missing_target,
}


def quick_stats(df: pd.DataFrame) -> dict[str, Any]:
    missing = int(df.isna().sum().sum())
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_cells": missing,
        "missing_cells_pct": pct(missing, df.size),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def apply_operations(
    df: pd.DataFrame, operations: list[dict[str, Any]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply cleaning operations in a safe order. Never modifies the input frame."""
    result = df
    reports = []
    for op in sorted(operations, key=lambda o: OPERATION_ORDER.index(o["op"])):
        rows_before, columns_before = result.shape
        result, details = APPLIERS[op["op"]](result, op)
        reports.append({
            "id": op["id"],
            "op": op["op"],
            "columns": op["columns"],
            "rows_before": rows_before,
            "rows_after": len(result),
            "columns_before": columns_before,
            "columns_after": result.shape[1],
            "details": details,
        })
    return result, reports


# --------------------------------------------------------------------------- #
# Filling missing values with a value the user chose
# --------------------------------------------------------------------------- #
# Unlike imputation (median, mode), a fixed value learns nothing from the data,
# so it is safe to apply to the whole dataset. It is a judgement call ("empty
# means zero here"), which is why it is never recommended automatically.


def _fill_value_for(series: pd.Series, value: Any) -> Any:
    """Convert the user's value to the column's type, or raise ValueError."""
    if pd.api.types.is_bool_dtype(series):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
        raise ValueError(f"'{series.name}' holds true/false values; {value!r} is neither.")
    if pd.api.types.is_numeric_dtype(series):
        if isinstance(value, bool):
            raise ValueError(f"'{series.name}' is numeric; use a number, not {value!r}.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"'{series.name}' is numeric; {value!r} is not a number.") from None
        if pd.api.types.is_integer_dtype(series) and number.is_integer():
            return int(number)
        return number
    if pd.api.types.is_datetime64_any_dtype(series):
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            raise ValueError(f"'{series.name}' holds dates; {value!r} is not a date.") from None
        if pd.isna(stamp):
            raise ValueError(f"'{series.name}' holds dates; {value!r} is not a date.")
        tz = getattr(series.dt, "tz", None)
        if tz is not None:
            stamp = stamp.tz_localize(tz) if stamp.tzinfo is None else stamp.tz_convert(tz)
        elif stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        return stamp
    return str(value)  # text and categorical columns


def _json_value(value: Any) -> Any:
    return value.isoformat() if isinstance(value, pd.Timestamp) else value


def fill_missing(
    df: pd.DataFrame, column: str, value: Any, reason: str = ""
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill the empty cells of one column with a fixed value. Returns a new frame.

    Raises ValueError when the column is unknown, has nothing to fill, or the
    value does not fit the column's type.
    """
    if column not in df.columns:
        raise ValueError(f"Unknown column '{column}'.")
    missing = int(df[column].isna().sum())
    if missing == 0:
        raise ValueError(f"'{column}' has no empty values to fill.")
    fill = _fill_value_for(df[column], value)

    result = df.copy()
    series = result[column]
    if isinstance(series.dtype, pd.CategoricalDtype) and fill not in series.cat.categories:
        series = series.cat.add_categories([fill])
    result[column] = series.fillna(fill)
    report = {
        "id": f"fill_missing:{column}",
        "op": "fill_missing",
        "columns": [column],
        "rows_before": len(df),
        "rows_after": len(result),
        "columns_before": df.shape[1],
        "columns_after": result.shape[1],
        "details": {
            "filled": missing,
            "filled_pct": pct(missing, len(df)),
            "value": _json_value(fill),
            "reason": reason,
        },
    }
    return result, report
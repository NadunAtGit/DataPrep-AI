"""Data quality assessment built on the profile. Pure pandas, no MCP imports."""

from typing import Any

import pandas as pd

from dataprep_mcp.engine.outliers import detect_outliers
from dataprep_mcp.engine.profiling import profile_dataframe

HIGH_MISSING_PCT = 40.0
MEDIUM_MISSING_PCT = 5.0
HIGH_DUPLICATE_PCT = 5.0
HIGH_CARDINALITY_PCT = 50.0
HIGH_CARDINALITY_MIN_UNIQUE = 20
OUTLIER_MEDIUM_PCT = 5.0

SEVERITY_WEIGHT = {"high": 15, "medium": 7, "low": 2}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}"


def _impute_hint(col: dict[str, Any]) -> str:
    if col["kind"] == "numeric":
        return ("Impute with the median (robust to outliers), fitting the imputer "
                "on training data only.")
    if col["kind"] == "datetime" or col["suggested_type"] == "datetime":
        return ("Check why dates are missing. Impute only if a sensible default exists; "
                "otherwise drop those rows or add a 'date missing' indicator.")
    return ("Impute with the most frequent value or a separate 'Unknown' category, "
            "fitting on training data only.")


def _issue(
    code: str,
    severity: str,
    columns: list[str],
    measured: dict[str, Any],
    message: str,
    suggestion: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "columns": columns,
        "measured": measured,
        "message": message,
        "suggestion": suggestion,
    }


def _column_issues(col: dict[str, Any]) -> list[dict[str, Any]]:
    name = col["name"]
    rows = col["non_null"] + col["missing"]
    issues: list[dict[str, Any]] = []

    if col["is_constant"]:
        return [_issue(
            "CONSTANT_COLUMN", "high", [name], {"unique": col["unique"]},
            f"'{name}' has the same value in every row, so it cannot help explain or predict anything.",
            "Drop this column.",
        )]

    missing_pct = col["missing_pct"]
    if missing_pct > 0:
        measured = {"missing": col["missing"], "missing_pct": missing_pct}
        message = (f"'{name}' is missing {missing_pct}% of its values " f"({col['missing']:,} of {rows:,}).")
        if missing_pct >= HIGH_MISSING_PCT:
            issues.append(_issue(
                "HIGH_MISSING", "high", [name], measured, message,
                "Find out why values are missing. Consider dropping the column, or impute it "
                "and add a 'was missing' indicator column.",
            ))
        elif missing_pct >= MEDIUM_MISSING_PCT:
            issues.append(_issue(
                "MISSING_VALUES", "medium", [name], measured, message,
                _impute_hint(col),
            ))
        else:
            issues.append(_issue(
                "MISSING_VALUES", "low", [name], measured, message,
                "Impute the few missing values or drop the affected rows.",
            ))

    if col["is_near_constant"]:
        issues.append(_issue(
            "NEAR_CONSTANT", "low", [name], {"top_value_pct": col["top_value_pct"]},
            f"{col['top_value_pct']}% of '{name}' values are the same value.",
            "Check whether the column is useful; near-constant features rarely help a model.",
        ))

    if col["looks_like_id"]:
        issues.append(_issue(
            "ID_LIKE_COLUMN", "medium", [name], {"unique_pct": col["unique_pct"]},
            f"'{name}' looks like an identifier: {col['unique_pct']}% of its values are unique.",
            "Exclude it from model features. Use it to find duplicates or join tables.",
        ))

    if col["suggested_type"] == "numeric":
        issues.append(_issue(
            "NUMERIC_AS_TEXT", "medium", [name], {"dtype": col["dtype"]},
            f"'{name}' is stored as text, but most of its values are numbers.",
            "Convert it to a numeric type and check the values that fail to convert.",
        ))
    elif col["suggested_type"] == "datetime":
        issues.append(_issue(
            "DATE_AS_TEXT", "low", [name], {"dtype": col["dtype"]},
            f"'{name}' is stored as text, but most of its values are dates.",
            "Convert it to a datetime type; you can then extract year, month or day of week.",
        ))

    if col["inconsistent_labels"]:
        groups = col["inconsistent_labels"]
        issues.append(_issue(
            "INCONSISTENT_LABELS", "medium", [name], {"groups": groups},
            f"'{name}' has labels that differ only in case or spacing, such as {groups[0]}.",
            "Normalise the labels (trim spaces, use one case) so they count as one category.",
        ))
    elif (
        col["kind"] == "categorical"
        and not col["looks_like_id"]
        and col["suggested_type"] is None
        and col["unique"] >= HIGH_CARDINALITY_MIN_UNIQUE
        and col["unique_pct"] >= HIGH_CARDINALITY_PCT
    ):
        issues.append(_issue(
            "HIGH_CARDINALITY", "low", [name],
            {"unique": col["unique"], "unique_pct": col["unique_pct"]},
            f"'{name}' has {col['unique']:,} distinct values ({col['unique_pct']}% of rows).",
            "One-hot encoding would create too many columns; group rare values or use "
            "frequency or target encoding.",
        ))
    return issues


def assess_quality(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    outlier_results: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
    if profile is None:
        profile = profile_dataframe(df)
    if outlier_results is None:
        outlier_results = detect_outliers(df)
    issues: list[dict[str, Any]] = []

    if profile["duplicate_rows"]:
        severity = "high" if profile["duplicate_pct"] >= HIGH_DUPLICATE_PCT else "medium"
        issues.append(_issue(
            "DUPLICATE_ROWS", severity, [],
            {"duplicate_rows": profile["duplicate_rows"], "duplicate_pct": profile["duplicate_pct"]},
            f"{_plural(profile['duplicate_rows'], 'row')} ({profile['duplicate_pct']}%) "
            f"{'is an exact copy' if profile['duplicate_rows'] == 1 else 'are exact copies'} "
            "of another row.",
            "Remove duplicates before training; otherwise the same record can end up in "
            "both the training and test sets.",
        ))

    for col in profile["column_profiles"]:
        issues.extend(_column_issues(col))

    for result in outlier_results:
        if result["outlier_count"]:
            severity = "medium" if result["outlier_pct"] >= OUTLIER_MEDIUM_PCT else "low"
            issues.append(_issue(
                "OUTLIERS", severity, [result["column"]],
                {
                    "outlier_count": result["outlier_count"],
                    "outlier_pct": result["outlier_pct"],
                    "lower_bound": result["lower_bound"],
                    "upper_bound": result["upper_bound"],
                },
                f"'{result['column']}' has {_plural(result['outlier_count'], 'value')} outside "
                f"the expected range ({_fmt(result['lower_bound'])} to "
                f"{_fmt(result['upper_bound'])}, IQR method).",
                "Check whether these are data-entry errors or real extreme values before "
                "removing or capping them.",
            ))

    issues.sort(key=lambda issue: SEVERITY_ORDER[issue["severity"]])
    counts = {s: sum(1 for i in issues if i["severity"] == s) for s in SEVERITY_ORDER}
    score = max(0, 100 - sum(SEVERITY_WEIGHT[i["severity"]] for i in issues))

    return {
        "rows": profile["rows"],
        "columns": profile["columns"],
        "quality_score": score,
        "issue_counts": counts,
        "issues": issues,
    }
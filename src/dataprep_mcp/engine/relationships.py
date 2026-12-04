"""How strongly each feature relates to the target. Pure pandas, no MCP imports.

Used for leakage checks: a feature that predicts the target almost perfectly is
usually information the model would not have at prediction time (for example a
"refund_amount" column when predicting "returned").

Two measures:
- correlation: straight-line relationship between a numeric feature and a
  numeric (or two-class) target.
- purity: for class targets, the share of rows whose class is the most common
  class of their feature value. Numeric features are first cut into ranges, so
  patterns like "zero means no, anything else means yes" are caught too.
"""

from typing import Any

import pandas as pd

from dataprep_mcp.engine.profiling import clean_number, column_kind

SAMPLE_ROWS = 200_000  # enough for stable estimates; keeps large files fast
LEAKAGE_CORRELATION = 0.95
LEAKAGE_PURITY = 0.99
PURITY_MARGIN = 0.05  # purity must also beat "always guess the commonest class"
MIN_ROWS = 30
MAX_CLASSES = 50
NUMERIC_BINS = 20


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    return df.sample(SAMPLE_ROWS, random_state=0) if len(df) > SAMPLE_ROWS else df


def _encoded_target(series: pd.Series) -> pd.Series | None:
    """The target as numbers: numeric as-is, two classes as 0/1, else None."""
    if column_kind(series) == "numeric":
        return pd.to_numeric(series, errors="coerce").astype(float)
    if series.dropna().nunique() == 2:
        codes, _ = pd.factorize(series)
        return pd.Series(codes, index=series.index, dtype=float).where(series.notna())
    return None


def _purity(groups: pd.Series, y: pd.Series) -> tuple[float, float] | None:
    """(purity, baseline) where baseline is the commonest class's share."""
    pair = pd.DataFrame({"g": groups, "y": y.astype("string")}).dropna()
    if len(pair) < MIN_ROWS or not 1 < pair["g"].nunique() <= MAX_CLASSES * 2:
        return None
    top = pair.groupby("g", observed=True)["y"].agg(lambda v: v.value_counts().iloc[0])
    return float(top.sum() / len(pair)), float(pair["y"].value_counts(normalize=True).iloc[0])


def _numeric_ranges(x: pd.Series) -> pd.Series | None:
    """Group a numeric feature: its most common value on its own (often 0),
    and the remaining values cut into ranges of roughly equal size."""
    values = x.dropna()
    if values.empty:
        return None
    top = values.mode().iloc[0]
    is_top = x == top
    rest = x.where(~is_top)
    try:
        ranges = pd.qcut(rest, q=NUMERIC_BINS, duplicates="drop").astype("string")
    except (ValueError, IndexError):  # nothing or too little left to cut
        ranges = pd.Series(pd.NA, index=x.index, dtype="string")
    return ranges.mask(is_top, f"= {top}")


def target_associations(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    data = _sample(df.dropna(subset=[target]))
    if len(data) < MIN_ROWS:
        return []
    y = data[target]
    y_numeric = _encoded_target(y)
    class_target = y.nunique() <= MAX_CLASSES
    results = []

    for name in data.columns:
        if name == target:
            continue
        feature = data[name]
        kind = column_kind(feature)
        correlation = purity = None
        suspicious = False

        if kind in ("numeric", "boolean"):
            x = pd.to_numeric(feature, errors="coerce").astype(float)
            if y_numeric is not None:
                pair = pd.concat([x, y_numeric], axis=1).dropna()
                if len(pair) >= MIN_ROWS and pair.iloc[:, 0].std() > 0 and pair.iloc[:, 1].std() > 0:
                    correlation = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
                    suspicious = abs(correlation) >= LEAKAGE_CORRELATION
            groups = _numeric_ranges(x) if class_target else None
        elif kind == "categorical" and class_target:
            groups = feature.astype("string")
        else:
            groups = None

        if groups is not None:
            measured = _purity(groups, y)
            if measured:
                purity, baseline = measured
                suspicious = suspicious or (
                    purity >= LEAKAGE_PURITY and purity > baseline + PURITY_MARGIN
                )

        results.append({
            "feature": str(name),
            "kind": kind,
            "correlation": clean_number(correlation),
            "purity": clean_number(purity),
            "suspicious": suspicious,
        })
    return results
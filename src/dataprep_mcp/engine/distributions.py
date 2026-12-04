"""Chart-ready distributions for the dashboard. Pure pandas/numpy, no MCP imports."""

from typing import Any

import numpy as np
import pandas as pd

from dataprep_mcp.engine.profiling import clean_number

HISTOGRAM_BINS = 20
MAX_DISCRETE_VALUES = 20  # whole numbers with few values get one bar per value
TAIL_PERCENTILES = (1, 99)
TAIL_STRETCH = 2.0  # zoom in when the tails make the range this many times wider


def numeric_histogram(series: pd.Series, bins: int = HISTOGRAM_BINS) -> dict[str, Any]:
    """Counts per value range, plus how many extreme values were left out of view.

    Whole-number columns with few values get one bar per value. When a few extreme
    values stretch the range (skewed data), the bars cover the 1st-99th percentile
    and the values outside are counted in hidden_below / hidden_above instead.
    """
    empty = {"bins": [], "hidden_below": 0, "hidden_above": 0}
    values = pd.to_numeric(series, errors="coerce").dropna()
    values = values[np.isfinite(values)]
    if values.empty:
        return empty

    if (values % 1 == 0).all() and values.nunique() <= MAX_DISCRETE_VALUES:
        counts = values.value_counts().sort_index()
        return {**empty, "bins": [
            {"start": clean_number(v), "end": clean_number(v), "count": int(c)}
            for v, c in counts.items()
        ]}

    low, high = float(values.min()), float(values.max())
    if low == high:
        return {**empty, "bins": [{"start": low, "end": high, "count": len(values)}]}

    p_low, p_high = np.percentile(values, TAIL_PERCENTILES)
    hidden_below = hidden_above = 0
    if p_high > p_low and (high - low) > TAIL_STRETCH * (p_high - p_low):
        hidden_below = int((values < p_low).sum())
        hidden_above = int((values > p_high).sum())
        values = values[(values >= p_low) & (values <= p_high)]

    counts, edges = np.histogram(values, bins=bins)
    return {
        "bins": [
            {"start": clean_number(edges[i]), "end": clean_number(edges[i + 1]), "count": int(c)}
            for i, c in enumerate(counts)
        ],
        "hidden_below": hidden_below,
        "hidden_above": hidden_above,
    }


def column_distributions(df: pd.DataFrame, kinds: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Histograms for every numeric column, keyed by column name."""
    return {
        name: numeric_histogram(df[name])
        for name, kind in kinds.items()
        if kind == "numeric"
    }
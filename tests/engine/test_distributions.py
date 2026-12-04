import numpy as np
import pandas as pd

from dataprep_mcp.engine.distributions import numeric_histogram


def test_few_whole_numbers_get_one_bar_per_value():
    result = numeric_histogram(pd.Series([1, 2, 2, 3, 3, 3, 5]))
    assert [(b["start"], b["count"]) for b in result["bins"]] == [(1, 1), (2, 2), (3, 3), (5, 1)]


def test_continuous_values_get_twenty_bins_and_keep_every_row():
    values = pd.Series(np.random.default_rng(0).normal(50, 10, 1000))
    result = numeric_histogram(values)
    assert len(result["bins"]) == 20
    assert sum(b["count"] for b in result["bins"]) == 1000
    assert result["hidden_below"] == result["hidden_above"] == 0


def test_skewed_values_zoom_in_and_report_what_is_hidden():
    values = pd.Series(np.random.default_rng(0).lognormal(8, 1, 10_000))
    result = numeric_histogram(values)
    shown = sum(b["count"] for b in result["bins"])
    assert result["hidden_above"] > 0
    assert shown + result["hidden_below"] + result["hidden_above"] == 10_000


def test_empty_and_constant_columns():
    assert numeric_histogram(pd.Series([None, None], dtype=float))["bins"] == []
    assert numeric_histogram(pd.Series([7.5, 7.5, 7.5]))["bins"] == [
        {"start": 7.5, "end": 7.5, "count": 3}
    ]
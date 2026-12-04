import pandas as pd
import pytest

from dataprep_mcp.engine.target import analyze_target


def test_binary_target_with_imbalance_warning():
    df = pd.DataFrame({"churned": [0] * 19 + [1]})
    result = analyze_target(df, "churned")
    assert result["suggested_task"] == "binary_classification"
    assert any("imbalanced" in w for w in result["warnings"])


def test_repeated_whole_numbers_are_classes():
    df = pd.DataFrame({"rating": [1, 2, 3, 4, 5] * 10})
    result = analyze_target(df, "rating")
    assert result["suggested_task"] == "multiclass_classification"
    assert any("regression may also fit" in w for w in result["warnings"])


def test_continuous_numbers_suggest_regression(messy_df):
    result = analyze_target(messy_df, "income")
    assert result["suggested_task"] == "regression"
    assert result["numeric"]["max"] == 950000


def test_text_target_is_multiclass_and_missing_is_warned(messy_df):
    result = analyze_target(messy_df, "city")
    assert result["suggested_task"] == "multiclass_classification"
    assert analyze_target(messy_df, "age")["missing"] == 2


def test_id_and_constant_targets_are_flagged(messy_df):
    assert any("identifier" in w for w in analyze_target(messy_df, "customer_id")["warnings"])
    assert analyze_target(messy_df, "country")["suggested_task"] is None


def test_unknown_column_is_rejected(messy_df):
    with pytest.raises(ValueError, match="Unknown columns"):
        analyze_target(messy_df, "nope")
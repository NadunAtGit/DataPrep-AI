import pytest

from dataprep_mcp.engine import outliers


def test_iqr_finds_planted_income_outlier(messy_df):
    results = {r["column"]: r for r in outliers.detect_outliers(messy_df)}
    assert results["income"]["outlier_count"] == 1
    assert results["income"]["examples"][0]["value"] == 950000
    assert results["age"]["outlier_count"] == 0


def test_id_columns_are_skipped_by_default(messy_df):
    columns = {r["column"] for r in outliers.detect_outliers(messy_df)}
    assert "customer_id" not in columns


def test_non_numeric_column_is_rejected(messy_df):
    with pytest.raises(ValueError, match="numeric"):
        outliers.detect_outliers(messy_df, columns=["city"])


def test_unknown_method_is_rejected(messy_df):
    with pytest.raises(ValueError, match="Unknown method"):
        outliers.detect_outliers(messy_df, method="magic")
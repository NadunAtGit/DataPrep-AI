import pandas as pd

from dataprep_mcp.engine import quality


def test_planted_issues_are_found(messy_df):
    report = quality.assess_quality(messy_df)
    codes = {issue["code"] for issue in report["issues"]}
    expected = {
        "DUPLICATE_ROWS", "CONSTANT_COLUMN", "ID_LIKE_COLUMN", "INCONSISTENT_LABELS",
        "DATE_AS_TEXT", "MISSING_VALUES", "OUTLIERS",
    }
    assert expected <= codes
    assert 0 <= report["quality_score"] < 100


def test_issues_sorted_by_severity(messy_df):
    order = {"high": 0, "medium": 1, "low": 2}
    severities = [order[i["severity"]] for i in quality.assess_quality(messy_df)["issues"]]
    assert severities == sorted(severities)


def test_clean_data_has_no_issues():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": ["x", "y", "x", "y", "z"]})
    report = quality.assess_quality(df)
    assert report["issues"] == []
    assert report["quality_score"] == 100
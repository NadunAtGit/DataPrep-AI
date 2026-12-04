import pandas as pd
import pytest

from dataprep_mcp.engine import profiling


def _by_name(profile):
    return {c["name"]: c for c in profile["column_profiles"]}


def test_dataset_level_counts(messy_df):
    profile = profiling.profile_dataframe(messy_df)
    assert profile["rows"] == 12
    assert profile["duplicate_rows"] == 1


def test_planted_column_problems(messy_df):
    cols = _by_name(profiling.profile_dataframe(messy_df))
    assert cols["country"]["is_constant"]
    assert cols["customer_id"]["looks_like_id"]
    assert not cols["income"]["looks_like_id"]
    assert cols["signup_date"]["suggested_type"] == "datetime"
    assert ["Colombo", "colombo"] in cols["city"]["inconsistent_labels"]
    assert cols["age"]["missing"] == 2
    assert cols["income"]["numeric"]["max"] == 950000


def test_columns_filter(messy_df):
    profile = profiling.profile_dataframe(messy_df, ["age", "city"])
    assert [c["name"] for c in profile["column_profiles"]] == ["age", "city"]


def test_unknown_column_is_rejected(messy_df):
    with pytest.raises(ValueError, match="Unknown columns"):
        profiling.profile_dataframe(messy_df, ["nope"])


@pytest.mark.parametrize(
    "name, expected",
    [("customer_id", True), ("id", True), ("userId", True), ("paid", False), ("valid", False)],
)
def test_id_detection_by_name(name, expected):
    assert profiling.looks_like_id(name, pd.Series(range(30))) is expected
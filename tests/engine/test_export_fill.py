import pandas as pd
import pytest

from dataprep_mcp.engine.export import unique_path, write_table
from dataprep_mcp.engine.preprocessing import fill_missing


@pytest.fixture
def listings():
    return pd.DataFrame({
        "reviews_per_month": [1.5, None, 0.2, None],
        "minimum_nights": pd.array([1, None, 3, 2], dtype="Int64"),
        "last_review": pd.to_datetime(["2024-01-01", None, "2024-03-01", None]),
        "room_type": pd.Categorical(["Private", None, "Entire", "Private"]),
        "host_name": ["Ann", None, "Bo", "Cy"],
    })


def test_fill_numeric_with_zero(listings):
    result, step = fill_missing(listings, "reviews_per_month", 0, "never reviewed")
    assert result["reviews_per_month"].tolist() == [1.5, 0.0, 0.2, 0.0]
    assert step["details"]["filled"] == 2 and step["details"]["reason"] == "never reviewed"
    assert listings["reviews_per_month"].isna().sum() == 2  # input untouched


def test_fill_keeps_integer_columns_integer(listings):
    result, _ = fill_missing(listings, "minimum_nights", "1", "")
    assert result["minimum_nights"].tolist() == [1, 1, 3, 2]
    assert str(result["minimum_nights"].dtype) == "Int64"


def test_fill_dates_categories_and_text(listings):
    dates, step = fill_missing(listings, "last_review", "2020-01-01", "")
    assert dates["last_review"].isna().sum() == 0
    assert step["details"]["value"].startswith("2020-01-01")
    rooms, _ = fill_missing(listings, "room_type", "Unknown", "")
    assert "Unknown" in rooms["room_type"].cat.categories
    names, _ = fill_missing(listings, "host_name", "(none)", "")
    assert names["host_name"].tolist()[1] == "(none)"


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("reviews_per_month", "lots", "not a number"),
        ("reviews_per_month", True, "use a number"),
        ("last_review", "yesterday-ish", "not a date"),
        ("nope", 0, "Unknown column"),
    ],
)
def test_fill_rejects_values_that_do_not_fit(listings, column, value, message):
    with pytest.raises(ValueError, match=message):
        fill_missing(listings, column, value, "")


def test_fill_needs_something_to_fill():
    with pytest.raises(ValueError, match="no empty values"):
        fill_missing(pd.DataFrame({"a": [1, 2]}), "a", 0, "")


@pytest.mark.parametrize("fmt", ["csv", "parquet", "xlsx"])
def test_write_table_round_trip(tmp_path, listings, fmt):
    path = tmp_path / f"out.{fmt}"
    size = write_table(listings, path, fmt)
    assert size == path.stat().st_size > 0
    assert not list(tmp_path.glob("*.partial"))
    reader = {"csv": pd.read_csv, "parquet": pd.read_parquet, "xlsx": pd.read_excel}[fmt]
    assert len(reader(path)) == len(listings)


def test_unique_path_never_overwrites(tmp_path):
    first = unique_path(tmp_path, "data", "csv")
    first.write_text("x")
    second = unique_path(tmp_path, "data", "csv")
    assert second.name == "data-2.csv"
import pandas as pd
import pytest


@pytest.fixture
def messy_df() -> pd.DataFrame:
    """Planted problems: duplicate row, constant column, ID column, missing values,
    inconsistent labels, dates stored as text, and one income outlier."""
    df = pd.DataFrame(
        {
            "customer_id": list(range(101, 112)),
            "age": [34, None, 45, 29, 52, 41, 38, 27, None, 33, 36],
            "city": [
                "Colombo", "Kandy", "Galle", "Colombo", "colombo", "Kandy",
                "Jaffna", "Galle", "Colombo", "Kandy", " Galle",
            ],
            "income": [85000, 62000, None, 91000, 120000, 58000, 73000, 950000, 67000, 70000, 64000],
            "signup_date": [
                "2024-01-15", "2024-02-03", "2024-02-20", "2024-03-11", "2024-03-28", "2024-04-02",
                "2024-04-09", "2024-05-01", "2024-05-19", "2024-06-07", "2024-06-21",
            ],
            "country": ["LK"] * 11,
        }
    )
    return pd.concat([df, df.iloc[[3]]], ignore_index=True)  # add one duplicate row


@pytest.fixture
def messy_csv(messy_df, tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPREP_ALLOWED_DIRS", str(tmp_path))
    path = tmp_path / "messy.csv"
    messy_df.to_csv(path, index=False)
    return path
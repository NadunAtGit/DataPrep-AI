import pandas as pd

from dataprep_mcp.engine import loading


def test_read_csv_and_summary(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", "y"]}).to_csv(path, index=False)

    df = loading.read_table(path)
    cols = {c["name"]: c for c in loading.column_summary(df)}

    assert df.shape == (3, 2)
    assert cols["a"]["missing"] == 1
    assert cols["b"]["unique"] == 2
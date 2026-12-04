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


def test_csv_chunks_match_full_read(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": range(12), "b": list("abcdefghijkl")}).to_csv(path, index=False)

    chunks = list(loading.iter_csv_chunks(path, chunk_rows=5))
    assert [len(chunk) for chunk, _, _ in chunks] == [5, 5, 2]
    assert chunks[-1][1] == chunks[-1][2]  # finished reading the whole file

    combined = loading.combine_chunks([chunk for chunk, _, _ in chunks])
    pd.testing.assert_frame_equal(combined, pd.read_csv(path))
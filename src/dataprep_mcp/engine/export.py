"""Write a dataset to a file. No MCP imports."""

from pathlib import Path
from typing import Literal

import pandas as pd

ExportFormat = Literal["csv", "parquet", "xlsx"]
EXCEL_MAX_ROWS = 1_048_575  # Excel's sheet limit, minus the header row


def unique_path(folder: Path, stem: str, suffix: str) -> Path:
    """folder/stem.suffix, or stem-2.suffix, stem-3.suffix ... if it already exists."""
    path = folder / f"{stem}.{suffix}"
    counter = 2
    while path.exists():
        path = folder / f"{stem}-{counter}.{suffix}"
        counter += 1
    return path


def write_table(df: pd.DataFrame, path: Path, fmt: ExportFormat) -> int:
    """Write df to path in the given format. Returns the file size in bytes."""
    if fmt == "xlsx" and len(df) > EXCEL_MAX_ROWS:
        raise ValueError(
            f"Excel holds at most {EXCEL_MAX_ROWS:,} rows; this dataset has {len(df):,}. "
            "Use csv or parquet."
        )
    # Write to a temporary name first, so a failed write never leaves half a file.
    partial = path.with_name(path.name + ".partial")
    try:
        if fmt == "csv":
            df.to_csv(partial, index=False, encoding="utf-8")
        elif fmt == "parquet":
            df.to_parquet(partial, index=False)
        else:
            out = df.copy()
            for column in out.select_dtypes(include=["datetimetz"]).columns:
                out[column] = out[column].dt.tz_localize(None)  # Excel has no time zones
            out.to_excel(partial, index=False, engine="openpyxl")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path.stat().st_size
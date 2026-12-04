import logging
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from dataprep_mcp.engine import loading
from dataprep_mcp.schemas.dataset import ColumnInfo, DatasetOverview, LoadResult
from dataprep_mcp.server.security import PathNotAllowedError, validate_dataset_path
from dataprep_mcp.server.session import store


logger = logging.getLogger("dataprep_mcp")

mcp = FastMCP(
    name="DataPrep MCP",
    instructions=(
        "Tools for loading and inspecting tabular datasets. "
        "Call load_dataset first, then pass the returned dataset_id to other tools."
    ),
)


@mcp.tool(annotations={"readOnlyHint": True})
async def load_dataset(
    path: Annotated[str, Field(description="Absolute path to a .csv, .xlsx or .parquet file")],
) -> LoadResult:
    """Load a dataset from an allowed folder and return a dataset_id for later calls."""
    try:
        file_path = validate_dataset_path(path)
    except (PathNotAllowedError, FileNotFoundError, ValueError) as exc:
        raise ToolError(str(exc)) from exc

    logger.info("Loading %s", file_path.name)
    try:
        df = loading.read_table(file_path)
    except Exception as exc:
        raise ToolError(f"Could not read '{file_path.name}': {exc}") from exc

    entry = store.add(file_path, df)
    return LoadResult(
        dataset_id=entry.dataset_id,
        file_name=file_path.name,
        rows=len(df),
        columns=df.shape[1],
        message=f"Loaded {file_path.name}: {len(df):,} rows x {df.shape[1]} columns.",
    )


@mcp.tool(annotations={"readOnlyHint": True})
async def get_overview(
    dataset_id: Annotated[str, Field(description="ID returned by load_dataset")],
    sample_rows: Annotated[int, Field(ge=0, le=20, description="Rows to include as a sample")] = 5,
) -> DatasetOverview:
    """Return shape, memory use, per-column types and missing values, and sample rows."""
    try:
        entry = store.get(dataset_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc

    df = entry.df
    return DatasetOverview(
        dataset_id=dataset_id,
        file_name=entry.path.name,
        rows=len(df),
        columns=df.shape[1],
        memory_mb=loading.memory_mb(df),
        column_info=[ColumnInfo(**c) for c in loading.column_summary(df)],
        sample=loading.sample_records(df, sample_rows),
    )
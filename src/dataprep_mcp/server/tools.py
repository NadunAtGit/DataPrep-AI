"""MCP tool definitions: validate input, call the engine, return a typed model."""

import logging
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from dataprep_mcp.engine import loading, outliers, profiling, quality
from dataprep_mcp.schemas.dataset import ColumnInfo, DatasetOverview, LoadResult
from dataprep_mcp.schemas.profile import DatasetProfile, OutlierReport, QualityReport
from dataprep_mcp.server.security import PathNotAllowedError, validate_dataset_path
from dataprep_mcp.server.session import DatasetEntry, store

logger = logging.getLogger(__name__)

# Hints for clients: these tools only read data and touch nothing outside the server.
READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}

DatasetIdArg = Annotated[str, Field(description="ID returned by load_dataset")]
ColumnsArg = Annotated[
    list[str] | None,
    Field(description="Only analyse these columns. Omit to analyse all columns."),
]


def _get_entry(dataset_id: str) -> DatasetEntry:
    try:
        return store.get(dataset_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc


def register_tools(mcp: FastMCP) -> None:
    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def load_dataset(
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

    @mcp.tool(annotations=READ_ONLY)
    def get_overview(
        dataset_id: DatasetIdArg,
        sample_rows: Annotated[int, Field(ge=0, le=20, description="Rows to include as a sample")] = 5,
    ) -> DatasetOverview:
        """Return shape, memory use, per-column types and missing values, and sample rows."""
        entry = _get_entry(dataset_id)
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

    @mcp.tool(annotations=READ_ONLY)
    def assess_quality(dataset_id: DatasetIdArg) -> QualityReport:
        """Find data quality problems and explain each one in plain language.

        Start here after loading a dataset. Each issue separates what was measured
        from what is suggested, with a severity and a rough overall quality score.
        """
        entry = _get_entry(dataset_id)
        logger.info("Assessing quality of %s", dataset_id)
        return QualityReport(dataset_id=dataset_id, **quality.assess_quality(entry.df))

    @mcp.tool(annotations=READ_ONLY)
    def profile_dataset(dataset_id: DatasetIdArg, columns: ColumnsArg = None) -> DatasetProfile:
        """Detailed per-column profile: types, missing values, cardinality, statistics,
        constant and ID-like columns, text columns holding numbers or dates, and
        inconsistent category labels. Output can be large: pass columns to limit it."""
        entry = _get_entry(dataset_id)
        try:
            result = profiling.profile_dataframe(entry.df, columns)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return DatasetProfile(dataset_id=dataset_id, **result)

    @mcp.tool(annotations=READ_ONLY)
    def detect_outliers(
        dataset_id: DatasetIdArg,
        columns: ColumnsArg = None,
        method: Annotated[
            Literal["iqr", "zscore"],
            Field(description="iqr is robust for skewed data; zscore suits roughly normal data"),
        ] = "iqr",
        threshold: Annotated[
            float | None,
            Field(gt=0, description="IQR multiplier (default 1.5) or z-score cutoff (default 3.0)"),
        ] = None,
    ) -> OutlierReport:
        """Find values far outside the typical range in numeric columns.
        ID-like columns are skipped unless named explicitly."""
        entry = _get_entry(dataset_id)
        try:
            results = outliers.detect_outliers(entry.df, columns, method, threshold)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return OutlierReport(
            dataset_id=dataset_id,
            method=method,
            columns_checked=len(results),
            columns_with_outliers=sum(1 for r in results if r["outlier_count"] > 0),
            results=results,
        )
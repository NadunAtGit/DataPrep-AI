"""MCP tool definitions: validate input, call the engine, return typed results."""

import logging
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp_types import ResourceLink, TextContent
from pydantic import Field

from dataprep_mcp.engine import loading, outliers
from dataprep_mcp.schemas.dataset import DatasetOverview, LoadResult
from dataprep_mcp.schemas.profile import DatasetProfile, OutlierReport, QualityReport
from dataprep_mcp.server import views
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
    @mcp.tool(
        annotations={"readOnlyHint": True, "openWorldHint": False},
        output_schema=LoadResult.model_json_schema(),
    )
    def load_dataset(
        path: Annotated[str, Field(description="Absolute path to a .csv, .xlsx or .parquet file")],
    ) -> ToolResult:
        """Load a dataset from an allowed folder.

        Returns a dataset_id for the other tools, plus resource links to the
        overview, full profile, quality report and a CSV sample.
        """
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
        uris = views.resource_uris(entry.dataset_id)
        result = LoadResult(
            dataset_id=entry.dataset_id,
            file_name=file_path.name,
            rows=len(df),
            columns=df.shape[1],
            message=(
                f"Loaded {file_path.name} as {entry.dataset_id}: "
                f"{len(df):,} rows x {df.shape[1]} columns. "
                "Read the linked resources for details, or call assess_quality."
            ),
            resources=uris,
        )
        links = [
            ResourceLink(
                uri=uri,
                name=f"{entry.dataset_id}-{kind}",
                mime_type=views.RESOURCE_KINDS[kind][0],
                description=views.RESOURCE_KINDS[kind][1],
            )
            for kind, uri in uris.items()
        ]
        return ToolResult(
            content=[TextContent(text=result.message), *links],
            structured_content=result.model_dump(),
        )

    @mcp.tool(annotations=READ_ONLY)
    def get_overview(
        dataset_id: DatasetIdArg,
        sample_rows: Annotated[int, Field(ge=0, le=20, description="Rows to include as a sample")] = 5,
    ) -> DatasetOverview:
        """Return shape, memory use, per-column types and missing values, and sample rows."""
        return views.overview(_get_entry(dataset_id), sample_rows)

    @mcp.tool(annotations=READ_ONLY)
    def assess_quality(dataset_id: DatasetIdArg) -> QualityReport:
        """Find data quality problems and explain each one in plain language.

        Start here after loading a dataset. Each issue separates what was measured
        from what is suggested, with a severity and a rough overall quality score.
        """
        logger.info("Assessing quality of %s", dataset_id)
        return views.quality_report(_get_entry(dataset_id))

    @mcp.tool(annotations=READ_ONLY)
    def profile_dataset(dataset_id: DatasetIdArg, columns: ColumnsArg = None) -> DatasetProfile:
        """Detailed per-column profile: types, missing values, cardinality, statistics,
        ID-like columns, text holding numbers or dates, and inconsistent labels.

        Output can be large. Pass columns to limit it, or read the resource
        dataset://{dataset_id}/profile instead of calling this for every column.
        """
        try:
            return views.profile(_get_entry(dataset_id), columns)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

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
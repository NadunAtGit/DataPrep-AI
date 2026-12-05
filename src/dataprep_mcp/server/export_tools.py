"""Save a dataset version to a file, so the prepared data can leave the server."""

import logging
from typing import Annotated

import anyio
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from dataprep_mcp.engine.export import ExportFormat, unique_path, write_table
from dataprep_mcp.schemas.dataset import DataExportResult
from dataprep_mcp.server.dashboard import WRITES_FILE
from dataprep_mcp.server.security import PathNotAllowedError, exports_dir
from dataprep_mcp.server.session import current_owner, store
from dataprep_mcp.server.tools import ANALYSIS_TIMEOUT_SECONDS, DatasetIdArg

logger = logging.getLogger(__name__)


def register_export_tools(mcp: FastMCP) -> None:
    @mcp.tool(annotations=WRITES_FILE, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def export_dataset(
        dataset_id: DatasetIdArg,
        format: Annotated[
            ExportFormat, Field(description="csv (default), parquet or xlsx (Excel)")
        ] = "csv",
    ) -> DataExportResult:
        """Save a dataset version as a file in the exports folder.

        Use this to hand the prepared data back to the user, usually the latest
        version after preprocessing. Writes a new file and never overwrites one.
        """
        try:
            entry = store.get(dataset_id)
        except KeyError as exc:
            raise ToolError(str(exc)) from exc
        try:
            folder = exports_dir()
        except PathNotAllowedError as exc:
            raise ToolError(str(exc)) from exc

        def write() -> tuple[str, int]:
            folder.mkdir(parents=True, exist_ok=True)
            path = unique_path(folder, f"{entry.path.stem}_v{entry.version}_{dataset_id}", format)
            return str(path), write_table(entry.df, path, format)

        try:
            path, size = await anyio.to_thread.run_sync(write)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        logger.info("Exported %s to %s", dataset_id, path)

        where = "on the server" if current_owner() is not None else "on this computer"
        rows, columns = entry.df.shape
        return DataExportResult(
            dataset_id=dataset_id,
            version=entry.version,
            format=format,
            path=path,
            rows=rows,
            columns=columns,
            bytes=size,
            message=f"Saved version {entry.version} ({rows:,} rows x {columns} columns) "
            f"to {path} {where}.",
        )
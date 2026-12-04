"""The dashboard as an MCP App: a ui:// template plus the tools that feed it data.

How it works:
- The HTML template is registered once as a ui:// resource. Hosts that support
  MCP Apps fetch it and render it in a sandboxed frame inside the chat.
- show_dashboard returns data only (structured content). Because the tool's
  metadata points at the template, the host passes that data into the frame.
- get_dashboard_data is visible to the app only: the dashboard calls it to
  switch between dataset versions without involving the model.
- export_dashboard writes the same template, with the data embedded, to a
  standalone .html file for clients that cannot show apps (and for sharing).
"""

from datetime import UTC, datetime
from importlib.resources import files
from typing import Annotated

import anyio
from fastmcp import Context, FastMCP
from fastmcp.apps.config import UI_EXTENSION_ID, AppConfig
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp_types import TextContent
from pydantic import Field

from dataprep_mcp.schemas.dashboard import DashboardData, ExportResult
from dataprep_mcp.server import views
from dataprep_mcp.server.security import PathNotAllowedError, reports_dir
from dataprep_mcp.server.session import DatasetEntry, store
from dataprep_mcp.server.tools import ANALYSIS_TIMEOUT_SECONDS, READ_ONLY, DatasetIdArg

DASHBOARD_URI = "ui://dataprep/dashboard.html"
DATA_MARKER = '<script id="dataprep-data" type="application/json">null</script>'

WRITES_FILE = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

VersionArg = Annotated[str, Field(description="Dataset id of the version to show")]


def load_template() -> str:
    return files("dataprep_mcp").joinpath("ui/dashboard.html").read_text(encoding="utf-8")


def standalone_html(data: DashboardData) -> str:
    """The template with the data embedded, so it works as a plain file."""
    # Escape <, > and & so nothing in the data can end the script block or open a tag.
    # JSON.parse turns these escapes back into the original characters.
    payload = (
        data.model_dump_json()
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return load_template().replace(
        DATA_MARKER,
        f'<script id="dataprep-data" type="application/json">{payload}</script>',
    )


def _get_entry(dataset_id: str) -> DatasetEntry:
    try:
        return store.get(dataset_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc


def _summary(data: DashboardData) -> str:
    counts = data.issue_counts
    return (
        f"Dashboard for {data.file_name} ({data.dataset_id}, version {data.version}): "
        f"{data.rows:,} rows x {data.columns} columns, quality score {data.quality_score}/100, "
        f"issues: {counts.get('high', 0)} high, {counts.get('medium', 0)} medium, "
        f"{counts.get('low', 0)} low."
    )


def register_dashboard(mcp: FastMCP) -> None:
    @mcp.resource(
        DASHBOARD_URI,
        name="dataset_dashboard",
        description="Interactive dashboard for a dataset's profile and quality report",
        app=AppConfig(prefers_border=True),
    )
    def dashboard_template() -> str:
        return load_template()

    @mcp.tool(
        annotations=READ_ONLY,
        app=AppConfig(resource_uri=DASHBOARD_URI),
        output_schema=DashboardData.model_json_schema(),
        timeout=ANALYSIS_TIMEOUT_SECONDS,
    )
    async def show_dashboard(dataset_id: DatasetIdArg, ctx: Context) -> ToolResult:
        """Show an interactive dashboard of a dataset: overview, quality issues,
        missing values, column distributions and version history."""
        entry = _get_entry(dataset_id)
        data = await anyio.to_thread.run_sync(views.dashboard_data, entry)
        text = _summary(data)
        if ctx.client_supports_extension(UI_EXTENSION_ID):
            text += " The dashboard is displayed to the user."
        else:
            text += (" This client cannot display dashboards; call export_dashboard "
                     "to save it as an HTML file the user can open.")
        return ToolResult(
            content=[TextContent(text=text)],
            structured_content=data.model_dump(mode="json"),
        )

    @mcp.tool(annotations=READ_ONLY, app=AppConfig(visibility=["app"]))
    async def get_dashboard_data(dataset_id: VersionArg) -> DashboardData:
        """Dashboard data for one dataset version. Called by the dashboard itself."""
        entry = _get_entry(dataset_id)
        return await anyio.to_thread.run_sync(views.dashboard_data, entry)

    @mcp.tool(annotations=WRITES_FILE, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def export_dashboard(dataset_id: DatasetIdArg) -> ExportResult:
        """Save the dashboard as a standalone HTML file that opens in any browser.

        Use this when the client cannot display dashboards, or to share one.
        The file is written to the reports folder; nothing else is changed.
        """
        entry = _get_entry(dataset_id)
        data = await anyio.to_thread.run_sync(views.dashboard_data, entry)
        try:
            folder = reports_dir()
        except PathNotAllowedError as exc:
            raise ToolError(str(exc)) from exc

        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        path = folder / f"dashboard_{dataset_id}_v{data.version}_{stamp}.html"
        html = standalone_html(data)

        def write() -> int:
            folder.mkdir(parents=True, exist_ok=True)
            return path.write_text(html, encoding="utf-8")

        size = await anyio.to_thread.run_sync(write)
        return ExportResult(
            path=str(path),
            bytes=size,
            message=f"Saved the dashboard to {path}. Open it in any web browser.",
        )

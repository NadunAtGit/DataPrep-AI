from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from dataprep_mcp.server.completions import complete_argument
from dataprep_mcp.server.dashboard import register_dashboard
from dataprep_mcp.server.export_tools import register_export_tools
from dataprep_mcp.server.ml_tools import register_ml_tools
from dataprep_mcp.server.preprocessing_tools import register_preprocessing_tools
from dataprep_mcp.server.prompts import register_prompts
from dataprep_mcp.server.resources import register_resources
from dataprep_mcp.server.tools import register_tools

mcp = FastMCP(
    name="DataPrep MCP",
    instructions=(
        "Tools and resources for loading and analysing tabular datasets. "
        "Workflow: load_dataset -> get_overview -> assess_quality. "
        "load_dataset returns resource links (dataset://{id}/overview, /profile, "
        "/quality, /sample): read those for details instead of calling tools repeatedly. "
        "Use profile_dataset or detect_outliers for specific columns. "
        "To prepare for modelling: analyze_target -> set_target (after the user "
        "confirms) -> recommend_preprocessing -> apply_preprocessing. When empty cells "
        "have a known meaning (e.g. no reviews means 0), use fill_missing. The user "
        "approves every change, and each applied change creates a new dataset version. "
        "To give the user the prepared data, call export_dataset on the latest version. "
        "For modelling advice, call recommend_ml_approach and check its leakage "
        "warnings first. "
        "To show results visually, call show_dashboard; if the client cannot display "
        "it, call export_dashboard to save it as an HTML file."
    ),
    # Unexpected exceptions reach the client as a generic error, without stack details.
    # Only ToolError and ResourceError messages, which we write on purpose, are shown.
    mask_error_details=True,
)

register_tools(mcp)
register_preprocessing_tools(mcp)
register_ml_tools(mcp)
register_dashboard(mcp)
register_export_tools(mcp)
register_resources(mcp)
register_prompts(mcp)
mcp.add_completion_handler(complete_argument)


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> JSONResponse:
    """Liveness check for Docker and load balancers (HTTP mode only, no token needed)."""
    return JSONResponse({"status": "ok", "server": mcp.name})
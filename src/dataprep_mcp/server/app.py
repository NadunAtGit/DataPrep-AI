from fastmcp import FastMCP

from dataprep_mcp.server.completions import complete_argument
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
        "Use profile_dataset or detect_outliers for specific columns."
    ),
    # Unexpected exceptions reach the client as a generic error, without stack details.
    # Only ToolError and ResourceError messages, which we write on purpose, are shown.
    mask_error_details=True,
)

register_tools(mcp)
register_resources(mcp)
register_prompts(mcp)
mcp.add_completion_handler(complete_argument)
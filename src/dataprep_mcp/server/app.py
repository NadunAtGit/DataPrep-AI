from fastmcp import FastMCP

from dataprep_mcp.server.tools import register_tools

mcp = FastMCP(
    name="DataPrep MCP",
    instructions=(
        "Tools for loading and analysing tabular datasets. "
        "Workflow: load_dataset -> get_overview -> assess_quality. "
        "Use profile_dataset or detect_outliers for details on specific columns. "
        "Pass the dataset_id from load_dataset to every other tool."
    ),
    # Unexpected exceptions reach the client as a generic error, without stack details.
    # Only ToolError messages, which we write on purpose, are shown in full.
    mask_error_details=True,
)

register_tools(mcp)
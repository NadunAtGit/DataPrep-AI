import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from dataprep_mcp.server.app import mcp


async def _load(client, path) -> str:
    result = await client.call_tool("load_dataset", {"path": str(path)})
    return result.structured_content["dataset_id"]


async def test_assess_quality_returns_structured_issues(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        result = await client.call_tool("assess_quality", {"dataset_id": dataset_id})

    report = result.structured_content
    codes = {issue["code"] for issue in report["issues"]}
    assert "DUPLICATE_ROWS" in codes
    assert all({"measured", "message", "suggestion"} <= set(i) for i in report["issues"])


async def test_profile_can_be_limited_to_columns(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        result = await client.call_tool(
            "profile_dataset", {"dataset_id": dataset_id, "columns": ["age", "city"]}
        )
    assert len(result.structured_content["column_profiles"]) == 2


async def test_bad_column_gives_clear_error(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        with pytest.raises(ToolError, match="numeric"):
            await client.call_tool(
                "detect_outliers", {"dataset_id": dataset_id, "columns": ["city"]}
            )


async def test_analysis_tools_are_marked_read_only():
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    for name in ["get_overview", "assess_quality", "profile_dataset", "detect_outliers"]:
        assert tools[name].annotations.read_only_hint is True
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from dataprep_mcp.server.app import mcp


async def _load(client, path) -> str:
    result = await client.call_tool("load_dataset", {"path": str(path)})
    return result.structured_content["dataset_id"]


async def test_recommend_with_an_explicit_target(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        result = await client.call_tool(
            "recommend_ml_approach", {"dataset_id": dataset_id, "target": "income"}
        )
    rec = result.structured_content
    assert rec["task"] == "regression"
    assert rec["dataset_facts"]["rows"] == 12
    assert "confirm" in rec["task_reason"]


async def test_recommend_uses_the_target_from_set_target(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        await client.call_tool("set_target", {"dataset_id": dataset_id, "column": "city"})
        result = await client.call_tool("recommend_ml_approach", {"dataset_id": dataset_id})
    assert result.structured_content["target"] == "city"
    assert result.structured_content["task"] == "multiclass_classification"


async def test_unknown_target_is_a_clear_error(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        with pytest.raises(ToolError, match="Unknown columns"):
            await client.call_tool(
                "recommend_ml_approach", {"dataset_id": dataset_id, "target": "nope"}
            )


async def test_dashboard_includes_the_ml_plan_once_a_target_is_set(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        before = await client.call_tool("get_dashboard_data", {"dataset_id": dataset_id})
        await client.call_tool("set_target", {"dataset_id": dataset_id, "column": "income"})
        after = await client.call_tool("get_dashboard_data", {"dataset_id": dataset_id})
    assert before.structured_content["ml"] is None
    assert after.structured_content["ml"]["task"] == "regression"


async def test_explain_prompt_puts_leakage_first():
    async with Client(mcp) as client:
        result = await client.get_prompt("explain_ml_recommendation", {"dataset_id": "ds_x"})
    text = result.messages[0].content.text
    assert text.index("leakage") < text.index("task_reason")

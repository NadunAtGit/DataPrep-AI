import json

import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.exceptions import ToolError

from dataprep_mcp.server.app import mcp
from dataprep_mcp.server.session import store

ALL_OPERATIONS = {
    "drop_column:country",
    "drop_column:customer_id",
    "convert_datetime:signup_date",
    "normalize_labels:city",
    "drop_rows_missing_target:age",
    "drop_duplicates",
}


class FormUser:
    """Plays the user answering the approval form."""

    def __init__(self, choose: list[str] | None = None, action: str = "accept") -> None:
        self.choose = choose
        self.action = action
        self.messages: list[str] = []
        self.offered: list[str] = []

    async def __call__(self, message, response_type, params, context):
        self.messages.append(message)
        items = params.requested_schema["properties"]["value"]["items"]["anyOf"]
        self.offered = [item["const"] for item in items]
        if self.action != "accept":
            return ElicitResult(action=self.action)
        chosen = self.offered if self.choose is None else self.choose
        return {"value": chosen}


async def _prepare(client, path, target="age") -> str:
    loaded = await client.call_tool("load_dataset", {"path": str(path)})
    dataset_id = loaded.structured_content["dataset_id"]
    await client.call_tool("set_target", {"dataset_id": dataset_id, "column": target})
    return dataset_id


async def _apply(client, dataset_id, **arguments):
    result = await client.call_tool(
        "apply_preprocessing", {"dataset_id": dataset_id, **arguments}
    )
    return result.structured_content


async def test_recommend_separates_cleaning_from_pipeline(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _prepare(client, messy_csv)
        result = await client.call_tool("recommend_preprocessing", {"dataset_id": dataset_id})
    plan = result.structured_content
    assert {op["id"] for op in plan["cleaning"]} == ALL_OPERATIONS
    assert "impute_median" in {step["step"] for step in plan["pipeline"]}


async def test_form_approval_creates_a_new_version(messy_csv):
    user = FormUser()
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        result = await _apply(client, dataset_id)
        history = await client.read_resource(f"dataset://{result['new_dataset_id']}/history")

    assert set(user.offered) == ALL_OPERATIONS
    assert "original is kept" in user.messages[0]
    assert result["status"] == "applied"
    assert result["approval_method"] == "form"
    assert result["before"]["rows"] == 12 and result["after"]["rows"] == 9
    assert store.get(dataset_id).df.shape == (12, 6)  # source unchanged

    lineage = json.loads(history[0].text)
    assert lineage["version"] == 2 and lineage["created_from"] == dataset_id
    assert len(lineage["history"][0]["steps"]) == 6


async def test_user_can_approve_a_subset(messy_csv):
    user = FormUser(choose=["drop_duplicates"])
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        result = await _apply(client, dataset_id)

    assert result["approved"] == ["drop_duplicates"]
    assert len(result["not_approved"]) == 5
    assert result["after"]["rows"] == 11


async def test_declining_changes_nothing(messy_csv):
    user = FormUser(action="decline")
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        versions_before = len(store.list_ids())
        result = await _apply(client, dataset_id)

    assert result["status"] == "declined"
    assert result["new_dataset_id"] is None
    assert len(store.list_ids()) == versions_before


async def test_older_protocol_uses_classic_elicitation(messy_csv):
    user = FormUser(choose=["drop_duplicates"])
    async with Client(mcp, mode="legacy", elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        result = await _apply(client, dataset_id)
    assert result["status"] == "applied"
    assert result["approved"] == ["drop_duplicates"]


async def test_client_without_forms_must_confirm_in_conversation(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _prepare(client, messy_csv)
        with pytest.raises(ToolError, match="confirmed_operation_ids"):
            await _apply(client, dataset_id)
        result = await _apply(
            client, dataset_id, confirmed_operation_ids=["drop_duplicates"]
        )
    assert result["approval_method"] == "confirmed_in_conversation"
    assert result["approved"] == ["drop_duplicates"]


async def test_model_cannot_self_approve_when_a_form_is_available(messy_csv):
    user = FormUser(choose=["drop_duplicates"])
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        result = await _apply(
            client, dataset_id, confirmed_operation_ids=sorted(ALL_OPERATIONS)
        )
    assert result["approved"] == ["drop_duplicates"]  # the form wins


async def test_operation_ids_limit_what_is_offered(messy_csv):
    user = FormUser()
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _prepare(client, messy_csv)
        await _apply(client, dataset_id, operation_ids=["normalize_labels:city"])
    assert user.offered == ["normalize_labels:city"]


async def test_unknown_operation_id_is_rejected(messy_csv):
    async with Client(mcp, elicitation_handler=FormUser()) as client:
        dataset_id = await _prepare(client, messy_csv)
        with pytest.raises(ToolError, match="Unknown operation ids"):
            await _apply(client, dataset_id, operation_ids=["drop_everything"])
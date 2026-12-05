from pathlib import Path

import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.exceptions import ToolError

from dataprep_mcp.server.app import mcp


class FormUser:
    """Plays the user: ticks every offered option (or `choose`), or declines."""

    def __init__(self, choose: list[str] | None = None, action: str = "accept") -> None:
        self.choose = choose
        self.action = action
        self.messages: list[str] = []

    async def __call__(self, message, response_type, params, context):
        self.messages.append(message)
        if self.action != "accept":
            return ElicitResult(action=self.action)
        items = params.requested_schema["properties"]["value"]["items"]["anyOf"]
        offered = [item["const"] for item in items]
        return {"value": offered if self.choose is None else self.choose}


async def _load(client, path) -> str:
    loaded = await client.call_tool("load_dataset", {"path": str(path)})
    return loaded.structured_content["dataset_id"]


async def _fill(client, dataset_id, **extra):
    arguments = {"dataset_id": dataset_id, "column": "income", "value": 0,
                 "reason": "missing income means none", **extra}
    return (await client.call_tool("fill_missing", arguments)).structured_content


async def test_fill_after_form_approval_creates_a_version(messy_csv):
    user = FormUser()
    async with Client(mcp, elicitation_handler=user) as client:
        dataset_id = await _load(client, messy_csv)
        result = await _fill(client, dataset_id)
        overview = await client.call_tool(
            "get_overview", {"dataset_id": result["new_dataset_id"]})
    assert result["status"] == "applied"
    assert result["approved"] == ["fill_missing:income"]
    assert "with 0.0" in user.messages[0] and "missing income means none" in user.messages[0]
    assert result["after"]["missing_cells"] == result["before"]["missing_cells"] - 1
    assert overview.structured_content["rows"] == 12


async def test_unticked_fill_changes_nothing(messy_csv):
    async with Client(mcp, elicitation_handler=FormUser(choose=[])) as client:
        result = await _fill(client, await _load(client, messy_csv))
    assert result["status"] == "nothing_approved" and result["new_dataset_id"] is None


async def test_declined_fill_changes_nothing(messy_csv):
    async with Client(mcp, elicitation_handler=FormUser(action="decline")) as client:
        result = await _fill(client, await _load(client, messy_csv))
    assert result["status"] == "declined"


async def test_older_protocol_fill(messy_csv):
    async with Client(mcp, mode="legacy", elicitation_handler=FormUser()) as client:
        result = await _fill(client, await _load(client, messy_csv))
    assert result["status"] == "applied"


async def test_fill_without_forms_needs_confirmation(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        with pytest.raises(ToolError, match="confirmed=true"):
            await _fill(client, dataset_id)
        result = await _fill(client, dataset_id, confirmed=True)
    assert result["approval_method"] == "confirmed_in_conversation"


async def test_fill_rejects_a_value_of_the_wrong_type(messy_csv):
    async with Client(mcp, elicitation_handler=FormUser()) as client:
        with pytest.raises(ToolError, match="not a number"):
            await _fill(client, await _load(client, messy_csv), value="lots")


async def test_export_writes_new_files_in_the_exports_folder(messy_csv, monkeypatch):
    monkeypatch.delenv("DATAPREP_EXPORT_DIR", raising=False)
    async with Client(mcp, elicitation_handler=FormUser()) as client:
        dataset_id = await _load(client, messy_csv)
        filled = await _fill(client, dataset_id)
        new_id = filled["new_dataset_id"]
        first = (await client.call_tool("export_dataset", {"dataset_id": new_id})).structured_content
        second = (await client.call_tool(
            "export_dataset", {"dataset_id": new_id, "format": "parquet"})).structured_content
        # The export sits in an allowed folder, so it can be loaded again.
        reloaded = await _load(client, first["path"])

    assert first["path"].endswith(f"messy_v2_{new_id}.csv")
    assert Path(first["path"]).parent == messy_csv.parent / "exports"
    assert pd.read_csv(first["path"])["income"].isna().sum() == 0
    assert second["format"] == "parquet" and second["rows"] == 12
    assert reloaded


async def test_export_never_overwrites(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        a = (await client.call_tool("export_dataset", {"dataset_id": dataset_id})).structured_content
        b = (await client.call_tool("export_dataset", {"dataset_id": dataset_id})).structured_content
    assert a["path"] != b["path"]


async def test_export_rejects_unknown_format(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        with pytest.raises(ToolError):
            await client.call_tool("export_dataset", {"dataset_id": dataset_id, "format": "json"})
import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from dataprep_mcp.server.app import mcp


@pytest.fixture
def csv_in_allowed_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPREP_ALLOWED_DIRS", str(tmp_path))
    path = tmp_path / "people.csv"
    pd.DataFrame({"age": [25, None, 40], "city": ["A", "B", "B"]}).to_csv(path, index=False)
    return path


async def test_tools_are_listed():
    async with Client(mcp) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert {"load_dataset", "get_overview"} <= names


async def test_load_then_overview(csv_in_allowed_dir):
    async with Client(mcp) as client:
        loaded = await client.call_tool("load_dataset", {"path": str(csv_in_allowed_dir)})
        dataset_id = loaded.structured_content["dataset_id"]
        overview = await client.call_tool("get_overview", {"dataset_id": dataset_id})
    assert overview.structured_content["rows"] == 3


async def test_path_outside_allowed_dir_is_refused(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("a\n1\n")
    monkeypatch.setenv("DATAPREP_ALLOWED_DIRS", str(allowed))

    async with Client(mcp) as client:
        with pytest.raises(ToolError):
            await client.call_tool("load_dataset", {"path": str(outside)})
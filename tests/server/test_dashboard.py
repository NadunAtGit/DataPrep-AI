import json
from pathlib import Path

import pandas as pd
import pytest
from fastmcp import Client

from dataprep_mcp.server import views
from dataprep_mcp.server.app import mcp
from dataprep_mcp.server.dashboard import DASHBOARD_URI, DATA_MARKER, standalone_html
from dataprep_mcp.server.session import store


@pytest.fixture
def reports(tmp_path, monkeypatch):
    folder = tmp_path / "reports"
    monkeypatch.setenv("DATAPREP_REPORTS_DIR", str(folder))
    return folder


async def _load(client, path) -> str:
    result = await client.call_tool("load_dataset", {"path": str(path)})
    return result.structured_content["dataset_id"]


async def test_tools_point_at_the_dashboard_template():
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    assert tools["show_dashboard"].meta["ui"]["resourceUri"] == DASHBOARD_URI
    assert tools["get_dashboard_data"].meta["ui"]["visibility"] == ["app"]


async def test_template_is_served_as_an_mcp_app():
    async with Client(mcp) as client:
        contents = await client.read_resource(DASHBOARD_URI)
    assert contents[0].mime_type == "text/html;profile=mcp-app"
    assert DATA_MARKER in contents[0].text


async def test_show_dashboard_returns_data_and_a_short_summary(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        result = await client.call_tool("show_dashboard", {"dataset_id": dataset_id})

    data = result.structured_content
    assert data["rows"] == 12
    assert {c["name"] for c in data["column_summaries"]} >= {"age", "city", "income"}
    income = next(c for c in data["column_summaries"] if c["name"] == "income")
    assert income["histogram"] and income["outlier_count"] == 1
    # This test client cannot display apps, so the model is told to export instead.
    assert "export_dashboard" in result.content[0].text


async def test_dashboard_lists_every_version(messy_csv):
    async with Client(mcp) as client:
        v1 = await _load(client, messy_csv)
        applied = await client.call_tool(
            "apply_preprocessing",
            {"dataset_id": v1, "confirmed_operation_ids": ["drop_duplicates"]},
        )
        v2 = applied.structured_content["new_dataset_id"]
        result = await client.call_tool("get_dashboard_data", {"dataset_id": v1})

    versions = result.structured_content["versions"]
    assert [(v["dataset_id"], v["is_current"]) for v in versions] == [(v1, True), (v2, False)]


async def test_export_writes_a_standalone_file(messy_csv, reports):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        result = await client.call_tool("export_dashboard", {"dataset_id": dataset_id})

    path = Path(result.structured_content["path"])
    assert path.parent == reports and path.exists()
    html = path.read_text(encoding="utf-8")
    assert DATA_MARKER not in html
    assert f'"dataset_id":"{dataset_id}"' in html


def test_export_cannot_be_broken_out_of_by_data(tmp_path):
    df = pd.DataFrame({"</script><script>alert(1)</script>": [1, 2, 3]})
    entry = store.add(tmp_path / "evil.csv", df)
    html = standalone_html(views.dashboard_data(entry))

    assert "<script>alert(1)" not in html
    embedded = html.split('<script id="dataprep-data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded)["column_summaries"][0]["name"].startswith("</script>")
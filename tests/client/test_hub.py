import json

import pytest

from dataprep_mcp.client.config import load_servers, transport_for
from dataprep_mcp.client.hub import is_model_visible


async def test_servers_are_combined_with_prefixed_tool_names(make_hub):
    async with make_hub() as hub:
        servers = {s.name: s for s in hub.servers()}
        tools = await hub.tools()
        assert set(servers) == {"dataprep", "notes"}
        assert servers["dataprep"].protocol_version == "2026-07-28"
        assert "io.modelcontextprotocol/ui" in servers["dataprep"].capabilities
        assert "notes_add_note" in tools and "dataprep_load_dataset" in tools
        assert await hub.server_of("notes_add_note") == "notes"
        assert not is_model_visible(tools["dataprep_get_dashboard_data"])


async def test_calls_are_routed_to_the_right_server(make_hub, messy_csv):
    async with make_hub() as hub:
        loaded = await hub.call("dataprep_load_dataset", {"path": str(messy_csv)})
        note = await hub.call("notes_add_note", {"text": "checked the data"})
    assert loaded.structured_content["rows"] == 12
    assert note.content[0].text == "Saved note 1."


async def test_server_forms_reach_the_user_through_the_hub(make_hub, messy_csv, fake_form):
    form = fake_form(answers={"value": ["drop_duplicates"]})
    async with make_hub(form) as hub:
        loaded = await hub.call("dataprep_load_dataset", {"path": str(messy_csv)})
        result = await hub.call("dataprep_apply_preprocessing",
                                {"dataset_id": loaded.structured_content["dataset_id"]})
    assert result.structured_content["status"] == "applied"
    assert result.structured_content["approved"] == ["drop_duplicates"]
    assert "original is kept" in form.seen[0][0]


async def test_declining_the_form(make_hub, messy_csv, fake_form):
    async with make_hub(fake_form(answers=None)) as hub:
        loaded = await hub.call("dataprep_load_dataset", {"path": str(messy_csv)})
        result = await hub.call("dataprep_apply_preprocessing",
                                {"dataset_id": loaded.structured_content["dataset_id"]})
    assert result.structured_content["status"] == "declined"


async def test_resources_and_prompts_are_per_server(make_hub, messy_csv):
    async with make_hub() as hub:
        loaded = await hub.call("dataprep_load_dataset", {"path": str(messy_csv)})
        dataset_id = loaded.structured_content["dataset_id"]
        contents = await hub.read("dataprep", f"dataset://{dataset_id}/quality")
        prompt = await hub.prompt("dataprep", "analyze_new_dataset", {"path": "x.csv"})
        templates = await hub.templates()
        with pytest.raises(KeyError, match="Unknown server"):
            await hub.read("nope", "dataset://x/quality")
    assert json.loads(contents[0].text)["dataset_id"] == dataset_id
    assert "load_dataset" in prompt.messages[0].content.text
    assert templates["notes"] == [] and templates["dataprep"]


def test_config_file_and_transports(tmp_path, monkeypatch):
    config = tmp_path / "servers.json"
    config.write_text(json.dumps({"mcpServers": {
        "local": {"command": "python", "args": ["-m", "dataprep_mcp"], "env": {"X": "1"}},
        "remote": {"url": "https://example.com/mcp"},
        "secured": {"url": "https://example.com/mcp", "token_env": "DATAPREP_TEST_TOKEN"},
    }}))
    servers = load_servers(config)
    local = transport_for(servers["local"])
    assert local.command.endswith(("python", "python.exe", "python3", "python3.13"))
    assert local.env["X"] == "1" and "PATH" in local.env
    remote = transport_for(servers["remote"])
    assert remote.url == "https://example.com/mcp" and remote.auth is None
    with pytest.raises(ValueError, match="DATAPREP_TEST_TOKEN"):
        transport_for(servers["secured"])
    monkeypatch.setenv("DATAPREP_TEST_TOKEN", "abc")
    assert transport_for(servers["secured"]).auth is not None
    with pytest.raises(FileNotFoundError):
        load_servers(tmp_path / "missing.json")
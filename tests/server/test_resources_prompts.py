import json

import pytest
from fastmcp import Client
from mcp_types import PromptReference, ResourceTemplateReference

from dataprep_mcp.server.app import mcp


async def _load(client, path) -> str:
    result = await client.call_tool("load_dataset", {"path": str(path)})
    return result.structured_content["dataset_id"]


# ---------- Resource links ----------

async def test_load_returns_resource_links(messy_csv):
    async with Client(mcp) as client:
        result = await client.call_tool("load_dataset", {"path": str(messy_csv)})

    dataset_id = result.structured_content["dataset_id"]
    links = [str(block.uri) for block in result.content if block.type == "resource_link"]
    assert f"dataset://{dataset_id}/profile" in links
    assert result.structured_content["resources"]["quality"] == f"dataset://{dataset_id}/quality"


# ---------- Resources ----------

async def test_read_profile_resource(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        contents = await client.read_resource(f"dataset://{dataset_id}/profile")

    assert contents[0].mime_type == "application/json"
    assert json.loads(contents[0].text)["rows"] == 12


async def test_column_resource(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        contents = await client.read_resource(f"dataset://{dataset_id}/columns/age")
    assert json.loads(contents[0].text)["name"] == "age"


async def test_unknown_column_resource_errors(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        with pytest.raises(Exception, match="Unknown columns"):
            await client.read_resource(f"dataset://{dataset_id}/columns/nope")


async def test_sample_resource_respects_rows(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        contents = await client.read_resource(f"dataset://{dataset_id}/sample?rows=3")
    assert len(contents[0].text.strip().splitlines()) == 4  # header + 3 rows


async def test_datasets_list_includes_loaded_dataset(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        contents = await client.read_resource("datasets://list")
    assert dataset_id in {d["dataset_id"] for d in json.loads(contents[0].text)}


async def test_resource_templates_are_listed():
    async with Client(mcp) as client:
        templates = {t.uri_template for t in await client.list_resource_templates()}
    assert "dataset://{dataset_id}/profile" in templates


# ---------- Prompts ----------

async def test_prompts_are_listed():
    async with Client(mcp) as client:
        names = {p.name for p in await client.list_prompts()}
    assert {"analyze_new_dataset", "explain_quality_issues", "investigate_column"} <= names


async def test_get_prompt_renders_arguments():
    async with Client(mcp) as client:
        result = await client.get_prompt("analyze_new_dataset", {"path": "E:/data/x.csv"})
    text = result.messages[0].content.text
    assert "E:/data/x.csv" in text and "load_dataset" in text


# ---------- Completions ----------

async def test_complete_dataset_id(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        completion = await client.complete(
            PromptReference(name="explain_quality_issues"),
            {"name": "dataset_id", "value": "ds_"},
        )
    assert dataset_id in completion.values


async def test_complete_column_uses_dataset_from_context(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        completion = await client.complete(
            PromptReference(name="investigate_column"),
            {"name": "column", "value": "a"},
            context_arguments={"dataset_id": dataset_id},
        )
    assert completion.values == ["age"]


async def test_complete_column_in_resource_template(messy_csv):
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        completion = await client.complete(
            ResourceTemplateReference(uri="dataset://{dataset_id}/columns/{column}"),
            {"name": "column", "value": "ci"},
            context_arguments={"dataset_id": dataset_id},
        )
    assert completion.values == ["city"]
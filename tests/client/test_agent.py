import json

from dataprep_mcp.client.agent import (
    Reply,
    ToolCall,
    result_text,
    run_agent,
    tool_specs,
)


class ScriptedLLM:
    """Stands in for a real model: asks for tools in a fixed order, then answers."""

    def __init__(self, steps) -> None:
        self.steps = steps  # functions: messages -> Reply
        self.seen_tools: list[str] = []
        self.seen_results: list[dict] = []

    async def respond(self, system, messages, tools):
        self.seen_tools = [t["name"] for t in tools]
        last = messages[-1]["content"]
        if isinstance(last, list):
            self.seen_results.extend(last)
        return self.steps.pop(0)(messages)


def _call(name, arguments, call_id="c1"):
    return Reply(text="", tool_calls=[ToolCall(call_id, name, arguments)],
                 content=[{"type": "tool_use", "id": call_id, "name": name, "input": arguments}])


def _answer(text):
    return Reply(text=text, content=[{"type": "text", "text": text}])


def _dataset_id(messages):
    return json.loads(messages[-1]["content"][0]["content"].splitlines()[-1])["dataset_id"]


async def _never(tool, arguments):
    return False


async def test_agent_uses_tools_and_answers(make_hub, messy_csv):
    llm = ScriptedLLM([
        lambda m: _call("dataprep_load_dataset", {"path": str(messy_csv)}),
        lambda m: _call("dataprep_assess_quality", {"dataset_id": _dataset_id(m)}, "c2"),
        lambda m: _answer("The data has duplicates and missing ages."),
    ])
    async with make_hub() as hub:
        answer = await run_agent(hub, "How clean is my data?", llm, _never, say=lambda _: None)

    assert answer == "The data has duplicates and missing ages."
    assert "dataprep_get_dashboard_data" not in llm.seen_tools  # app-only: hidden from the model
    assert "notes_add_note" in llm.seen_tools                   # both servers are offered
    assert "DUPLICATE_ROWS" in llm.seen_results[-1]["content"]


async def test_tools_that_change_things_need_the_users_ok(make_hub):
    llm = ScriptedLLM([
        lambda m: _call("notes_add_note", {"text": "hi"}),
        lambda m: _answer("ok"),
    ])
    async with make_hub() as hub:
        await run_agent(hub, "Save a note", llm, _never, say=lambda _: None)
    assert llm.seen_results[0]["is_error"] is True
    assert "declined" in llm.seen_results[0]["content"]


async def test_unknown_and_app_only_tools_are_refused(make_hub):
    llm = ScriptedLLM([
        lambda m: _call("dataprep_get_dashboard_data", {"dataset_id": "x"}),
        lambda m: _answer("done"),
    ])
    async with make_hub() as hub:
        await run_agent(hub, "q", llm, _never, say=lambda _: None)
    assert "Unknown tool" in llm.seen_results[0]["content"]


async def test_tool_specs_and_result_text(make_hub, messy_csv):
    async with make_hub() as hub:
        tools = await hub.tools()
        specs = {s["name"]: s for s in tool_specs(tools)}
        result = await hub.call("dataprep_load_dataset", {"path": str(messy_csv)})
    assert specs["dataprep_load_dataset"]["input_schema"]["properties"]["path"]
    text = result_text(result)
    assert "[resource] dataset://" in text and '"rows": 12' in text
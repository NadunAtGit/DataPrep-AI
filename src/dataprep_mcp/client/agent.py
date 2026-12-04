"""A minimal AI host: an LLM that uses MCP tools to answer a question.

This is what Claude Desktop, VS Code and other hosts do for you:
1. Collect the tools from every connected server and describe them to the model.
2. Hide tools meant only for app UIs (MCP Apps visibility ["app"]).
3. When the model asks for a tool, call it on the right server and return the result.
4. Ask the user before running any tool that is not marked read-only.
5. Repeat until the model answers in text.

The model is behind a small interface, so the loop can be tested with a fake.
AnthropicLLM is the real one; it needs `pip install anthropic` and ANTHROPIC_API_KEY.
"""

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import mcp_types
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from dataprep_mcp.client.hub import Hub, is_model_visible, is_read_only

MAX_STEPS = 12
MAX_RESULT_CHARS = 20_000
DEFAULT_MODEL = os.environ.get("DATAPREP_AGENT_MODEL", "claude-sonnet-5-5")

Approve = Callable[[str, dict[str, Any]], Awaitable[bool]]
Say = Callable[[str], None]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    content: list[dict[str, Any]] = field(default_factory=list)  # to append to the history


class LLM(Protocol):
    async def respond(self, system: str, messages: list[dict[str, Any]],
                      tools: list[dict[str, Any]]) -> Reply: ...


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 4096) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("Agent mode needs the Anthropic SDK: pip install anthropic") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Agent mode needs the ANTHROPIC_API_KEY environment variable.")
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.max_tokens = max_tokens

    async def respond(self, system, messages, tools) -> Reply:
        response = await self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            tools=tools, messages=messages,
        )
        content = [block.model_dump(exclude_none=True) for block in response.content]
        return Reply(
            text="".join(b["text"] for b in content if b["type"] == "text"),
            tool_calls=[ToolCall(b["id"], b["name"], b["input"])
                        for b in content if b["type"] == "tool_use"],
            content=content,
        )


def tool_specs(tools: dict[str, mcp_types.Tool]) -> list[dict[str, Any]]:
    """MCP tool definitions in the shape the model API expects."""
    return [
        {"name": name, "description": tool.description or "", "input_schema": tool.input_schema}
        for name, tool in tools.items()
        if is_model_visible(tool)
    ]


def result_text(result: Any) -> str:
    """Turn a tool result into text for the model: text, links and structured data."""
    parts = []
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        elif block.type == "resource_link":
            parts.append(f"[resource] {block.uri} ({block.description or block.name})")
    if result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, default=str))
    text = "\n".join(parts) or "(no content)"
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "\n...(truncated: read the linked resources for detail)"
    return text


def system_prompt(hub: Hub) -> str:
    lines = ["You help the user analyse data using tools from these MCP servers."]
    for server in hub.servers():
        if server.instructions:
            lines.append(f"\nServer '{server.name}': {server.instructions}")
    lines.append("\nTool names start with their server name. Use only facts from tool results.")
    return "\n".join(lines)


async def run_agent(hub: Hub, question: str, llm: LLM, approve: Approve,
                    say: Say = print, max_steps: int = MAX_STEPS) -> str:
    tools = await hub.tools()
    specs = tool_specs(tools)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    system = system_prompt(hub)

    for _ in range(max_steps):
        reply = await llm.respond(system, messages, specs)
        messages.append({"role": "assistant", "content": reply.content})
        if not reply.tool_calls:
            return reply.text

        results = []
        for call in reply.tool_calls:
            tool = tools.get(call.name)
            if tool is None or not is_model_visible(tool):
                content, is_error = f"Unknown tool '{call.name}'.", True
            elif not is_read_only(tool) and not await approve(call.name, call.arguments):
                content, is_error = "The user declined this tool call.", True
            else:
                say(f"  -> {call.name} {json.dumps(call.arguments)}")
                try:
                    result = await hub.call(call.name, call.arguments)
                    content, is_error = result_text(result), result.is_error
                except (ToolError, MCPError) as exc:  # report it; let the model recover
                    content, is_error = str(exc), True
            results.append({"type": "tool_result", "tool_use_id": call.id,
                            "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return f"Stopped after {max_steps} steps without a final answer."
"""One client per MCP server, combined into a single hub.

Each server keeps its own connection, session, capabilities and protocol
version. Tools from all servers are listed under "<server>_<tool>" names and
each call is routed to the server that owns the tool (FastMCP's ClientGroup).
Resources and prompts are addressed per server.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Self

import mcp_types
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.group import ClientGroup
from fastmcp.client.progress import ProgressHandler

from dataprep_mcp.client.config import transport_for
from dataprep_mcp.client.forms import fill_form

FormFiller = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any] | None]]
NotificationHandler = Callable[[str, Any], None]


async def terminal_form(message: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    # input() blocks, so run the form in a thread while the connection stays alive.
    return await asyncio.to_thread(fill_form, message, schema)


def _elicitation_handler(form: FormFiller):
    async def handle(message, response_type, params, context):
        schema = getattr(params, "requested_schema", None) or {"type": "object", "properties": {}}
        answers = await form(message, schema)
        return ElicitResult(action="decline") if answers is None else answers
    return handle


def _message_handler(server: str, on_notification: NotificationHandler):
    async def handle(message):
        if isinstance(message, Exception):
            on_notification(server, message)
        else:
            method = getattr(message, "method", None) or type(message).__name__
            on_notification(server, method)
    return handle


def make_client(transport: Any, server: str, form: FormFiller = terminal_form,
                on_notification: NotificationHandler | None = None) -> Client:
    """A client that can answer server forms. Declaring an elicitation handler is
    what tells the server this client supports forms (its capability)."""
    return Client(
        transport,
        elicitation_handler=_elicitation_handler(form),
        message_handler=_message_handler(server, on_notification) if on_notification else None,
    )


@dataclass
class ServerInfo:
    name: str
    implementation: str
    protocol_version: str | None
    capabilities: list[str]
    instructions: str | None


def is_model_visible(tool: mcp_types.Tool) -> bool:
    """False for tools meant only for an app's UI (MCP Apps visibility: ["app"])."""
    visibility = ((tool.meta or {}).get("ui") or {}).get("visibility")
    return not visibility or "model" in visibility


def is_read_only(tool: mcp_types.Tool) -> bool:
    return bool(tool.annotations and tool.annotations.read_only_hint)


class Hub:
    def __init__(self, clients: dict[str, Client]) -> None:
        self.clients = clients
        self.group = ClientGroup(clients)
        self._tools: dict[str, mcp_types.Tool] = {}

    @classmethod
    def from_config(cls, servers: dict[str, dict[str, Any]], form: FormFiller = terminal_form,
                    on_notification: NotificationHandler | None = None) -> "Hub":
        return cls({
            name: make_client(transport_for(spec), name, form, on_notification)
            for name, spec in servers.items()
        })

    async def __aenter__(self) -> Self:
        await self.group.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.group.__aexit__(*exc)

    # ---------- Discovery ----------

    def servers(self) -> list[ServerInfo]:
        infos = []
        for name, client in self.clients.items():
            caps = client.server_capabilities
            offered = [c for c in ("tools", "resources", "prompts", "completions")
                       if caps is not None and getattr(caps, c, None) is not None]
            impl = client.server_info
            infos.append(ServerInfo(
                name=name,
                implementation=f"{impl.name} {impl.version}" if impl else "unknown",
                protocol_version=client.protocol_version,
                capabilities=offered + sorted((caps.extensions or {}) if caps else {}),
                instructions=client.instructions,
            ))
        return infos

    async def tools(self) -> dict[str, mcp_types.Tool]:
        """All tools, keyed by their "<server>_<tool>" name."""
        self._tools = {tool.name: tool for tool in await self.group.list_tools()}
        return self._tools

    async def server_of(self, tool_name: str) -> str:
        return (await self.group.resolve_tool(tool_name)).server_name

    async def resources(self) -> dict[str, list[Any]]:
        return {name: await c.list_resources() for name, c in self._capable("resources")}

    async def templates(self) -> dict[str, list[Any]]:
        return {name: await c.list_resource_templates() for name, c in self._capable("resources")}

    async def prompts(self) -> dict[str, list[Any]]:
        return {name: await c.list_prompts() for name, c in self._capable("prompts")}

    def _capable(self, capability: str) -> list[tuple[str, Client]]:
        return [(n, c) for n, c in self.clients.items()
                if c.server_capabilities is not None
                and getattr(c.server_capabilities, capability, None) is not None]

    # ---------- Use ----------

    async def call(self, name: str, arguments: dict[str, Any] | None = None,
                   progress: ProgressHandler | None = None):
        return await self.group.call_tool(name, arguments or {}, progress_handler=progress,
                                          raise_on_error=False)

    async def read(self, server: str, uri: str):
        return await self._client(server).read_resource(uri)

    async def prompt(self, server: str, name: str, arguments: dict[str, Any] | None = None):
        return await self._client(server).get_prompt(name, arguments or {})

    def _client(self, server: str) -> Client:
        try:
            return self.clients[server]
        except KeyError:
            raise KeyError(f"Unknown server '{server}'. Servers: {list(self.clients)}") from None
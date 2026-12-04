"""An interactive MCP client: connect to several servers and use them by hand,
or let an LLM use them for you (the 'ask' command).

Run:  dataprep-client            (reads mcp_servers.json in the current folder)
      dataprep-client --config other.json --trace
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from dataprep_mcp.client.config import DEFAULT_CONFIG, load_servers
from dataprep_mcp.client.hub import Hub, is_model_visible, is_read_only

HELP = """Commands
  servers                         connected servers, protocol versions, capabilities
  tools [server]                  tools (R = read-only, W = changes something, A = app-only)
  call <tool> [json]              call a tool, e.g. call dataprep_get_overview {"dataset_id": "ds_1"}
  resources | templates           resources and resource templates per server
  read <server> <uri>             read a resource, e.g. read dataprep dataset://ds_1/quality
  prompts                         prompts per server
  prompt <server> <name> [json]   show a prompt's messages
  ask <question>                  let an LLM use the tools (needs ANTHROPIC_API_KEY)
  trace on|off                    show notifications from servers
  help | quit"""

PREVIEW_CHARS = 1500


class Shell:
    def __init__(self, hub: Hub, say=print, ask=input) -> None:
        self.hub = hub
        self.say = say
        self.ask = ask
        self.trace = False

    def on_notification(self, server: str, message: Any) -> None:
        if self.trace:
            self.say(f"  [{server}] {message}")

    async def progress(self, progress: float, total: float | None, message: str | None) -> None:
        share = f"{progress / total * 100:5.1f}%" if total else f"{progress:g}"
        self.say(f"  [{share}] {message or ''}")

    # ---------- commands ----------

    async def cmd_servers(self, _: list[str]) -> None:
        for s in self.hub.servers():
            self.say(f"{s.name}: {s.implementation} | protocol {s.protocol_version} | "
                     f"{', '.join(s.capabilities)}")

    async def cmd_tools(self, args: list[str]) -> None:
        for name, tool in (await self.hub.tools()).items():
            server = await self.hub.server_of(name)
            if args and server != args[0]:
                continue
            flags = ("R" if is_read_only(tool) else "W") + ("" if is_model_visible(tool) else "A")
            summary = (tool.description or "").strip().splitlines()[0] if tool.description else ""
            self.say(f"  [{flags:<2}] {name}: {summary}")

    async def cmd_call(self, args: list[str]) -> None:
        if not args:
            raise ValueError("Usage: call <tool> [json arguments]")
        arguments = json.loads(" ".join(args[1:])) if len(args) > 1 else {}
        result = await self.hub.call(args[0], arguments, progress=self.progress)
        self._show_result(result)

    def _show_result(self, result: Any) -> None:
        if result.is_error:
            self.say("ERROR:")
        for block in result.content:
            if block.type == "text":
                self.say(block.text)
            elif block.type == "resource_link":
                self.say(f"  link: {block.uri}  ({block.description or block.name})")
        if result.structured_content is not None:
            data = json.dumps(result.structured_content, indent=2, default=str)
            more = f"\n  ... ({len(data):,} characters in total)" if len(data) > PREVIEW_CHARS else ""
            self.say(data[:PREVIEW_CHARS] + more)

    async def cmd_resources(self, _: list[str]) -> None:
        for server, items in (await self.hub.resources()).items():
            for r in items:
                self.say(f"  {server}: {r.uri}  ({r.mime_type or '?'})")

    async def cmd_templates(self, _: list[str]) -> None:
        for server, items in (await self.hub.templates()).items():
            for t in items:
                self.say(f"  {server}: {t.uri_template}")

    async def cmd_read(self, args: list[str]) -> None:
        if len(args) != 2:
            raise ValueError("Usage: read <server> <uri>")
        for content in await self.hub.read(args[0], args[1]):
            text = getattr(content, "text", None)
            self.say(f"({content.mime_type})")
            if text is None:
                self.say("(binary content)")
            else:
                more = f"\n  ... ({len(text):,} characters)" if len(text) > PREVIEW_CHARS else ""
                self.say(text[:PREVIEW_CHARS] + more)

    async def cmd_prompts(self, _: list[str]) -> None:
        for server, items in (await self.hub.prompts()).items():
            for p in items:
                names = ", ".join(a.name + ("" if a.required else "?") for a in p.arguments or [])
                self.say(f"  {server}: {p.name}({names}) - {p.description or ''}")

    async def cmd_prompt(self, args: list[str]) -> None:
        if len(args) < 2:
            raise ValueError("Usage: prompt <server> <name> [json arguments]")
        arguments = json.loads(" ".join(args[2:])) if len(args) > 2 else {}
        result = await self.hub.prompt(args[0], args[1], arguments)
        for message in result.messages:
            self.say(f"[{message.role}] {getattr(message.content, 'text', message.content)}")

    async def cmd_ask(self, args: list[str]) -> None:
        from dataprep_mcp.client.agent import AnthropicLLM, run_agent

        if not args:
            raise ValueError("Usage: ask <question>")
        llm = AnthropicLLM()
        answer = await run_agent(self.hub, " ".join(args), llm, self.approve, say=self.say)
        self.say("\n" + answer)

    async def approve(self, tool: str, arguments: dict[str, Any]) -> bool:
        question = f"\nAllow {tool} {json.dumps(arguments)}? It may change something. [y/N] "
        answer = await asyncio.to_thread(self.ask, question)
        return answer.strip().lower() in ("y", "yes")

    async def cmd_trace(self, args: list[str]) -> None:
        self.trace = bool(args) and args[0] == "on"
        self.say(f"Trace {'on' if self.trace else 'off'}.")

    async def cmd_help(self, _: list[str]) -> None:
        self.say(HELP)

    # ---------- dispatch ----------

    async def handle(self, line: str) -> bool:
        """Run one command line. Returns False when the user wants to quit."""
        line = line.strip()
        if not line:
            return True
        command, _, rest = line.partition(" ")
        if command in ("quit", "exit"):
            return False
        handler = getattr(self, f"cmd_{command}", None)
        if handler is None:
            self.say(f"Unknown command '{command}'. Type 'help'.")
            return True
        # 'ask' takes free text; 'call' and 'prompt' end with free-form JSON.
        if command == "ask":
            args = [rest] if rest else []
        elif command == "call":
            args = rest.split(" ", 1)
        elif command == "prompt":
            args = rest.split(" ", 2)
        else:
            args = rest.split()
        try:
            await handler([a for a in args if a])
        except (ToolError, MCPError, KeyError, ValueError, RuntimeError) as exc:
            self.say(f"Error: {exc}")
        return True


async def run(config: Path, trace: bool) -> None:
    shell: Shell | None = None

    def relay(server: str, message: Any) -> None:
        if shell is not None:
            shell.on_notification(server, message)

    hub = Hub.from_config(load_servers(config), on_notification=relay)
    async with hub:
        shell = Shell(hub)
        shell.trace = trace
        await shell.cmd_servers([])
        shell.say("Type 'help' for commands.")
        while True:
            try:
                line = await asyncio.to_thread(input, "\nmcp> ")
            except EOFError:
                break
            if not await shell.handle(line):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive client for MCP servers")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--trace", action="store_true", help="show notifications from servers")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.config, args.trace))
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
"""Read an MCP server config file (the same format Claude Desktop uses)."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from fastmcp.client.transports import StdioTransport

DEFAULT_CONFIG = Path("mcp_servers.json")
WINDOWS_SCRIPTS = {"npx": "npx.cmd", "npm": "npm.cmd"}  # Node launchers are .cmd files on Windows


def load_servers(path: Path = DEFAULT_CONFIG) -> dict[str, dict[str, Any]]:
    """Return the "mcpServers" section of a config file."""
    if not path.exists():
        raise FileNotFoundError(f"No server config at {path}. Create one (see mcp_servers.json).")
    servers = json.loads(path.read_text(encoding="utf-8")).get("mcpServers", {})
    if not servers:
        raise ValueError(f"{path} has no servers under 'mcpServers'.")
    return servers


def transport_for(spec: dict[str, Any]) -> StdioTransport | str:
    """A stdio transport for a command, or the URL for a remote (HTTP) server."""
    if "url" in spec:
        return spec["url"]
    command = spec["command"]
    if command == "python":
        command = sys.executable  # the Python running this client, so the venv is used
    elif os.name == "nt":
        command = WINDOWS_SCRIPTS.get(command, command)
    # Pass the full environment: a server started without PATH cannot find anything.
    env = {**os.environ, **spec.get("env", {})}
    return StdioTransport(command=command, args=spec.get("args", []), env=env, cwd=spec.get("cwd"))
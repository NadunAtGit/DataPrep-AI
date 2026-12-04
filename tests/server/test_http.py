"""The server over real Streamable HTTP with token authentication."""

import os
import socket
import subprocess
import sys
import time

import httpx2 as httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from dataprep_mcp.auth_cli import make_token, write_keys


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path, messy_csv):
    """Start `python -m dataprep_mcp --transport http` exactly as a user would."""
    private, public = write_keys(tmp_path / "keys")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "DATAPREP_AUTH_PUBLIC_KEY_FILE": str(public),
        "DATAPREP_ALLOWED_DIRS": str(messy_csv.parent),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "dataprep_mcp", "--transport", "http", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(200):  # wait until the server answers (up to ~20 s)
            if process.poll() is not None:
                pytest.fail(f"Server exited: {process.stderr.read().decode()}")
            try:
                httpx.get(f"{base}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        yield {"url": f"{base}/mcp", "base": base, "key": private, "csv": messy_csv}
    finally:
        process.terminate()
        process.wait(timeout=10)


async def test_health_needs_no_token(server):
    async with httpx.AsyncClient() as http:
        response = await http.get(f"{server['base']}/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


async def test_requests_without_token_are_rejected(server):
    async with httpx.AsyncClient() as http:
        response = await http.post(server["url"], json={})
    assert response.status_code == 401
    with pytest.raises(Exception):  # noqa: B017 - connection refused by the server
        async with Client(server["url"]) as client:
            await client.list_tools()


async def test_datasets_are_private_to_each_user(server):
    alice = make_token(server["key"], "alice")
    bob = make_token(server["key"], "bob")

    async with Client(server["url"], auth=alice) as client:
        loaded = await client.call_tool("load_dataset", {"path": str(server["csv"])})
        dataset_id = loaded.structured_content["dataset_id"]
        overview = await client.call_tool("get_overview", {"dataset_id": dataset_id})
        assert overview.structured_content["rows"] > 0

    async with Client(server["url"], auth=bob) as client:
        with pytest.raises(ToolError, match="Unknown dataset_id"):
            await client.call_tool("get_overview", {"dataset_id": dataset_id})
        listing = await client.read_resource("datasets://list")
        assert dataset_id not in listing[0].text

    async with Client(server["url"], auth=alice) as client:  # still there for alice
        listing = await client.read_resource("datasets://list")
        assert dataset_id in listing[0].text
"""Watch progress, caching and server-side timeouts from a real stdio client.

Usage:
  python client/progress_demo.py data/big_orders.csv
  python client/progress_demo.py data/big_orders.csv --analysis-timeout 2
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError


async def show_progress(progress: float, total: float | None, message: str | None) -> None:
    if total:
        print(f"  [{progress / total * 100:5.1f}%] {message or ''}")
    else:
        print(f"  [{progress}] {message or ''}")


async def timed_call(client: Client, label: str, tool: str, arguments: dict):
    print(f"\n{label}")
    start = time.perf_counter()
    try:
        result = await client.call_tool(tool, arguments, progress_handler=show_progress)
        print(f"  done in {time.perf_counter() - start:.1f}s")
        return result
    except (ToolError, MCPError) as exc:  # tool failed, or a protocol-level error
        print(f"  stopped after {time.perf_counter() - start:.1f}s: {exc}")
        return None


async def main(path: Path, analysis_timeout: float | None) -> None:
    env = {**os.environ, "DATAPREP_ALLOWED_DIRS": str(path.parent)}
    if analysis_timeout is not None:
        env["DATAPREP_ANALYSIS_TIMEOUT"] = str(analysis_timeout)

    transport = StdioTransport(command=sys.executable, args=["-m", "dataprep_mcp"], env=env)
    async with Client(transport) as client:
        loaded = await timed_call(client, "Loading", "load_dataset", {"path": str(path)})
        if loaded is None:
            return
        dataset_id = loaded.structured_content["dataset_id"]

        result = await timed_call(
            client, "Assessing quality (first call)", "assess_quality", {"dataset_id": dataset_id}
        )
        if result is not None:
            print(f"  quality score: {result.structured_content['quality_score']}")
            await timed_call(
                client, "Assessing quality (second call, cached)", "assess_quality",
                {"dataset_id": dataset_id},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--analysis-timeout", type=float, default=None)
    args = parser.parse_args()
    asyncio.run(main(args.path.resolve(), args.analysis_timeout))
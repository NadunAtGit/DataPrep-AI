"""Build a dashboard through the MCP server and open it in your browser.

Usage:
  python client/dashboard_demo.py examples/sample_customers.csv
  python client/dashboard_demo.py data/big_orders.csv --target returned --clean
"""

import argparse
import asyncio
import os
import sys
import webbrowser
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def main(path: Path, target: str | None, clean: bool, open_browser: bool) -> None:
    env = {
        **os.environ,
        "DATAPREP_ALLOWED_DIRS": str(path.parent),
        "DATAPREP_REPORTS_DIR": str(path.parent / "reports"),
    }
    transport = StdioTransport(command=sys.executable, args=["-m", "dataprep_mcp"], env=env)
    async with Client(transport) as client:
        loaded = await client.call_tool("load_dataset", {"path": str(path)})
        dataset_id = loaded.structured_content["dataset_id"]

        if target:
            await client.call_tool("set_target", {"dataset_id": dataset_id, "column": target})
        if clean:
            # This client has no approval form, so it confirms the operations itself.
            # That is only acceptable here because you asked for it with --clean.
            plan = await client.call_tool("recommend_preprocessing", {"dataset_id": dataset_id})
            ids = [op["id"] for op in plan.structured_content["cleaning"]]
            applied = await client.call_tool(
                "apply_preprocessing",
                {"dataset_id": dataset_id, "confirmed_operation_ids": ids},
            )
            dataset_id = applied.structured_content["new_dataset_id"]
            print(f"Applied {len(ids)} cleaning operations -> {dataset_id}")

        shown = await client.call_tool("show_dashboard", {"dataset_id": dataset_id})
        print(shown.content[0].text)

        exported = await client.call_tool("export_dashboard", {"dataset_id": dataset_id})
        report = Path(exported.structured_content["path"])
        print(exported.structured_content["message"])
        if open_browser:
            webbrowser.open(report.as_uri())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--target", default=None)
    parser.add_argument("--clean", action="store_true", help="apply all recommended cleaning first")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    asyncio.run(main(args.path.resolve(), args.target, args.clean, not args.no_open))
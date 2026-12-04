"""Play the user: approve preprocessing in your terminal.

Usage: python client/approval_demo.py examples/sample_customers.csv --target churned
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import StdioTransport


async def approval_form(message, response_type, params, context):
    """Called when the server needs the user's input. Shows the form in the terminal."""
    print("\n" + "=" * 70 + "\nAPPROVAL REQUESTED BY THE SERVER\n" + "=" * 70)
    print(message)
    options = params.requested_schema["properties"]["value"]["items"]["anyOf"]
    print()
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option['title']}")
    answer = await asyncio.to_thread(
        input, "\nNumbers to approve (e.g. 1,3), 'all', or 'no' to decline: "
    )
    answer = answer.strip().lower()
    if answer in ("no", "n", ""):
        return ElicitResult(action="decline")
    if answer == "all":
        return {"value": [option["const"] for option in options]}
    picked = {int(n) for n in answer.replace(" ", "").split(",") if n.isdigit()}
    return {"value": [o["const"] for i, o in enumerate(options, start=1) if i in picked]}


async def main(path: Path, target: str | None) -> None:
    env = {**os.environ, "DATAPREP_ALLOWED_DIRS": str(path.parent)}
    transport = StdioTransport(command=sys.executable, args=["-m", "dataprep_mcp"], env=env)
    async with Client(transport, elicitation_handler=approval_form) as client:
        print(f"Connected using MCP {client.protocol_version}")
        loaded = await client.call_tool("load_dataset", {"path": str(path)})
        dataset_id = loaded.structured_content["dataset_id"]
        print(f"Loaded {dataset_id}")

        if target:
            analysis = await client.call_tool(
                "set_target", {"dataset_id": dataset_id, "column": target}
            )
            print(f"Target '{target}': {analysis.structured_content['suggested_task']}")

        plan = (await client.call_tool(
            "recommend_preprocessing", {"dataset_id": dataset_id}
        )).structured_content
        print("\nModel pipeline steps (applied later, at training time):")
        for step in plan["pipeline"]:
            print(f"  - {step['step']}: {', '.join(step['columns'])}")

        result = (await client.call_tool(
            "apply_preprocessing", {"dataset_id": dataset_id}
        )).structured_content
        print(f"\nStatus: {result['status']}\n{result['message']}")
        if result["status"] == "applied":
            before, after = result["before"], result["after"]
            print(f"Rows {before['rows']} -> {after['rows']}, "
                  f"columns {before['columns']} -> {after['columns']}, "
                  f"duplicates {before['duplicate_rows']} -> {after['duplicate_rows']}")
            for step in result["steps"]:
                print(f"  {step['id']}: {step['details']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    asyncio.run(main(args.path.resolve(), args.target))
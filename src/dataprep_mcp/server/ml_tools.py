"""ML recommendation tool.

The recommendations are rule-based and come with their reasons. There is no
LLM call on the server: the client's own model explains the structured result
to the user (see the explain_ml_recommendation prompt). This replaces the
server-side "sampling" approach, which the 2026-07-28 MCP spec deprecated.
"""

from typing import Annotated

import anyio
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from dataprep_mcp.schemas.ml import MLRecommendation
from dataprep_mcp.server import views
from dataprep_mcp.server.session import DatasetEntry, store
from dataprep_mcp.server.tools import ANALYSIS_TIMEOUT_SECONDS, READ_ONLY, DatasetIdArg

TargetArg = Annotated[
    str | None,
    Field(description="Column to predict. Omit to use the target set with set_target; "
                      "with no target at all, clustering is recommended."),
]


def _get_entry(dataset_id: str) -> DatasetEntry:
    try:
        return store.get(dataset_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc


def register_ml_tools(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def recommend_ml_approach(
        dataset_id: DatasetIdArg, target: TargetArg = None
    ) -> MLRecommendation:
        """Recommend an ML task, algorithms, evaluation metrics and a validation plan.

        Rule-based, with a reason for every recommendation. Also checks for data
        leakage (features that give away the answer). dataset_facts are measured;
        everything else is a suggestion to confirm with the user.
        """
        entry = _get_entry(dataset_id)
        try:
            return await anyio.to_thread.run_sync(views.ml_recommendation, entry, target)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
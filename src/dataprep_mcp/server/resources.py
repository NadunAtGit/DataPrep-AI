"""MCP resources: read-only views of loaded datasets, addressed by URI."""

import json

from fastmcp import FastMCP
from fastmcp.exceptions import ResourceError

from dataprep_mcp.server import views
from dataprep_mcp.server.session import DatasetEntry, store

MAX_SAMPLE_ROWS = 100


def _entry(dataset_id: str) -> DatasetEntry:
    try:
        return store.get(dataset_id)
    except KeyError as exc:
        raise ResourceError(str(exc)) from exc


def register_resources(mcp: FastMCP) -> None:
    @mcp.resource(
        "datasets://list",
        name="loaded_datasets",
        description="Datasets loaded in this session, with their resource URIs",
        mime_type="application/json",
    )
    def loaded_datasets() -> str:
        return json.dumps(
            [
                {
                    "dataset_id": e.dataset_id,
                     "version": e.version,
                    "created_from": e.parent_id,
                    "target": e.target,
                    "file_name": e.path.name,
                    "rows": len(e.df),
                    "columns": e.df.shape[1],
                    "loaded_at": e.loaded_at.isoformat(),
                    "resources": views.resource_uris(e.dataset_id),
                }
                for e in store.entries()
            ],
            indent=2,
        )

    @mcp.resource(
        "dataset://{dataset_id}/overview",
        name="dataset_overview",
        description="Shape, column types, missing values and sample rows",
        mime_type="application/json",
    )
    def dataset_overview(dataset_id: str) -> str:
        return views.overview(_entry(dataset_id)).model_dump_json(indent=2)

    @mcp.resource(
        "dataset://{dataset_id}/profile",
        name="dataset_profile",
        description="Full per-column profile of a dataset (can be large)",
        mime_type="application/json",
    )
    def dataset_profile(dataset_id: str) -> str:
        return views.profile(_entry(dataset_id)).model_dump_json(indent=2)

    @mcp.resource(
        "dataset://{dataset_id}/quality",
        name="dataset_quality",
        description="Data quality issues with plain-language explanations",
        mime_type="application/json",
    )
    def dataset_quality(dataset_id: str) -> str:
        return views.quality_report(_entry(dataset_id)).model_dump_json(indent=2)

    @mcp.resource(
        "dataset://{dataset_id}/columns/{column}",
        name="column_profile",
        description="Profile of a single column",
        mime_type="application/json",
    )
    def column_profile(dataset_id: str, column: str) -> str:
        try:
            return views.column_profile(_entry(dataset_id), column).model_dump_json(indent=2)
        except ValueError as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.resource(
        "dataset://{dataset_id}/sample{?rows}",
        name="dataset_sample",
        description=f"First rows of a dataset as CSV (rows: 1 to {MAX_SAMPLE_ROWS}, default 20)",
        mime_type="text/csv",
    )
    def dataset_sample(dataset_id: str, rows: int = 20) -> str:
        rows = max(1, min(rows, MAX_SAMPLE_ROWS))
        return _entry(dataset_id).df.head(rows).to_csv(index=False)

    @mcp.resource(
        "dataset://{dataset_id}/history",
        name="dataset_history",
        description="Version lineage and the preprocessing steps applied to reach it",
        mime_type="application/json",
    )
    def dataset_history(dataset_id: str) -> str:
        return json.dumps(views.history(_entry(dataset_id)), indent=2)
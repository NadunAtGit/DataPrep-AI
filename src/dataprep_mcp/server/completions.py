"""Argument completion for prompts and resource templates."""

from collections.abc import Iterator
from itertools import islice

import mcp_types

from dataprep_mcp.engine.loading import SUPPORTED_SUFFIXES
from dataprep_mcp.server.security import allowed_dirs
from dataprep_mcp.server.session import store

MAX_FILES_SCANNED = 1000
AUDIENCES = ["beginner", "expert"]


def _starting_with(values: list[str], prefix: str) -> list[str]:
    prefix = prefix.lower()
    return [v for v in values if v.lower().startswith(prefix)]


def _dataset_files() -> Iterator[str]:
    for folder in allowed_dirs():
        if not folder.is_dir():
            continue
        for path in islice(folder.rglob("*"), MAX_FILES_SCANNED):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                yield str(path)


def complete_argument(
    ref: mcp_types.PromptReference | mcp_types.ResourceTemplateReference,
    argument: mcp_types.CompletionArgument,
    context: mcp_types.CompletionContext | None,
) -> list[str] | None:
    name, value = argument.name, argument.value

    if name == "dataset_id":
        return _starting_with(store.list_ids(), value)

    if name in ("column", "target"):
        known = (context.arguments or {}) if context else {}
        dataset_id = known.get("dataset_id")
        if not dataset_id:
            return []
        try:
            entry = store.get(dataset_id)
        except KeyError:
            return []
        return _starting_with([str(c) for c in entry.df.columns], value)

    if name == "path":
        return sorted(p for p in _dataset_files() if value.lower() in p.lower())

    if name == "audience":
        return _starting_with(AUDIENCES, value)

    return None  # not an argument we complete
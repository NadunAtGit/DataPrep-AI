"""In-memory dataset store, scoped to the caller.

Over stdio there is one user (the process belongs to one client), so the
owner is None. Over HTTP with authentication, every dataset belongs to the
authenticated user (the token's subject): one user can never see, list or
complete another user's datasets, even with a valid dataset id.
"""

import os
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastmcp.server.dependencies import get_access_token


def max_datasets() -> int:
    """Datasets kept per user before the oldest is dropped (protects server memory)."""
    return int(os.environ.get("DATAPREP_MAX_DATASETS", "20"))


def current_owner() -> str | None:
    """The authenticated user for this request, or None (stdio / no auth)."""
    token = get_access_token()
    if token is None:
        return None
    return token.subject or token.client_id


@dataclass
class DatasetEntry:
    dataset_id: str
    path: Path
    df: pd.DataFrame
    owner: str | None = None
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # Results that are expensive to compute. Safe because a dataset never changes:
    # preprocessing creates a new version instead of editing this one.
    cache: dict[str, Any] = field(default_factory=dict)
    # Versioning: version 1 is the loaded file; each approved preprocessing run
    # creates a new entry that points back to the one it came from.
    version: int = 1
    parent_id: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    target: str | None = None


class DatasetStore:
    def __init__(self) -> None:
        self._items: dict[str, DatasetEntry] = {}

    def _mine(self) -> list[DatasetEntry]:
        owner = current_owner()
        return [e for e in self._items.values() if e.owner == owner]

    def add(self, path: Path, df: pd.DataFrame) -> DatasetEntry:
        dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
        entry = DatasetEntry(dataset_id=dataset_id, path=path, df=df, owner=current_owner())
        self._items[dataset_id] = entry
        mine = sorted(self._mine(), key=lambda e: e.loaded_at)
        for old in mine[: max(0, len(mine) - max_datasets())]:
            del self._items[old.dataset_id]  # drop the oldest beyond the limit
        return entry

    def add_version(
        self, parent: DatasetEntry, df: pd.DataFrame, steps: list[dict[str, Any]]
    ) -> DatasetEntry:
        entry = self.add(parent.path, df)
        entry.version = parent.version + 1
        entry.parent_id = parent.dataset_id
        entry.target = parent.target if parent.target in df.columns else None
        entry.history = [
            *parent.history,
            {
                "version": entry.version,
                "dataset_id": entry.dataset_id,
                "created_from": parent.dataset_id,
                "created_at": entry.loaded_at.isoformat(),
                "steps": steps,
            },
        ]
        return entry

    def get(self, dataset_id: str) -> DatasetEntry:
        entry = self._items.get(dataset_id)
        # Another user's dataset gets the same answer as a missing one: no hint it exists.
        if entry is None or entry.owner != current_owner():
            raise KeyError(f"Unknown dataset_id '{dataset_id}'. Call load_dataset first.")
        return entry

    def lineage(self, entry: DatasetEntry) -> list[DatasetEntry]:
        """All versions that share this entry's original file, oldest first."""
        mine = {e.dataset_id: e for e in self._mine()}

        def root_of(e: DatasetEntry) -> str:
            while e.parent_id is not None and e.parent_id in mine:
                e = mine[e.parent_id]
            return e.dataset_id

        root = root_of(entry)
        family = [e for e in mine.values() if root_of(e) == root]
        return sorted(family, key=lambda e: (e.version, e.loaded_at))

    def list_ids(self) -> list[str]:
        return [e.dataset_id for e in self._mine()]

    def entries(self) -> list[DatasetEntry]:
        return self._mine()


# One store per server process; entries are scoped to their owner.
store = DatasetStore()
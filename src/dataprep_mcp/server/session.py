import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class DatasetEntry:
    dataset_id: str
    path: Path
    df: pd.DataFrame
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

    def add(self, path: Path, df: pd.DataFrame) -> DatasetEntry:
        dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
        entry = DatasetEntry(dataset_id=dataset_id, path=path, df=df)
        self._items[dataset_id] = entry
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
        try:
            return self._items[dataset_id]
        except KeyError:
            raise KeyError(
                f"Unknown dataset_id '{dataset_id}'. Call load_dataset first."
            ) from None

    def lineage(self, entry: DatasetEntry) -> list[DatasetEntry]:
        """All versions that share this entry's original file, oldest first."""
        def root_of(e: DatasetEntry) -> str:
            while e.parent_id is not None and e.parent_id in self._items:
                e = self._items[e.parent_id]
            return e.dataset_id

        root = root_of(entry)
        family = [e for e in self._items.values() if root_of(e) == root]
        return sorted(family, key=lambda e: (e.version, e.loaded_at))
    
    def list_ids(self) -> list[str]:
        return list(self._items)

    def entries(self) -> list[DatasetEntry]:
        return list(self._items.values())


# With stdio, each client starts its own server process, so one store is enough for now.
store = DatasetStore()
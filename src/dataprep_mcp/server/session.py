import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
@dataclass
class DatasetEntry:
    dataset_id: str
    path: Path
    df: pd.DataFrame
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # Results that are expensive to compute. Safe because a dataset never changes:
    # in Phase 5, preprocessing creates a new version instead of editing this one.
    cache: dict[str, Any] = field(default_factory=dict)


class DatasetStore:
    def __init__(self) -> None:
        self._items: dict[str, DatasetEntry] = {}

    def add(self, path: Path, df: pd.DataFrame) -> DatasetEntry:
        dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
        entry = DatasetEntry(dataset_id=dataset_id, path=path, df=df)
        self._items[dataset_id] = entry
        return entry

    def get(self, dataset_id: str) -> DatasetEntry:
        try:
            return self._items[dataset_id]
        except KeyError:
            raise KeyError(
                f"Unknown dataset_id '{dataset_id}'. Call load_dataset first."
            ) from None

    def list_ids(self) -> list[str]:
        return list(self._items)

    def entries(self) -> list[DatasetEntry]:
        return list(self._items.values())

# With stdio, each client starts its own server process, so one store is enough for now.
store = DatasetStore()
from typing import Any

from pydantic import BaseModel, Field


class LoadResult(BaseModel):
    dataset_id: str
    file_name: str
    rows: int
    columns: int
    message: str


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int


class DatasetOverview(BaseModel):
    dataset_id: str
    file_name: str
    rows: int
    columns: int
    memory_mb: float
    column_info: list[ColumnInfo]
    sample: list[dict[str, Any]] = Field(default_factory=list)
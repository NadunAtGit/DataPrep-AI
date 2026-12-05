from typing import Any

from pydantic import BaseModel, Field


class LoadResult(BaseModel):
    dataset_id: str
    file_name: str
    rows: int
    columns: int
    message: str
    resources: dict[str, str] = Field(
        default_factory=dict,
        description="Resource URIs to read for details, keyed by kind",
    )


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


class DataExportResult(BaseModel):
    dataset_id: str
    version: int
    format: str
    path: str = Field(description="Where the file was written (on the server's machine)")
    rows: int
    columns: int
    bytes: int
    message: str
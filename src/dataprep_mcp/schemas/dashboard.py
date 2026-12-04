from typing import Any

from pydantic import BaseModel, Field

from dataprep_mcp.schemas.ml import MLRecommendation
from dataprep_mcp.schemas.profile import (
    ColumnKind,
    NumericStats,
    QualityIssue,
    TopValue,
)


class HistogramBin(BaseModel):
    start: float | None
    end: float | None = Field(description="Equal to start when the bar is a single value")
    count: int


class ColumnSummary(BaseModel):
    name: str
    kind: ColumnKind
    dtype: str
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float
    is_constant: bool
    looks_like_id: bool
    is_target: bool
    suggested_type: str | None = None
    numeric: NumericStats | None = None
    histogram: list[HistogramBin] = Field(default_factory=list)
    histogram_hidden_below: int = Field(
        default=0, description="Extreme low values left out of the histogram's view"
    )
    histogram_hidden_above: int = Field(
        default=0, description="Extreme high values left out of the histogram's view"
    )
    top_values: list[TopValue] = Field(default_factory=list)
    outlier_count: int = 0
    issue_codes: list[str] = Field(default_factory=list)


class VersionInfo(BaseModel):
    dataset_id: str
    version: int
    created_from: str | None
    rows: int
    columns: int
    is_current: bool


class DashboardData(BaseModel):
    """Everything the dashboard draws. Also readable by the model as plain data."""

    dataset_id: str
    file_name: str
    version: int
    target: str | None
    rows: int
    columns: int
    memory_mb: float
    duplicate_rows: int
    duplicate_pct: float
    missing_cells: int
    missing_cells_pct: float
    quality_score: int
    issue_counts: dict[str, int]
    issues: list[QualityIssue]
    column_kinds: dict[str, int]
    column_summaries: list[ColumnSummary]
    versions: list[VersionInfo]
    history: list[dict[str, Any]]
    ml: MLRecommendation | None = Field(
        default=None, description="ML recommendations, present once a target is set"
    )
    generated_at: str


class ExportResult(BaseModel):
    path: str = Field(description="Where the standalone HTML dashboard was written")
    bytes: int
    message: str

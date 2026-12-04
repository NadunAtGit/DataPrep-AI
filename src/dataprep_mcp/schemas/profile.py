from typing import Any, Literal

from pydantic import BaseModel, Field

ColumnKind = Literal["numeric", "categorical", "datetime", "boolean"]
Severity = Literal["high", "medium", "low"]


# ---------- Profiling ----------

class NumericStats(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    std: float | None = None
    median: float | None = None
    q1: float | None = None
    q3: float | None = None
    skew: float | None = None
    zeros: int = 0
    negatives: int = 0


class TopValue(BaseModel):
    value: str
    count: int
    pct: float


class CategoricalStats(BaseModel):
    top_values: list[TopValue] = Field(default_factory=list)
    avg_length: float | None = None


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: ColumnKind
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float = Field(description="Distinct values as % of non-missing values")
    top_value_pct: float = Field(description="Share of the most frequent value, in %")
    is_constant: bool
    is_near_constant: bool
    looks_like_id: bool
    suggested_type: Literal["numeric", "datetime"] | None = Field(
        default=None, description="Set when a text column mostly holds numbers or dates"
    )
    inconsistent_labels: list[list[str]] = Field(
        default_factory=list,
        description="Groups of labels that differ only in case or spacing",
    )
    numeric: NumericStats | None = None
    categorical: CategoricalStats | None = None


class DatasetProfile(BaseModel):
    dataset_id: str
    rows: int
    columns: int
    duplicate_rows: int
    duplicate_pct: float
    missing_cells: int
    missing_cells_pct: float
    memory_mb: float
    column_kinds: dict[str, int]
    column_profiles: list[ColumnProfile]


# ---------- Quality ----------

class QualityIssue(BaseModel):
    code: str
    severity: Severity
    columns: list[str]
    measured: dict[str, Any] = Field(description="Facts measured from the data")
    message: str = Field(description="Plain-language explanation of the problem")
    suggestion: str = Field(description="A recommendation, not a measured fact")


class QualityReport(BaseModel):
    dataset_id: str
    rows: int
    columns: int
    quality_score: int = Field(
        ge=0, le=100, description="Rough heuristic: 100 means no issues were found"
    )
    issue_counts: dict[str, int]
    issues: list[QualityIssue]


# ---------- Outliers ----------

class OutlierExample(BaseModel):
    row: int | str
    value: float | None


class ColumnOutliers(BaseModel):
    column: str
    method: Literal["iqr", "zscore"]
    threshold: float
    lower_bound: float | None
    upper_bound: float | None
    outlier_count: int
    outlier_pct: float
    examples: list[OutlierExample]


class OutlierReport(BaseModel):
    dataset_id: str
    method: Literal["iqr", "zscore"]
    columns_checked: int
    columns_with_outliers: int
    results: list[ColumnOutliers]
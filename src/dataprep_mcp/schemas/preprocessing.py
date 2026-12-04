from typing import Any, Literal

from pydantic import BaseModel, Field

from dataprep_mcp.schemas.profile import NumericStats, TopValue

Task = Literal["binary_classification", "multiclass_classification", "regression"]


class TargetAnalysis(BaseModel):
    dataset_id: str
    column: str
    kind: str
    missing: int
    missing_pct: float
    unique: int
    suggested_task: Task | None = Field(
        description="Rule-based guess from the column's values; confirm it with the user"
    )
    class_distribution: list[TopValue] = Field(default_factory=list)
    numeric: NumericStats | None = None
    warnings: list[str] = Field(default_factory=list)


class CleaningOperation(BaseModel):
    id: str = Field(description="Pass this id to apply_preprocessing")
    op: str
    columns: list[str]
    reason: str
    issue_code: str | None = None


class PipelineStep(BaseModel):
    step: str
    columns: list[str]
    reason: str


class PreprocessingPlan(BaseModel):
    dataset_id: str
    target: str | None
    cleaning: list[CleaningOperation] = Field(
        description="Safe to apply now with apply_preprocessing, after user approval"
    )
    pipeline: list[PipelineStep] = Field(
        description="Learned from data, so fitted on the training split at training time; "
        "not applied now, to avoid data leakage"
    )
    notes: list[str] = Field(default_factory=list)


class DatasetStats(BaseModel):
    rows: int
    columns: int
    missing_cells: int
    missing_cells_pct: float
    duplicate_rows: int


class StepReport(BaseModel):
    id: str
    op: str
    columns: list[str]
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    details: dict[str, Any]


class ApplyResult(BaseModel):
    status: Literal["applied", "declined", "cancelled", "nothing_approved"]
    source_dataset_id: str
    new_dataset_id: str | None = Field(
        default=None, description="The new version; the source dataset is never modified"
    )
    approved: list[str] = Field(default_factory=list)
    not_approved: list[str] = Field(default_factory=list)
    steps: list[StepReport] = Field(default_factory=list)
    before: DatasetStats | None = None
    after: DatasetStats | None = None
    approval_method: Literal["form", "confirmed_in_conversation"]
    message: str
    resources: dict[str, str] = Field(default_factory=dict)
from typing import Literal

from pydantic import BaseModel, Field

from dataprep_mcp.schemas.preprocessing import PipelineStep

MLTask = Literal[
    "binary_classification", "multiclass_classification", "regression", "clustering"
]


class DatasetFacts(BaseModel):
    """Measured from the data. Everything else in the recommendation is a suggestion."""

    rows: int
    features: int
    numeric_features: int
    categorical_features: int
    datetime_features: int
    boolean_features: int
    features_with_missing: int
    id_like_features: list[str]
    minority_class_pct: float | None = None
    target_skew: float | None = None


class AlgorithmRecommendation(BaseModel):
    name: str
    estimator: str = Field(description="scikit-learn class to use")
    role: Literal["baseline", "recommended", "consider"]
    reasons: list[str]
    limitations: list[str]
    needs_scaling: bool
    handles_missing: bool = Field(description="True if it accepts missing values without imputation")


class MetricRecommendation(BaseModel):
    name: str
    sklearn_scoring: str = Field(description="Value for scikit-learn's scoring parameter, if any")
    primary: bool = Field(description="The metric to choose models by")
    reason: str


class ValidationPlan(BaseModel):
    strategy: str
    folds: int | None
    test_size: float | None
    reason: str


class MLRecommendation(BaseModel):
    dataset_id: str
    target: str | None
    task: MLTask | None
    task_reason: str = Field(description="Why this task was chosen; confirm it with the user")
    dataset_facts: DatasetFacts
    algorithms: list[AlgorithmRecommendation]
    metrics: list[MetricRecommendation]
    validation: ValidationPlan | None
    leakage_warnings: list[str] = Field(
        description="Features that may reveal the answer; check before training"
    )
    warnings: list[str]
    pipeline_steps: list[PipelineStep] = Field(
        description="Preprocessing to fit on the training split, from recommend_preprocessing"
    )
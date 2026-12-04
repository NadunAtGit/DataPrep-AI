"""Build response models from a stored dataset. Shared by tools and resources."""

from dataprep_mcp.engine import loading, profiling, quality
from dataprep_mcp.schemas.dataset import ColumnInfo, DatasetOverview
from dataprep_mcp.schemas.profile import ColumnProfile, DatasetProfile, QualityReport
from dataprep_mcp.server.session import DatasetEntry

# kind -> (mime type, description)
RESOURCE_KINDS: dict[str, tuple[str, str]] = {
    "overview": ("application/json", "Shape, column types, missing values and sample rows"),
    "profile": ("application/json", "Full per-column profile (can be large)"),
    "quality": ("application/json", "Data quality issues with explanations"),
    "sample": ("text/csv", "First 20 rows as CSV"),
}


def resource_uris(dataset_id: str) -> dict[str, str]:
    return {
        "overview": f"dataset://{dataset_id}/overview",
        "profile": f"dataset://{dataset_id}/profile",
        "quality": f"dataset://{dataset_id}/quality",
        "sample": f"dataset://{dataset_id}/sample?rows=20",
    }


def overview(entry: DatasetEntry, sample_rows: int = 5) -> DatasetOverview:
    df = entry.df
    return DatasetOverview(
        dataset_id=entry.dataset_id,
        file_name=entry.path.name,
        rows=len(df),
        columns=df.shape[1],
        memory_mb=loading.memory_mb(df),
        column_info=[ColumnInfo(**c) for c in loading.column_summary(df)],
        sample=loading.sample_records(df, sample_rows),
    )


def profile(entry: DatasetEntry, columns: list[str] | None = None) -> DatasetProfile:
    if columns:
        result = profiling.profile_dataframe(entry.df, columns)  # ValueError on unknown
    else:
        if "profile" not in entry.cache:
            entry.cache["profile"] = profiling.profile_dataframe(entry.df)
        result = entry.cache["profile"]
    return DatasetProfile(dataset_id=entry.dataset_id, **result)


def column_profile(entry: DatasetEntry, column: str) -> ColumnProfile:
    profiling.check_columns(entry.df, [column])  # ValueError on unknown column
    return ColumnProfile(**profiling.profile_column(column, entry.df[column], len(entry.df)))


def quality_report(entry: DatasetEntry) -> QualityReport:
    if "quality" not in entry.cache:
        entry.cache["quality"] = quality.assess_quality(
            entry.df, profile=entry.cache.get("profile")
        )
    return QualityReport(dataset_id=entry.dataset_id, **entry.cache["quality"])
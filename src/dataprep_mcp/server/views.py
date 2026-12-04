"""Build response models from a stored dataset. Shared by tools and resources."""

from datetime import UTC, datetime
from typing import Any

from dataprep_mcp.engine import (
    distributions,
    loading,
    ml_recommend,
    preprocessing,
    profiling,
    quality,
    relationships,
    target,
)
from dataprep_mcp.schemas.dashboard import ColumnSummary, DashboardData, VersionInfo
from dataprep_mcp.schemas.dataset import ColumnInfo, DatasetOverview
from dataprep_mcp.schemas.ml import MLRecommendation
from dataprep_mcp.schemas.preprocessing import PreprocessingPlan, TargetAnalysis
from dataprep_mcp.schemas.profile import ColumnProfile, DatasetProfile, QualityReport
from dataprep_mcp.server.session import DatasetEntry, store

# kind -> (mime type, description)
RESOURCE_KINDS: dict[str, tuple[str, str]] = {
    "overview": ("application/json", "Shape, column types, missing values and sample rows"),
    "profile": ("application/json", "Full per-column profile (can be large)"),
    "quality": ("application/json", "Data quality issues with explanations"),
    "sample": ("text/csv", "First 20 rows as CSV"),
    "history": ("application/json", "Version lineage and applied preprocessing steps"),
}


def resource_uris(dataset_id: str) -> dict[str, str]:
    return {
        "overview": f"dataset://{dataset_id}/overview",
        "profile": f"dataset://{dataset_id}/profile",
        "quality": f"dataset://{dataset_id}/quality",
        "sample": f"dataset://{dataset_id}/sample?rows=20",
        "history": f"dataset://{dataset_id}/history",
    }


# ---------- Cached computations ----------

def profile_dict(entry: DatasetEntry) -> dict[str, Any]:
    if "profile" not in entry.cache:
        entry.cache["profile"] = profiling.profile_dataframe(entry.df)
    return entry.cache["profile"]


def quality_dict(entry: DatasetEntry) -> dict[str, Any]:
    if "quality" not in entry.cache:
        entry.cache["quality"] = quality.assess_quality(entry.df, profile=profile_dict(entry))
    return entry.cache["quality"]


# ---------- Response models ----------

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
        result = profile_dict(entry)
    return DatasetProfile(dataset_id=entry.dataset_id, **result)


def column_profile(entry: DatasetEntry, column: str) -> ColumnProfile:
    profiling.check_columns(entry.df, [column])  # ValueError on unknown column
    return ColumnProfile(**profiling.profile_column(column, entry.df[column], len(entry.df)))


def quality_report(entry: DatasetEntry) -> QualityReport:
    return QualityReport(dataset_id=entry.dataset_id, **quality_dict(entry))


def target_analysis(entry: DatasetEntry, column: str) -> TargetAnalysis:
    return TargetAnalysis(dataset_id=entry.dataset_id, **target.analyze_target(entry.df, column))


def preprocessing_plan(entry: DatasetEntry) -> PreprocessingPlan:
    plan = preprocessing.recommend_operations(
        profile_dict(entry), quality_dict(entry), entry.target
    )
    return PreprocessingPlan(dataset_id=entry.dataset_id, target=entry.target, **plan)

def ml_recommendation(entry: DatasetEntry, target_column: str | None = None) -> MLRecommendation:
    """Recommendations for the given target, else the dataset's target, else clustering."""
    chosen = target_column or entry.target
    key = f"ml:{chosen}"
    if key not in entry.cache:
        info = target.analyze_target(entry.df, chosen) if chosen else None  # ValueError if unknown
        associations = relationships.target_associations(entry.df, chosen) if chosen else []
        plan = preprocessing.recommend_operations(profile_dict(entry), quality_dict(entry), chosen)
        entry.cache[key] = ml_recommend.recommend(
            profile_dict(entry), chosen, info, associations, plan["pipeline"]
        )
    return MLRecommendation(dataset_id=entry.dataset_id, target=chosen, **entry.cache[key])



def history(entry: DatasetEntry) -> dict[str, Any]:
    return {
        "dataset_id": entry.dataset_id,
        "version": entry.version,
        "created_from": entry.parent_id,
        "file_name": entry.path.name,
        "target": entry.target,
        "rows": len(entry.df),
        "columns": entry.df.shape[1],
        "history": entry.history,
    }


def histograms(entry: DatasetEntry) -> dict[str, dict[str, Any]]:
    if "histograms" not in entry.cache:
        kinds = {c["name"]: c["kind"] for c in profile_dict(entry)["column_profiles"]}
        entry.cache["histograms"] = distributions.column_distributions(entry.df, kinds)
    return entry.cache["histograms"]


def dashboard_data(entry: DatasetEntry) -> DashboardData:
    profile = profile_dict(entry)
    report = quality_dict(entry)
    bins = histograms(entry)

    issues_by_column: dict[str, list[str]] = {}
    outliers_by_column: dict[str, int] = {}
    for issue in report["issues"]:
        for column in issue["columns"]:
            issues_by_column.setdefault(column, []).append(issue["code"])
            if issue["code"] == "OUTLIERS":
                outliers_by_column[column] = issue["measured"]["outlier_count"]

    summaries = [
        ColumnSummary(
            name=c["name"],
            kind=c["kind"],
            dtype=c["dtype"],
            missing=c["missing"],
            missing_pct=c["missing_pct"],
            unique=c["unique"],
            unique_pct=c["unique_pct"],
            is_constant=c["is_constant"],
            looks_like_id=c["looks_like_id"],
            is_target=c["name"] == entry.target,
            suggested_type=c["suggested_type"],
            numeric=c["numeric"],
            histogram=bins.get(c["name"], {}).get("bins", []),
            histogram_hidden_below=bins.get(c["name"], {}).get("hidden_below", 0),
            histogram_hidden_above=bins.get(c["name"], {}).get("hidden_above", 0),
            top_values=(c["categorical"] or {}).get("top_values", []),
            outlier_count=outliers_by_column.get(c["name"], 0),
            issue_codes=issues_by_column.get(c["name"], []),
        )
        for c in profile["column_profiles"]
    ]
    versions = [
        VersionInfo(
            dataset_id=e.dataset_id,
            version=e.version,
            created_from=e.parent_id,
            rows=len(e.df),
            columns=e.df.shape[1],
            is_current=e.dataset_id == entry.dataset_id,
        )
        for e in store.lineage(entry)
    ]
    return DashboardData(
        dataset_id=entry.dataset_id,
        file_name=entry.path.name,
        version=entry.version,
        target=entry.target,
        rows=profile["rows"],
        columns=profile["columns"],
        memory_mb=profile["memory_mb"],
        duplicate_rows=profile["duplicate_rows"],
        duplicate_pct=profile["duplicate_pct"],
        missing_cells=profile["missing_cells"],
        missing_cells_pct=profile["missing_cells_pct"],
        quality_score=report["quality_score"],
        issue_counts=report["issue_counts"],
        issues=report["issues"],
        column_kinds=profile["column_kinds"],
        column_summaries=summaries,
        versions=versions,
        history=entry.history,
        ml=ml_recommendation(entry) if entry.target else None,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
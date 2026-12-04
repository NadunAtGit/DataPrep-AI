import numpy as np

from dataprep_mcp.engine import ml_recommend, preprocessing, profiling, quality
from dataprep_mcp.engine.relationships import target_associations
from dataprep_mcp.engine.target import analyze_target


def _recommend(df, target=None):
    profile = profiling.profile_dataframe(df)
    report = quality.assess_quality(df, profile=profile)
    plan = preprocessing.recommend_operations(profile, report, target)
    info = analyze_target(df, target) if target else None
    associations = target_associations(df, target) if target else []
    return ml_recommend.recommend(profile, target, info, associations, plan["pipeline"])


def _primary(result):
    return [m["name"] for m in result["metrics"] if m["primary"]]


def test_imbalanced_binary_target_prefers_pr_auc_and_class_weights(make_orders):
    result = _recommend(make_orders(), "returned")
    assert result["task"] == "binary_classification"
    assert _primary(result) == ["PR-AUC"]
    logistic = next(a for a in result["algorithms"] if a["name"] == "Logistic regression")
    assert any("class_weight" in r for r in logistic["reasons"])


def test_skewed_regression_target_prefers_mae(make_orders):
    result = _recommend(make_orders(), "amount")
    assert result["task"] == "regression"
    assert _primary(result) == ["MAE"]


def test_no_target_means_clustering(make_orders):
    result = _recommend(make_orders())
    assert result["task"] == "clustering"
    assert result["validation"]["folds"] is None


def test_every_algorithm_and_metric_has_a_reason(messy_df):
    result = _recommend(messy_df, "income")
    assert all(a["reasons"] for a in result["algorithms"])
    assert all(m["reason"] for m in result["metrics"])
    assert result["algorithms"][0]["role"] == "baseline"


def test_small_data_is_warned_and_folds_fit_the_smallest_class(messy_df):
    result = _recommend(messy_df, "city")
    assert any("rows" in w for w in result["warnings"])
    assert result["validation"]["folds"] <= 3


def test_constant_target_gives_no_task(messy_df):
    result = _recommend(messy_df, "country")
    assert result["task"] is None
    assert result["algorithms"] == []


def test_leaks_are_kept_out_of_the_pipeline(make_orders):
    df = make_orders()
    df["return_status"] = np.where(df["returned"], "refunded", "none")
    result = _recommend(df, "returned")
    assert any("return_status" in w for w in result["leakage_warnings"])
    pipeline_columns = {c for step in result["pipeline_steps"] for c in step["columns"]}
    assert "return_status" not in pipeline_columns
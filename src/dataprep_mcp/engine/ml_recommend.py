"""Rule-based ML recommendations. Pure Python, no MCP imports, no LLM.

Every rule records *why* it fired, so a client's LLM can explain the result
without inventing anything. Measured facts (dataset_facts) are kept separate
from suggestions (algorithms, metrics, validation).
"""

from typing import Any

from dataprep_mcp.engine.profiling import pct

SMALL_DATA_ROWS = 1_000
TINY_DATA_ROWS = 100
LARGE_DATA_ROWS = 100_000
IMBALANCE_MINORITY_PCT = 20.0
SEVERE_IMBALANCE_PCT = 5.0
SKEWED_TARGET = 1.0
MANY_FEATURES = 100


def _algorithm(name: str, estimator: str, role: str, reasons: list[str],
               limitations: list[str], needs_scaling: bool, handles_missing: bool) -> dict[str, Any]:
    return {"name": name, "estimator": estimator, "role": role, "reasons": reasons,
            "limitations": limitations, "needs_scaling": needs_scaling,
            "handles_missing": handles_missing}


def _metric(name: str, scoring: str, primary: bool, reason: str) -> dict[str, Any]:
    return {"name": name, "sklearn_scoring": scoring, "primary": primary, "reason": reason}


def dataset_facts(profile: dict[str, Any], target_info: dict[str, Any] | None,
                  target: str | None) -> dict[str, Any]:
    features = [c for c in profile["column_profiles"] if c["name"] != target]
    kinds = [c["kind"] for c in features]
    facts: dict[str, Any] = {
        "rows": profile["rows"],
        "features": len(features),
        "numeric_features": kinds.count("numeric"),
        "categorical_features": kinds.count("categorical"),
        "datetime_features": kinds.count("datetime")
        + sum(1 for c in features if c["suggested_type"] == "datetime"),
        "boolean_features": kinds.count("boolean"),
        "features_with_missing": sum(1 for c in features if c["missing"] > 0),
        "id_like_features": [c["name"] for c in features if c["looks_like_id"]],
        "minority_class_pct": None,
        "target_skew": None,
    }
    if target_info:
        classes = target_info["class_distribution"]
        if classes:
            facts["minority_class_pct"] = min(c["pct"] for c in classes)
        if target_info.get("numeric"):
            facts["target_skew"] = target_info["numeric"].get("skew")
    return facts


def _classification(facts: dict[str, Any], binary: bool) -> dict[str, Any]:
    rows = facts["rows"]
    minority = facts["minority_class_pct"] or 50.0
    imbalanced = minority < IMBALANCE_MINORITY_PCT
    missing = facts["features_with_missing"] > 0
    suffix = "Classifier"

    algorithms = [
        _algorithm("Majority-class baseline", "sklearn.dummy.DummyClassifier", "baseline",
                   [("Shows the score you get by always predicting the most common class; "
                     "every real model must beat it.")],
                   ["Not a usable model."], False, True),
        _algorithm("Logistic regression", "sklearn.linear_model.LogisticRegression", "recommended",
                   ["Fast, interpretable coefficients, a strong first model."]
                   + (["Use class_weight='balanced' because the classes are imbalanced."]
                      if imbalanced else []),
                   ["Only captures linear relationships unless you add features."]
                   + (["Needs the imputation pipeline step: it cannot handle missing values."]
                      if missing else []),
                   True, False),
        _algorithm("Random forest", f"sklearn.ensemble.RandomForest{suffix}", "recommended",
                   ["Captures non-linear relationships and interactions with little tuning.",
                    "Gives feature importances."],
                   ["Slower and larger on big datasets."]
                   + ([("With more than 100,000 rows, histogram gradient boosting is usually "
                        "faster.")] if rows > LARGE_DATA_ROWS else []),
                   False, False),
        _algorithm("Histogram gradient boosting",
                   f"sklearn.ensemble.HistGradientBoosting{suffix}", "recommended",
                   ["Often the most accurate on tabular data.",
                    "Handles missing values natively and scales to millions of rows."]
                   + ([(f"{facts['features_with_missing']} feature(s) have missing values; "
                        "this model can use them without imputation.")] if missing else []),
                   ["Needs some tuning (learning rate, depth); less interpretable."]
                   + (["May overfit with fewer than 1,000 rows."] if rows < SMALL_DATA_ROWS else []),
                   False, True),
    ]
    if rows < SMALL_DATA_ROWS:
        algorithms[3]["role"] = "consider"

    if binary:
        if imbalanced:
            metrics = [
                _metric("PR-AUC", "average_precision", True,
                        f"The minority class is only {minority}% of rows; PR-AUC focuses on how "
                        "well that class is found."),
                _metric("F1", "f1", False, "Balances precision and recall at one threshold."),
                _metric("Recall", "recall", False, "Share of the minority class that is found."),
                _metric("ROC-AUC", "roc_auc", False,
                        "Threshold-free ranking quality; can look optimistic when imbalanced."),
            ]
        else:
            metrics = [
                _metric("ROC-AUC", "roc_auc", True,
                        "Classes are reasonably balanced; ROC-AUC measures ranking quality "
                        "across all thresholds."),
                _metric("Accuracy", "accuracy", False, "Easy to explain when classes are balanced."),
                _metric("F1", "f1", False, "Balances precision and recall."),
            ]
    else:
        metrics = [
            _metric("Macro F1", "f1_macro", True,
                    "Averages F1 over classes equally, so small classes count as much as large ones."
                    if imbalanced else "Balances precision and recall across all classes."),
            _metric("Accuracy", "accuracy", False,
                    "Easy to explain" + (", but misleading with imbalanced classes." if imbalanced
                                         else ".")),
            _metric("Balanced accuracy", "balanced_accuracy", False,
                    "Average recall per class; robust to imbalance."),
        ]
    metrics.append(_metric("Confusion matrix", "", False,
                           "Shows exactly which classes are confused with which."))
    return {"algorithms": algorithms, "metrics": metrics}


def _regression(facts: dict[str, Any]) -> dict[str, Any]:
    rows = facts["rows"]
    skew = facts["target_skew"]
    skewed = skew is not None and abs(skew) > SKEWED_TARGET

    algorithms = [
        _algorithm("Mean baseline", "sklearn.dummy.DummyRegressor", "baseline",
                   ["Predicts the average; every real model must beat it."],
                   ["Not a usable model."], False, True),
        _algorithm("Ridge regression", "sklearn.linear_model.Ridge", "recommended",
                   ["Fast, interpretable, stable when features are correlated."]
                   + (["Consider predicting log(target) because the target is skewed."]
                      if skewed else []),
                   ["Only captures linear relationships unless you add features."], True, False),
        _algorithm("Random forest", "sklearn.ensemble.RandomForestRegressor", "recommended",
                   ["Captures non-linear relationships with little tuning."],
                   ["Cannot predict outside the range of target values seen in training."],
                   False, False),
        _algorithm("Histogram gradient boosting",
                   "sklearn.ensemble.HistGradientBoostingRegressor", "recommended",
                   ["Often the most accurate on tabular data; handles missing values natively."],
                   ["Needs some tuning."] + (["May overfit with fewer than 1,000 rows."]
                                             if rows < SMALL_DATA_ROWS else []),
                   False, True),
    ]
    if rows < SMALL_DATA_ROWS:
        algorithms[3]["role"] = "consider"

    metrics = [
        _metric("MAE", "neg_mean_absolute_error", skewed,
                "Average error in the target's own units; robust to extreme values"
                + (" (the target is skewed)." if skewed else ".")),
        _metric("RMSE", "neg_root_mean_squared_error", not skewed,
                "Penalises large errors more" + (", so extreme values dominate it." if skewed
                                                 else "; a good default.")),
        _metric("R²", "r2", False, "Share of the target's variance explained; easy to compare."),
    ]
    return {"algorithms": algorithms, "metrics": metrics}


def _clustering(facts: dict[str, Any]) -> dict[str, Any]:
    algorithms = [
        _algorithm("K-means", "sklearn.cluster.KMeans", "recommended",
                   ["Simple and fast; a good first look at groups in the data."],
                   ["Assumes round, similar-sized clusters; you choose the number of clusters."],
                   True, False),
        _algorithm("Agglomerative clustering", "sklearn.cluster.AgglomerativeClustering",
                   "consider", ["Shows how groups nest inside each other."],
                   ["Slow beyond roughly 10,000 rows."], True, False),
    ]
    metrics = [_metric("Silhouette score", "silhouette", True,
                       "How well separated the clusters are, from -1 to 1, without labels.")]
    return {"algorithms": algorithms, "metrics": metrics}


def _validation(task: str, facts: dict[str, Any]) -> dict[str, Any]:
    rows = facts["rows"]
    if task == "clustering":
        return {"strategy": "No train/test split", "folds": None, "test_size": None,
                "reason": "Clustering has no target to score against; compare silhouette "
                          "scores for different numbers of clusters."}
    classification = task != "regression"
    folds = 10 if rows < SMALL_DATA_ROWS else 5
    limit_note = ""
    # Each fold needs at least one row of every class (stratified) or one row at all.
    smallest = (int(rows * facts["minority_class_pct"] / 100)
                if classification and facts["minority_class_pct"] else rows)
    if smallest < folds:
        folds = max(2, smallest)
        limit_note = (f" Limited to {folds} folds because the smallest class has only "
                      f"{smallest} rows." if classification else
                      f" Limited to {folds} folds because there are only {rows} rows.")
    strategy = "Stratified k-fold cross-validation" if classification else "K-fold cross-validation"
    reason = (f"{folds} folds" + (", stratified so every fold keeps the class proportions"
                                  if classification else "")
              + ", plus a final 20% hold-out test set that is only used once.")
    if rows < SMALL_DATA_ROWS and not limit_note:
        reason += " With under 1,000 rows, more folds give a more stable estimate."
    reason += limit_note
    if facts["datetime_features"]:
        reason += (" The data has date columns: if rows are ordered in time, use "
                   "TimeSeriesSplit instead, so the model never trains on the future.")
    return {"strategy": strategy, "folds": folds, "test_size": 0.2, "reason": reason}


def recommend(profile: dict[str, Any], target: str | None, target_info: dict[str, Any] | None,
              associations: list[dict[str, Any]], pipeline_steps: list[dict[str, Any]]
              ) -> dict[str, Any]:
    facts = dataset_facts(profile, target_info, target)
    warnings: list[str] = []

    if target is None:
        task = "clustering"
        task_reason = ("No target column is set, so only unsupervised grouping is possible. "
                       "Set a target with set_target to get supervised recommendations.")
        plan = _clustering(facts)
    else:
        task = target_info["suggested_task"] if target_info else None
        if task is None:
            return {
                "task": None,
                "task_reason": f"'{target}' cannot be used as a target: "
                               + " ".join(target_info["warnings"] if target_info else []),
                "dataset_facts": facts, "algorithms": [], "metrics": [],
                "validation": None, "leakage_warnings": [], "warnings": [],
                "pipeline_steps": pipeline_steps,
            }
        task_reason = {
            "binary_classification": f"'{target}' has exactly two values.",
            "multiclass_classification": f"'{target}' has a small set of repeated values "
                                         f"({target_info['unique']} classes).",
            "regression": f"'{target}' is a continuous number "
                          f"({target_info['unique']:,} distinct values).",
        }[task] + " This is a rule-based guess: confirm it matches what you want to predict."
        warnings.extend(target_info["warnings"])
        plan = (_regression(facts) if task == "regression"
                else _classification(facts, binary=task == "binary_classification"))

    rows = facts["rows"]
    if rows < TINY_DATA_ROWS:
        warnings.append(f"Only {rows:,} rows: any model will be unreliable. Collect more data "
                        "if you can, and treat results as rough indications.")
    elif rows < SMALL_DATA_ROWS:
        warnings.append(f"{rows:,} rows is small: prefer simple models and cross-validation.")
    if facts["features"] > MANY_FEATURES:
        warnings.append(f"{facts['features']} features: consider feature selection to reduce "
                        "overfitting and training time.")
    minority = facts["minority_class_pct"]
    if minority is not None and minority < SEVERE_IMBALANCE_PCT:
        warnings.append(f"Severe imbalance: the smallest class is {minority}% of rows. "
                        "Consider class weights or resampling inside cross-validation.")

    leakage = []
    for a in associations:
        if not a["suspicious"]:
            continue
        if a["correlation"] is not None and abs(a["correlation"]) >= 0.95:
            leakage.append(f"'{a['feature']}' has a correlation of {a['correlation']:.2f} with "
                           f"'{target}'. Check it is known before the outcome; if not, drop it.")
        else:
            leakage.append(f"'{a['feature']}' predicts '{target}' for {pct(a['purity'], 1)}% of "
                           "rows on its own. Check it is not recorded after the outcome.")
    for name in facts["id_like_features"]:
        leakage.append(f"'{name}' looks like an identifier: exclude it from features, or the "
                       "model may memorise rows instead of learning patterns.")

    # Keep suspected leaks out of the pipeline until the user confirms they are safe.
    leaky = {a["feature"] for a in associations if a["suspicious"]}
    if leaky:
        pipeline_steps = [
            {**step, "columns": [c for c in step["columns"] if c not in leaky]}
            for step in pipeline_steps
        ]
        pipeline_steps = [step for step in pipeline_steps if step["columns"]]
        warnings.append(f"Suspected leaks are left out of the pipeline steps: "
                        f"{', '.join(sorted(leaky))}. Add them back only if they are "
                        "known before the outcome.")

    return {
        "task": task,
        "task_reason": task_reason,
        "dataset_facts": facts,
        "algorithms": plan["algorithms"],
        "metrics": plan["metrics"],
        "validation": _validation(task, facts),
        "leakage_warnings": leakage,
        "warnings": warnings,
        "pipeline_steps": pipeline_steps,
    }
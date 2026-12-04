from dataprep_mcp.engine import preprocessing, profiling, quality


def _plan(df, target=None):
    profile = profiling.profile_dataframe(df)
    report = quality.assess_quality(df, profile=profile)
    return preprocessing.recommend_operations(profile, report, target)


def _ids(plan):
    return [op["id"] for op in plan["cleaning"]]


def test_cleaning_operations_come_from_quality_issues(messy_df):
    ids = _ids(_plan(messy_df, target="age"))
    assert set(ids) == {
        "drop_column:country",
        "drop_column:customer_id",
        "convert_datetime:signup_date",
        "normalize_labels:city",
        "drop_rows_missing_target:age",
        "drop_duplicates",
    }
    assert ids[-1] == "drop_duplicates"  # runs last


def test_statistical_steps_go_to_the_pipeline_not_cleaning(messy_df):
    plan = _plan(messy_df, target="age")
    steps = {step["step"]: step["columns"] for step in plan["pipeline"]}
    assert steps["impute_median"] == ["income"]
    assert "clip_outliers" in steps
    assert not any(op["op"].startswith("impute") for op in plan["cleaning"])


def test_target_is_never_dropped(messy_df):
    plan = _plan(messy_df, target="customer_id")
    assert "drop_column:customer_id" not in _ids(plan)
    assert any("customer_id" in note for note in plan["notes"])


def test_apply_all_operations(messy_df):
    plan = _plan(messy_df, target="age")
    result, steps = preprocessing.apply_operations(messy_df, plan["cleaning"])

    assert result.shape == (9, 4)  # 2 rows without age, 1 duplicate; 2 columns dropped
    assert set(result["city"]) == {"Colombo", "Kandy", "Galle", "Jaffna"}
    assert str(result["signup_date"].dtype).startswith("datetime64")
    labels = next(s for s in steps if s["op"] == "normalize_labels")
    assert labels["details"]["mapping"] == {"colombo": "Colombo", " Galle": "Galle"}


def test_apply_never_modifies_the_input(messy_df):
    before = messy_df.copy()
    plan = _plan(messy_df, target="age")
    preprocessing.apply_operations(messy_df, plan["cleaning"])
    assert messy_df.equals(before)
import numpy as np

from dataprep_mcp.engine.relationships import target_associations


def _suspicious(df, target):
    return {a["feature"] for a in target_associations(df, target) if a["suspicious"]}


def test_ordinary_features_are_not_flagged(make_orders):
    assert _suspicious(make_orders(), "returned") == set()


def test_category_that_gives_away_the_answer_is_flagged(make_orders):
    df = make_orders()
    df["return_status"] = np.where(df["returned"], "refunded", "none")
    assert _suspicious(df, "returned") == {"return_status"}


def test_zero_inflated_number_that_gives_away_the_answer_is_flagged(make_orders):
    df = make_orders()
    # Zero unless returned: weak correlation, but a perfect giveaway.
    df["refund_amount"] = np.where(df["returned"], df["amount"], 0.0)
    assert "refund_amount" in _suspicious(df, "returned")


def test_near_copy_of_a_numeric_target_is_flagged(make_orders):
    df = make_orders()
    df["amount_with_tax"] = df["amount"] * 1.15
    assert _suspicious(df, "amount") == {"amount_with_tax"}


def test_tiny_data_is_not_judged(make_orders):
    assert target_associations(make_orders(n=10), "returned") == []
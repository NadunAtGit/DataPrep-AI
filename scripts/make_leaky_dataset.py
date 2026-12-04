"""Add two leaky columns to big_orders.csv, to see leakage detection work.

Both columns are only known *after* an order is returned, so a model trained
on them would look excellent in testing and be useless in real use.

Usage: python scripts/make_leaky_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    df = pd.read_csv(DATA / "big_orders.csv")
    rng = np.random.default_rng(1)
    refund = df["amount"].fillna(0) * rng.uniform(0.9, 1.0, len(df))
    df["refund_amount"] = np.where(df["returned"], refund, 0.0).round(2)
    df["return_status"] = np.where(df["returned"], "refunded", "none")
    out = DATA / "big_orders_leaky.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
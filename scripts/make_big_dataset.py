"""Generate a large synthetic dataset to try progress, caching and timeouts.

Usage: python scripts/make_big_dataset.py --rows 1000000
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    order_dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 730, rows), unit="D"
    )
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, rows + 1),
            "customer_age": rng.integers(18, 80, rows).astype(float),
            "city": rng.choice(
                ["Colombo", "Kandy", "Galle", "Jaffna", "colombo", " Galle"],
                rows,
                p=[0.35, 0.2, 0.2, 0.15, 0.05, 0.05],
            ),
            "amount": rng.lognormal(8, 1, rows).round(2),
            "quantity": rng.integers(1, 10, rows),
            "discount_pct": rng.choice([0, 0, 0, 5, 10, 15], rows),
            "rating": rng.integers(1, 6, rows),
            "channel": rng.choice(["web", "app", "store"], rows),
            "order_date": order_dates.strftime("%Y-%m-%d"),
            "currency": "LKR",
            "returned": rng.random(rows) < 0.08,
        }
    )
    df.loc[rng.random(rows) < 0.03, "customer_age"] = np.nan
    df.loc[rng.random(rows) < 0.01, "amount"] = np.nan
    duplicates = df.sample(n=max(1, rows // 200), random_state=seed)
    return pd.concat([df, duplicates], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "big_orders.csv")
    args = parser.parse_args()

    start = time.perf_counter()
    df = make(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    size_mb = args.out.stat().st_size / 1024**2
    print(f"Wrote {len(df):,} rows to {args.out} ({size_mb:.1f} MB) "
          f"in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
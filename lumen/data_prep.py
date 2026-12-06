"""Build a small-shop dataset from the public M5 (Walmart) sales data.

Lumen targets small retailers with irregular, intermittent sales. M5 is the
closest public proxy: daily unit sales per product, with many zero days.
We keep one store and a fixed random sample of products, over the last year.

Usage:
    python -m lumen.data_prep --zip data/m5.zip --out data/shop_sales.csv
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

STORE = "CA_1"
N_PRODUCTS = 150
N_DAYS = 365
SEED = 42


def build(zip_path: Path, out_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        with z.open("calendar.csv") as f:
            calendar = pd.read_csv(f, usecols=["date", "wm_yr_wk"])
        # Calendar rows are in day order: row i is M5 day d_{i+1}.
        calendar["d"] = [f"d_{i + 1}" for i in range(len(calendar))]
        with z.open("sales_train_evaluation.csv") as f:
            sales = pd.read_csv(f)
        sales = sales[sales["store_id"] == STORE]

        day_cols = [c for c in sales.columns if c.startswith("d_")][-N_DAYS:]
        active = sales[sales[day_cols].sum(axis=1) > 0]
        rng = np.random.default_rng(SEED)
        picked = active.iloc[sorted(rng.choice(len(active), N_PRODUCTS, replace=False))]

        long = picked.melt(
            id_vars=["item_id", "cat_id"], value_vars=day_cols, var_name="d", value_name="units"
        )
        long = long.merge(calendar, on="d")

        prices = []
        with z.open("sell_prices.csv") as f:
            for chunk in pd.read_csv(f, chunksize=1_000_000):
                prices.append(chunk[(chunk["store_id"] == STORE) & chunk["item_id"].isin(picked["item_id"])])
        prices = pd.concat(prices)[["item_id", "wm_yr_wk", "sell_price"]]

    long = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    long["sell_price"] = long.groupby("item_id")["sell_price"].transform(lambda s: s.ffill().bfill())
    df = long.rename(columns={"item_id": "product_id", "cat_id": "category", "sell_price": "price"})[
        ["date", "product_id", "category", "units", "price"]
    ].sort_values(["product_id", "date"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=Path("data/m5.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/shop_sales.csv"))
    args = parser.parse_args()
    df = build(args.zip, args.out)
    zero_share = (df["units"] == 0).mean()
    print(
        f"{df['product_id'].nunique()} products, {df['date'].nunique()} days, "
        f"{len(df)} rows, {zero_share:.1%} zero-sale days -> {args.out}"
    )


if __name__ == "__main__":
    main()

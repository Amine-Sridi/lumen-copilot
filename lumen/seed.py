"""Load the shop dataset into the database and simulate the shop's stock.

M5 gives sales, not stock, so stock is simulated with a simple shopkeeper
policy: a weekly stock check, a reorder when stock plus pending orders falls
under 7 days of recent sales, an order up to 21 days of sales, 3 days of
supplier lead time. Demand above the stock on hand is lost, so the sales
written to the database are the units actually sold from the simulated stock.

Usage:
    python -m lumen.seed --data data/shop_sales.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lumen.catalog import assign_names
from lumen.db import Base, Product, Sale, StockLevel, make_engine, make_session_factory

REVIEW_EVERY_DAYS = 7
REORDER_POINT_DAYS = 7
ORDER_UP_TO_DAYS = 21
LEAD_TIME_DAYS = 3
WINDOW = 28


def simulate_stock(demand: np.ndarray) -> tuple[np.ndarray, int]:
    """Return (units sold per day, on-hand stock at the end)."""
    first_rate = demand[:WINDOW].mean()
    on_hand = math.ceil(first_rate * 14)
    pipeline: list[tuple[int, int]] = []  # (arrival day, quantity)
    sold = np.zeros_like(demand)
    for t, d in enumerate(demand):
        on_hand += sum(q for day, q in pipeline if day == t)
        pipeline = [(day, q) for day, q in pipeline if day > t]
        sold[t] = min(d, on_hand)
        on_hand -= sold[t]
        if t % REVIEW_EVERY_DAYS == 0:
            rate = demand[max(0, t - WINDOW + 1) : t + 1].mean()
            position = on_hand + sum(q for _, q in pipeline)
            if position < rate * REORDER_POINT_DAYS:
                qty = math.ceil(rate * ORDER_UP_TO_DAYS - position)
                if qty > 0:
                    pipeline.append((t + LEAD_TIME_DAYS, qty))
    return sold, int(on_hand)


def load(data: Path, url: str | None = None) -> dict:
    df = pd.read_csv(data, parse_dates=["date"])
    engine = make_engine(url)
    shop_tables = [Base.metadata.tables[t] for t in ("stock_levels", "sales", "products")]
    Base.metadata.drop_all(engine, tables=shop_tables)  # evaluation runs are kept
    Session = make_session_factory(url)
    ids_by_category = df.groupby("category")["product_id"].unique().apply(list).to_dict()
    names = assign_names(ids_by_category)
    as_of = df["date"].max().date()
    lost = 0
    with Session() as s:
        for pid, g in df.groupby("product_id"):
            g = g.sort_values("date")
            sold, on_hand = simulate_stock(g["units"].to_numpy())
            lost += int(g["units"].sum() - sold.sum())
            s.add(Product(id=pid, category=g["category"].iloc[0], name=names[pid], price=float(g["price"].iloc[-1])))
            s.add_all(
                Sale(product_id=pid, day=day.date(), units=int(u))
                for day, u in zip(g["date"], sold, strict=True)
                if u > 0
            )
            s.add(StockLevel(product_id=pid, on_hand=on_hand, as_of=as_of))
        s.commit()
    total = int(df["units"].sum())
    return {"products": df["product_id"].nunique(), "as_of": str(as_of), "lost_share": lost / total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/shop_sales.csv"))
    args = parser.parse_args()
    info = load(args.data)
    print(
        f"Loaded {info['products']} products, stock as of {info['as_of']}, "
        f"{info['lost_share']:.1%} of demand lost to stockouts in the simulation"
    )


if __name__ == "__main__":
    main()

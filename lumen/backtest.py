"""Rolling-origin backtest of the demand-rate forecasts.

For each of the last N_ORIGINS windows of HORIZON days, every method sees only
the days before the window and predicts a flat daily rate. We score the rate
against the actual daily sales in the window.

WAPE = sum |actual - forecast| / sum actual, over all products and days.
Bias = sum (forecast - actual) / sum actual (positive = over-forecast).
Total-horizon error compares the 28-day total, which is what a reorder uses.

Usage:
    python -m lumen.backtest --data data/shop_sales.csv --out results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lumen.forecast import METHODS

HORIZON = 28
N_ORIGINS = 3


def adi_cv2_class(y: np.ndarray) -> str:
    """Syntetos-Boylan demand class from the average inter-demand interval and CV² of sizes."""
    nz = y[y > 0]
    if len(nz) < 2:
        return "lumpy"
    adi = len(y) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def run(df: pd.DataFrame) -> dict:
    wide = df.pivot(index="product_id", columns="date", values="units").sort_index(axis=1)
    y_all = wide.to_numpy(dtype=float)
    n_days = y_all.shape[1]

    rows = []
    for k in range(N_ORIGINS, 0, -1):
        cut = n_days - k * HORIZON
        train, test = y_all[:, :cut], y_all[:, cut : cut + HORIZON]
        classes = [adi_cv2_class(t) for t in train]
        for name, fn in METHODS.items():
            rates = np.array([max(0.0, fn(t)) for t in train])
            for i, cls in enumerate(classes):
                rows.append(
                    {
                        "origin": cut,
                        "method": name,
                        "class": cls,
                        "abs_err": float(np.abs(test[i] - rates[i]).sum()),
                        "err": float((rates[i] - test[i]).sum()),
                        "actual": float(test[i].sum()),
                        "total_abs_err": float(abs(rates[i] * HORIZON - test[i].sum())),
                    }
                )
    res = pd.DataFrame(rows)

    def summarise(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "wape": g["abs_err"].sum() / g["actual"].sum(),
                "bias": g["err"].sum() / g["actual"].sum(),
                "total_horizon_wape": g["total_abs_err"].sum() / g["actual"].sum(),
            }
        )

    overall = res.groupby("method")[["abs_err", "err", "actual", "total_abs_err"]].apply(summarise)
    by_class = res.groupby(["class", "method"])[["abs_err", "err", "actual", "total_abs_err"]].apply(summarise)
    class_counts = (
        res[(res["method"] == "naive_7d")].groupby("class").size() / N_ORIGINS
    ).round().astype(int)
    return {
        "setup": {
            "products": int(y_all.shape[0]),
            "days": int(n_days),
            "horizon_days": HORIZON,
            "origins": N_ORIGINS,
            "zero_share": float((y_all == 0).mean()),
        },
        "overall": overall.round(4).reset_index().to_dict(orient="records"),
        "by_class": by_class.round(4).reset_index().to_dict(orient="records"),
        "class_counts": class_counts.to_dict(),
    }


def to_markdown(r: dict) -> str:
    s = r["setup"]
    overall = pd.DataFrame(r["overall"]).sort_values("total_horizon_wape")
    best = overall.iloc[0]
    naive = overall.set_index("method").loc["naive_7d"]
    lines = [
        "# Forecast backtest",
        "",
        f"{s['products']} products from M5 store CA_1, {s['days']} days, "
        f"{s['zero_share']:.1%} of product-days with zero sales. "
        f"Rolling origin: {s['origins']} windows of {s['horizon_days']} days, each forecast only from earlier days.",
        "",
        f"Best on 28-day totals: **{best['method']}**, total-horizon WAPE {best['total_horizon_wape']:.3f} "
        f"vs {naive['total_horizon_wape']:.3f} for the 7-day naive mean.",
        "",
        "| Method | Daily WAPE | 28-day total WAPE | Bias |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in overall.iterrows():
        lines.append(
            f"| {row['method']} | {row['wape']:.3f} | {row['total_horizon_wape']:.3f} | {row['bias']:+.3f} |"
        )
    lines += [
        "",
        "Daily WAPE is high for every method because single days of intermittent sales are mostly noise;",
        "the copilot uses the rate over the horizon, so the 28-day total WAPE is the decision metric.",
        "",
        "## By demand class (Syntetos-Boylan)",
        "",
        "Products per class: " + ", ".join(f"{k} {v}" for k, v in r["class_counts"].items()),
        "",
        "| Class | Method | 28-day total WAPE |",
        "| --- | --- | --- |",
    ]
    for row in sorted(r["by_class"], key=lambda x: (x["class"], x["total_horizon_wape"])):
        lines.append(f"| {row['class']} | {row['method']} | {row['total_horizon_wape']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/shop_sales.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    r = run(pd.read_csv(args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "forecast_backtest.json").write_text(json.dumps(r, indent=2))
    md = to_markdown(r)
    (args.out / "forecast_backtest.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

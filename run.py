"""Clean real retail transactions, backtest baseline forecasts, report which one to trust.

    python run.py data/online_retail_II.xlsx --top 20 --holdout 12
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.clean import clean_sales
from src.evaluate import summarize
from src.forecast import backtest
from src.load import load_transactions
from src.weekly import top_products, weekly_units


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="online_retail_II.xlsx (or a .csv export)")
    parser.add_argument("--top", type=int, default=20, help="number of best-selling products to forecast")
    parser.add_argument("--holdout", type=int, default=12, help="number of final weeks to test on")
    args = parser.parse_args()

    raw = load_transactions(args.data)
    sales, report = clean_sales(raw)

    print("\nCLEANING")
    for key, value in report.items():
        print(f"  {key:<22}{value:>10,}")

    codes = top_products(sales, args.top)
    weekly = weekly_units(sales, codes)
    print(f"\nWEEKS  {weekly.index[0].date()} to {weekly.index[-1].date()}  ({len(weekly)} full weeks, {len(codes)} products)")

    results = backtest(weekly, args.holdout)
    table = summarize(results)
    print(f"\nBACKTEST  last {args.holdout} weeks, one week ahead, lower WAPE is better")
    print(table.to_string(float_format=lambda v: f"{v:.1%}" if abs(v) < 10 else f"{v:,.0f}"))

    out = Path("report")
    out.mkdir(exist_ok=True)
    results.to_csv(out / "backtest_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(table.index, table["wape"] * 100)
    ax.set_xlabel("WAPE (%)  — lower is better")
    ax.set_title(f"Forecast error, top {len(codes)} products, last {args.holdout} weeks")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "wape_by_method.png", dpi=150)
    print(f"\nSaved {out / 'backtest_results.csv'} and {out / 'wape_by_method.png'}")


if __name__ == "__main__":
    main()

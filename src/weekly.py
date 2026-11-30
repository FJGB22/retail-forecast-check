"""Weekly units per product, with the gaps a forecast needs to see."""
import pandas as pd


def top_products(sales: pd.DataFrame, n: int) -> list[str]:
    return sales.groupby("StockCode")["Revenue"].sum().nlargest(n).index.tolist()


def weekly_units(sales: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Rows = weeks (Monday start), columns = product codes, values = units sold.

    Two details matter for honest evaluation:
    - Weeks with no sales are filled with 0, not left out. Leaving them out would make
      a product look like it sells every week.
    - The first and last weeks are dropped if the data does not cover all 7 days, so a
      half week never counts as a sudden sales drop.
    """
    df = sales[sales["StockCode"].isin(codes)]
    week = df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    table = df.assign(week=week).pivot_table(index="week", columns="StockCode", values="Quantity", aggfunc="sum")

    first = sales["InvoiceDate"].min()
    last = sales["InvoiceDate"].max()
    all_weeks = pd.date_range(first.to_period("W-SUN").start_time, last.to_period("W-SUN").start_time, freq="W-MON")
    table = table.reindex(index=all_weeks, columns=codes).fillna(0)

    if first.normalize() > all_weeks[0]:
        table = table.iloc[1:]
    if last.normalize() < all_weeks[-1] + pd.Timedelta(days=6):
        table = table.iloc[:-1]
    table.index.name = "week"
    return table

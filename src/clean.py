"""Turn raw invoice lines into clean product sales, and report every row removed and why."""
import pandas as pd

# Real products in this dataset have a 5-digit code, sometimes with a letter suffix (e.g. 85123A).
# Everything else is postage, fees, manual adjustments or tests (POST, DOT, M, AMAZONFEE, ...).
PRODUCT_CODE = r"^\d{5}[A-Za-z]*$"


def clean_sales(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    df = raw.copy()
    report: dict[str, int] = {"rows_in": len(df)}

    rules = [
        ("cancelled_invoice", df["Invoice"].astype(str).str.startswith("C")),
        ("not_a_product_code", ~df["StockCode"].astype(str).str.match(PRODUCT_CODE)),
        ("quantity_not_positive", df["Quantity"] <= 0),
        ("price_not_positive", df["Price"] <= 0),
        ("missing_date", df["InvoiceDate"].isna()),
    ]
    drop = pd.Series(False, index=df.index)
    for name, mask in rules:
        # Count only rows not already removed by an earlier rule, so the counts add up.
        report[name] = int((mask & ~drop).sum())
        drop |= mask
    df = df[~drop]

    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicate"] = before - len(df)

    df = df.assign(Revenue=df["Quantity"] * df["Price"])
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report

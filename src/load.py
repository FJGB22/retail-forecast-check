"""Load the UCI Online Retail II dataset (real transactions from a UK online retailer, 2009-2011)."""
from pathlib import Path

import pandas as pd

# The two sheets in the official .xlsx use these exact column names.
COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read the .xlsx (both yearly sheets) or a .csv export, and cache it as .pkl.

    Reading ~1 million rows from Excel takes minutes; the pickle cache makes every
    later run take seconds.
    """
    path = Path(path)
    cache = path.with_suffix(".pkl")
    if cache.exists():
        return pd.read_pickle(cache)

    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str}, encoding="latin-1")

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}. Found: {list(df.columns)}")

    df = df[COLUMNS].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df.to_pickle(cache)
    return df

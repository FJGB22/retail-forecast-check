"""How good is a forecast? WAPE for size of error, bias for direction."""
import numpy as np
import pandas as pd


def wape(actual: pd.Series, forecast: pd.Series) -> float:
    """Weighted absolute percentage error: total miss / total actual.

    Unlike MAPE it does not explode on products that sell 0 or 1 unit in a week,
    and best sellers weigh more, which matches what matters for stock orders.
    """
    total = actual.sum()
    if total == 0:
        return np.nan
    return float((actual - forecast).abs().sum() / total)


def bias(actual: pd.Series, forecast: pd.Series) -> float:
    """Positive = forecasts too high (overstock risk), negative = too low (stockout risk)."""
    total = actual.sum()
    if total == 0:
        return np.nan
    return float((forecast - actual).sum() / total)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per method, across all products and holdout weeks, best WAPE first."""
    scored = results.dropna(subset=["forecast"])
    rows = []
    for method, g in scored.groupby("method"):
        rows.append({"method": method, "wape": wape(g["actual"], g["forecast"]),
                     "bias": bias(g["actual"], g["forecast"]), "n": len(g)})
    return pd.DataFrame(rows).set_index("method").sort_values("wape")

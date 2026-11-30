"""Simple baseline forecasts and a backtest that never looks into the future."""
import numpy as np
import pandas as pd


def last_week(history: pd.Series) -> float:
    return float(history.iloc[-1])


def moving_avg_4(history: pd.Series) -> float:
    return float(history.iloc[-4:].mean())


def same_week_last_year(history: pd.Series) -> float:
    # history ends the week before the one we forecast, so 52 weeks back is the same week last year.
    return float(history.iloc[-52]) if len(history) >= 52 else np.nan


METHODS = {
    "last_week": last_week,
    "moving_avg_4": moving_avg_4,
    "same_week_last_year": same_week_last_year,
}


def backtest(weekly: pd.DataFrame, holdout: int, methods: dict = METHODS) -> pd.DataFrame:
    """One-step-ahead forecasts for each of the last `holdout` weeks.

    For the week at position t, every method only sees rows before t. That is the whole
    point: a forecast judged on data it has already seen looks better than it is.
    """
    if holdout >= len(weekly):
        raise ValueError(f"holdout={holdout} needs more than {len(weekly)} weeks of data")

    rows = []
    for t in range(len(weekly) - holdout, len(weekly)):
        history = weekly.iloc[:t]
        actual = weekly.iloc[t]
        for code in weekly.columns:
            for name, method in methods.items():
                rows.append({
                    "week": weekly.index[t],
                    "StockCode": code,
                    "method": name,
                    "actual": float(actual[code]),
                    "forecast": method(history[code]),
                })
    return pd.DataFrame(rows)

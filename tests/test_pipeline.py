import numpy as np
import pandas as pd
import pytest

from src.clean import clean_sales
from src.evaluate import bias, summarize, wape
from src.forecast import backtest, last_week, same_week_last_year
from src.weekly import weekly_units


def line(invoice, code, qty, price, date):
    return {"Invoice": invoice, "StockCode": code, "Description": "x", "Quantity": qty,
            "InvoiceDate": pd.Timestamp(date), "Price": price, "Customer ID": 1.0, "Country": "UK"}


# ---------- cleaning ----------

def test_clean_removes_each_bad_row_type_and_counts_add_up():
    raw = pd.DataFrame([
        line("1", "85123A", 2, 2.5, "2010-01-04"),   # keep
        line("C2", "85123A", -2, 2.5, "2010-01-05"),  # cancelled
        line("3", "POST", 1, 18.0, "2010-01-05"),     # postage, not a product
        line("4", "22423", 0, 12.0, "2010-01-05"),    # zero quantity
        line("5", "22423", 1, 0.0, "2010-01-05"),     # free / adjustment
        line("1", "85123A", 2, 2.5, "2010-01-04"),   # exact duplicate of the first
    ])
    clean, report = clean_sales(raw)

    assert len(clean) == 1
    assert report["cancelled_invoice"] == 1
    assert report["not_a_product_code"] == 1
    assert report["quantity_not_positive"] == 1
    assert report["price_not_positive"] == 1
    assert report["exact_duplicate"] == 1
    removed = sum(v for k, v in report.items() if k not in {"rows_in", "rows_out"})
    assert report["rows_in"] - removed == report["rows_out"]


def test_clean_adds_revenue():
    clean, _ = clean_sales(pd.DataFrame([line("1", "85123A", 3, 2.5, "2010-01-04")]))
    assert clean.loc[0, "Revenue"] == pytest.approx(7.5)


# ---------- weekly table ----------

def test_weekly_fills_weeks_without_sales_with_zero():
    sales, _ = clean_sales(pd.DataFrame([
        line("1", "11111", 5, 1.0, "2010-01-04"),  # Monday, week 1
        line("2", "11111", 7, 1.0, "2010-01-24"),  # Sunday, week 3 (week 2 has no sales)
    ]))
    table = weekly_units(sales, ["11111"])
    assert table["11111"].tolist() == [5, 0, 7]


def test_weekly_drops_partial_first_and_last_week():
    sales, _ = clean_sales(pd.DataFrame([
        line("1", "11111", 1, 1.0, "2010-01-06"),  # Wednesday: first week only partly covered
        line("2", "11111", 4, 1.0, "2010-01-11"),
        line("3", "11111", 6, 1.0, "2010-01-17"),
        line("4", "11111", 9, 1.0, "2010-01-19"),  # Tuesday: last week only partly covered
    ]))
    table = weekly_units(sales, ["11111"])
    assert table.index.tolist() == [pd.Timestamp("2010-01-11")]
    assert table["11111"].tolist() == [10]


# ---------- forecasts ----------

def test_same_week_last_year_needs_a_full_year():
    assert np.isnan(same_week_last_year(pd.Series(range(51))))
    history = pd.Series(range(60))       # forecasting week 60 -> look at week 8
    assert same_week_last_year(history) == 8


def test_backtest_never_uses_the_week_it_forecasts():
    weekly = pd.DataFrame({"A": [1.0, 2.0, 3.0, 100.0]},
                          index=pd.date_range("2010-01-04", periods=4, freq="W-MON"))
    results = backtest(weekly, holdout=1, methods={"last_week": last_week})
    row = results.iloc[0]
    assert row["actual"] == 100.0
    assert row["forecast"] == 3.0          # if it peeked, this would be 100


def test_backtest_rejects_holdout_longer_than_data():
    weekly = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.date_range("2010-01-04", periods=2, freq="W-MON"))
    with pytest.raises(ValueError):
        backtest(weekly, holdout=2)


# ---------- metrics ----------

def test_wape_and_bias_known_values():
    actual = pd.Series([10.0, 0.0, 30.0])
    forecast = pd.Series([12.0, 1.0, 24.0])
    assert wape(actual, forecast) == pytest.approx((2 + 1 + 6) / 40)
    assert bias(actual, forecast) == pytest.approx((2 + 1 - 6) / 40)


def test_metrics_are_nan_when_nothing_sold():
    zeros = pd.Series([0.0, 0.0])
    assert np.isnan(wape(zeros, pd.Series([1.0, 1.0])))
    assert np.isnan(bias(zeros, pd.Series([1.0, 1.0])))


def test_summarize_ranks_methods_and_skips_missing_forecasts():
    results = pd.DataFrame({
        "method": ["good", "good", "bad", "bad", "young"],
        "actual": [10.0, 10.0, 10.0, 10.0, 10.0],
        "forecast": [9.0, 11.0, 0.0, 20.0, np.nan],
    })
    table = summarize(results)
    assert table.index.tolist() == ["good", "bad"]
    assert table.loc["good", "wape"] == pytest.approx(0.1)

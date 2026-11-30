# Retail forecast check

Cleans one million real retail transactions and answers one question:
**which simple sales forecast should a store trust for its weekly stock order, and by how much?**

Data: *Online Retail II*, UCI Machine Learning Repository — real invoice lines from a UK
online retailer, Dec 2009 to Dec 2011. See the dataset page for its citation and license.
The data file is not included in this repo; download it and put it in `data/`.

## What it does

1. **Cleans the invoices and reports every row it removes** — cancellations, postage and fee
   codes, zero or negative quantities and prices, exact duplicates. The counts add up to the
   rows in minus the rows out, so nothing disappears silently.
2. **Builds weekly units per product** for the best sellers by revenue. Weeks without sales
   are filled with 0, and partial first and last weeks are dropped, so a half week never
   looks like a sales collapse.
3. **Backtests three baselines one week ahead** — last week, 4-week average, same week last
   year — over the final 12 weeks. Each forecast only sees data before the week it predicts.
4. **Scores them with WAPE and bias.** WAPE (total miss / total sold) does not explode on slow
   sellers the way MAPE does. Bias shows the direction: positive means overstock risk,
   negative means stockout risk.

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    python -m pytest -q               # 10 tests
    python run.py data/online_retail_II.xlsx --top 20 --holdout 12

The first run reads the Excel file (slow, a few minutes) and caches it as `.pkl`;
later runs take seconds. Output goes to `report/`.

## Results

<!-- Fill in from your own run: the cleaning counts and the backtest table. -->

## Limits

- Baselines only. A real model (seasonality, promotions, price changes) should be judged the
  same way and kept only if it beats these.
- One week ahead. Stock orders with longer lead times need a longer horizon.
- No cost data in this dataset, so it measures units and revenue, not gross profit.

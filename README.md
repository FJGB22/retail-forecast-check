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

Full run on the 2009-2011 file (`--top 20 --holdout 12`), about a minute after the Excel cache exists.

**Cleaning:** 1,067,371 rows in, 1,003,213 out. Each removed row is counted once, under the first rule it breaks:

| Removed because | Rows |
|---|---:|
| Exact duplicate line | 33,663 |
| Cancelled invoice (`C...`) | 19,494 |
| Not a product code (postage, fees, adjustments) | 4,885 |
| Quantity zero or negative | 3,426 |
| Price zero or negative | 2,690 |
| Missing date | 0 |
| **Total removed** | **64,158** |

**Backtest:** top 20 products by revenue, 104 full weeks (2009-12-07 to 2011-11-28),
one week ahead over the last 12 weeks (2011-09-12 to 2011-11-28), 240 forecasts per method.

| Method | WAPE | Bias |
|---|---:|---:|
| 4-week average | 44.6% | -18.4% |
| Last week | 54.6% | -7.7% |
| Same week last year | 72.5% | -1.0% |

![WAPE by method](docs/wape_by_method.png)

**What it means for a stock order:**

- The 4-week average misses least overall, but it under-forecasts by 18%, so trusting it means running out.
- The reason is the season: these 12 weeks are the pre-Christmas run-up. Average weekly units for the 20 products
  rose from 6,245 in the 12 weeks before to 11,228, and a trailing average always lags a rise like that.
- Same week last year gets the level right (bias -1%; the same weeks in 2010 averaged 11,112 units) but the
  week-to-week timing wrong, so its errors are large in both directions and cancel out in the bias.
- Next step: a forecast that takes last year's level and this year's recent trend, judged by this same backtest.

## Limits

- Baselines only. A real model (seasonality, promotions, price changes) should be judged the
  same way and kept only if it beats these.
- One week ahead. Stock orders with longer lead times need a longer horizon.
- No cost data in this dataset, so it measures units and revenue, not gross profit.

# Gold Contract Radar

An auditable research dashboard for comparing relative prices across MCX Gold Mini, Gold Ten, Gold Guinea, and Gold Petal futures. Built for Hack in Hills '26 (Commodity Derivatives Intelligence), then hardened as a portfolio project. It is an educational research tool, not trading advice or a production execution system.

## What it does

- Validates daily Bhavcopy CSVs, keeps supported `FUTCOM` rows, and deduplicates by trade date, symbol, and expiry.
- Converts quotes to INR per gram of fine gold, then compares exact-expiry, matching maturity rank, or all-pairs spreads.
- Keeps each pair and expiry history separate. Rolling spread statistics use only the prior ten pair observations; no signal is emitted for incomplete or zero-dispersion histories.
- Simulates both legs at a real, positive, recorded open on the next observed session. It never substitutes the closing quote or invents an exit at the entry price.
- Separates gross results, side-specific fees and modeled slippage. It shows unresolved positions and suppresses unsupported profitability claims.

## Quick start

Requires Python 3.13. The versions of direct dependencies tested are pinned in `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```

Open the loopback URL printed by Streamlit. On macOS/Linux use `.venv/bin/python` instead. To explicitly export CSV and Parquet snapshots, run `python -c "from src.pipeline import MCXDataPipeline; _, report = MCXDataPipeline().ingest_all(); print(report)"` with the same virtual environment. Launching the dashboard does not overwrite the tracked snapshots.

## Dashboard

Run the Streamlit command above to inspect contract snapshots, spreads, backtests, coverage, and data quality locally. Screenshots containing exchange market data are intentionally not distributed.

## Pipeline

```mermaid
flowchart LR
    A["Daily Bhavcopy CSV"] --> B["Validate schema, dates & supported contracts"]
    B --> C["Deduplicate and normalize quotes"]
    C --> D["Build exact-expiry spread series"]
    D --> E["Lagged rolling statistics at close"]
    E --> F["Next observed open: validate two legs & expiry"]
    F --> G["Buy/sell-specific costs and realized P&L"]
    G --> H["Streamlit dashboard and trade log"]
```

## Contract math

The model uses `normalized quote = raw INR quote / (quotation grams x purity fraction)`. A full lot is `raw INR quote x physical lot grams / quotation grams`.

| Contract | Lot (g) | Quote unit (g) | Fineness | Fine gold per quote (g) |
|---|---:|---:|---:|---:|
| GOLDM | 100 | 10 | 995/1000 | 9.950 |
| GOLDTEN | 10 | 10 | 999/1000 | 9.990 |
| GOLDGUINEA | 8 | 8 | 999/1000 | 7.992 |
| GOLDPETAL | 1 | 1 | 999/1000 | 0.999 |

See [MCX gold contracts](https://www.mcxindia.com/en/products/bullion/gold) for expiry-specific specifications. The engine uses a fixed table for the bundled historical sample; independently check the relevant exchange circulars before applying it to other contract periods.

## Verification on the bundled sample

| Check | Observed result |
|---|---|
| CSVs accepted | 15 / 15 |
| Raw rows scanned | 236,289 |
| Deduplicated supported gold rows | 360 |
| Observed sessions | 15, from 2026-08-28 to 2026-10-01; not continuous |
| Default exact-expiry simulation | 0 completed trades; 6 positions remain open/unresolved |
| Realized gross/net P&L | INR 0 for closed positions only, not a return estimate |

No external market series or fake backtest outcomes were added. The repository's pre-existing files identify the data as MCX daily Bhavcopy; file contents and date coverage were checked locally, but the source exports and redistribution terms were not independently authenticated. Obtain additional permitted exports through the [MCX Bhavcopy page](https://www.mcxindia.com/market-data/bhavcopy) and drop compatible files into `data/raw/`. Use the manual download route unless you have permission for automated access. Network-free tests do not require the automated downloader. Check the exchange terms before publishing raw or derived market data.

### Backtest limits

- Simulated 100g of equivalent fine-gold exposure per leg is a normalized research unit, not an integer-lot hedge. Neither inventory/margin requirements nor order book fills are modeled.
- Volume, open interest, and value filters use both legs' **signal-day** observations. They are daily activity proxies, not a guarantee of fill at the next open.
- The expiry guard is a configurable calendar-day buffer. Missing one leg's open near expiry can leave the exit unresolved. Nothing is filled at or after expiry; official tender/delivery calendars are not modeled.
- Brokerage, levies, and slippage are editable modeling assumptions and not a live fee schedule. Duties apply to the actual modeled buy or sell turnover. No verified-loss denominator means profit factor is unavailable, not 99.
- The app displays realized trades only; realized P&L and drawdown are not mark-to-market. Missing market sessions and an incomplete history prevent claims of statistical significance, profitability, or future performance.

## Tests and CI

The regression suite covers schema and duplicate handling, normalized quote math, strict lagged signals, valid next-open fills, two-leg liquidity, expiry blocks, missing exit prices, side-specific costs, and five-tab Streamlit startup. GitHub Actions runs the suite on pull requests and pushes to `main`.

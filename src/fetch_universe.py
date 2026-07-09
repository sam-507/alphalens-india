from pathlib import Path
from datetime import datetime, timezone
import time

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

UNIVERSE_FILE = DATA_DIR / "nifty500_universe.csv"
OUTPUT_FILE = DATA_DIR / "market_snapshot.csv"


def safe_value(value):
    """Return None for missing or invalid values."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def fetch_stock_snapshot(ticker):
    """Fetch market data for one stock."""

    try:
        stock = yf.Ticker(ticker)

        # fast_info is generally lighter than requesting full company info
        fast_info = stock.fast_info

        price = safe_value(fast_info.get("lastPrice"))
        market_cap = safe_value(fast_info.get("marketCap"))
        year_high = safe_value(fast_info.get("yearHigh"))
        year_low = safe_value(fast_info.get("yearLow"))
        previous_close = safe_value(fast_info.get("previousClose"))

        return {
            "yahoo_ticker": ticker,
            "current_price": price,
            "previous_close": previous_close,
            "market_cap": market_cap,
            "52_week_high": year_high,
            "52_week_low": year_low,
            "fetch_status": "success",
            "error_message": None,
        }

    except Exception as error:
        return {
            "yahoo_ticker": ticker,
            "current_price": None,
            "previous_close": None,
            "market_cap": None,
            "52_week_high": None,
            "52_week_low": None,
            "fetch_status": "failed",
            "error_message": str(error)[:300],
        }


def fetch_market_snapshot():
    """Fetch latest market snapshot for the entire stock universe."""

    print("Loading Nifty 500 universe...")

    universe = pd.read_csv(UNIVERSE_FILE)

    if "yahoo_ticker" not in universe.columns:
        raise ValueError(
            "Column 'yahoo_ticker' not found in universe file."
        )

    tickers = universe["yahoo_ticker"].dropna().unique().tolist()

    print(f"Found {len(tickers)} tickers.")
    print("Starting market-data collection...\n")

    results = []

    for index, ticker in enumerate(tickers, start=1):

        result = fetch_stock_snapshot(ticker)
        results.append(result)

        status = result["fetch_status"]

        print(
            f"[{index}/{len(tickers)}] "
            f"{ticker}: {status}"
        )

        # Small pause to reduce pressure on the free data source
        time.sleep(0.15)

    snapshot = pd.DataFrame(results)

    # Add timestamp
    snapshot["fetched_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    # Merge company metadata from universe
    metadata_columns = [
        column
        for column in [
            "company_name",
            "industry",
            "symbol",
            "yahoo_ticker",
        ]
        if column in universe.columns
    ]

    snapshot = snapshot.merge(
        universe[metadata_columns],
        on="yahoo_ticker",
        how="left",
    )

    # Calculate distance from 52-week high
    snapshot["pct_below_52_week_high"] = (
        (
            snapshot["current_price"]
            - snapshot["52_week_high"]
        )
        / snapshot["52_week_high"]
    ) * 100

    snapshot.to_csv(OUTPUT_FILE, index=False)

    successful = (
        snapshot["fetch_status"] == "success"
    ).sum()

    failed = (
        snapshot["fetch_status"] == "failed"
    ).sum()

    print("\n-------------------------------")
    print("Market-data collection complete")
    print("-------------------------------")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    fetch_market_snapshot()

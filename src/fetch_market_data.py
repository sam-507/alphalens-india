from pathlib import Path
from datetime import datetime, timezone
import time

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

UNIVERSE_FILE = DATA_DIR / "nifty500_universe.csv"
OUTPUT_FILE = DATA_DIR / "market_snapshot.csv"


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def safe_value(value):
    """
    Return None when a value is missing or invalid.
    Otherwise return the original value.
    """

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


# --------------------------------------------------
# FETCH DATA FOR ONE STOCK
# --------------------------------------------------

def fetch_stock_snapshot(ticker):
    """
    Fetch basic market data for a single stock
    using Yahoo Finance via yfinance.
    """

    try:
        stock = yf.Ticker(ticker)

        fast_info = stock.fast_info

        price = safe_value(
            fast_info.get("lastPrice")
        )

        previous_close = safe_value(
            fast_info.get("previousClose")
        )

        market_cap = safe_value(
            fast_info.get("marketCap")
        )

        year_high = safe_value(
            fast_info.get("yearHigh")
        )

        year_low = safe_value(
            fast_info.get("yearLow")
        )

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


# --------------------------------------------------
# FETCH DATA FOR THE COMPLETE NIFTY 500 UNIVERSE
# --------------------------------------------------

def fetch_market_snapshot():

    print("Loading Nifty 500 universe...")

    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError(
            f"Universe file not found: {UNIVERSE_FILE}. "
            "Run fetch_universe.py first."
        )

    universe = pd.read_csv(UNIVERSE_FILE)

    if "yahoo_ticker" not in universe.columns:
        raise ValueError(
            "Column 'yahoo_ticker' not found in "
            "data/nifty500_universe.csv"
        )

    tickers = (
        universe["yahoo_ticker"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    print(f"Found {len(tickers)} stocks.")
    print("Starting market data collection...\n")

    results = []

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        result = fetch_stock_snapshot(ticker)

        results.append(result)

        print(
            f"[{index}/{len(tickers)}] "
            f"{ticker}: "
            f"{result['fetch_status']}"
        )

        # Small delay to reduce pressure on the
        # free Yahoo Finance data source.
        time.sleep(0.15)

    snapshot = pd.DataFrame(results)

    # --------------------------------------------------
    # ADD FETCH TIMESTAMP
    # --------------------------------------------------

    snapshot["fetched_at_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    # --------------------------------------------------
    # MERGE COMPANY INFORMATION
    # --------------------------------------------------

    metadata_columns = [
        column
        for column in [
            "company_name",
            "industry",
            "symbol",
            "series",
            "isin_code",
            "yahoo_ticker",
        ]
        if column in universe.columns
    ]

    snapshot = snapshot.merge(
        universe[metadata_columns],
        on="yahoo_ticker",
        how="left",
    )

    # --------------------------------------------------
    # CALCULATE PRICE SIGNALS
    # --------------------------------------------------

    snapshot[
        "pct_below_52_week_high"
    ] = (
        (
            snapshot["current_price"]
            - snapshot["52_week_high"]
        )
        / snapshot["52_week_high"]
    ) * 100

    snapshot[
        "pct_above_52_week_low"
    ] = (
        (
            snapshot["current_price"]
            - snapshot["52_week_low"]
        )
        / snapshot["52_week_low"]
    ) * 100

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    successful = (
        snapshot["fetch_status"] == "success"
    ).sum()

    failed = (
        snapshot["fetch_status"] == "failed"
    ).sum()

    success_rate = (
        successful / len(snapshot) * 100
        if len(snapshot) > 0
        else 0
    )

    print("\n================================")
    print("Market data collection complete")
    print("================================")

    print(f"Total stocks: {len(snapshot)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {success_rate:.2f}%")

    print(
        f"\nFile saved to:\n{OUTPUT_FILE}"
    )

    if failed > 0:

        failed_tickers = snapshot[
            snapshot["fetch_status"] == "failed"
        ][
            [
                "yahoo_ticker",
                "error_message"
            ]
        ]

        print("\nFailed tickers:")

        print(
            failed_tickers.to_string(
                index=False
            )
        )


# --------------------------------------------------
# RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":
    fetch_market_snapshot()

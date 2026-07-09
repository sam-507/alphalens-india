from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

UNIVERSE_FILE = DATA_DIR / "nifty500_universe.csv"
OUTPUT_FILE = DATA_DIR / "price_history.csv"


# --------------------------------------------------
# FETCH PRICE HISTORY
# --------------------------------------------------

def fetch_price_history():

    print("Loading Nifty 500 universe...")

    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError(
            f"Universe file not found: {UNIVERSE_FILE}"
        )

    universe = pd.read_csv(UNIVERSE_FILE)

    if "yahoo_ticker" not in universe.columns:
        raise ValueError(
            "Column 'yahoo_ticker' not found."
        )

    tickers = (
        universe["yahoo_ticker"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    print(f"Found {len(tickers)} stocks.")
    print("Downloading 2 years of price history...\n")

    # Download all stocks together.
    # This is much faster than making 500 individual requests.

    data = yf.download(
        tickers=tickers,
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=True,
    )

    print("\nDownload complete.")
    print("Processing price history...")

    all_prices = []

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        try:

            ticker_data = data[ticker].copy()

            ticker_data = (
                ticker_data
                .reset_index()
            )

            ticker_data.columns = [
                str(column).lower()
                for column in ticker_data.columns
            ]

            ticker_data[
                "yahoo_ticker"
            ] = ticker

            ticker_data = ticker_data[
                [
                    "date",
                    "yahoo_ticker",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                ]
            ]

            ticker_data = ticker_data.dropna(
                subset=["close"]
            )

            all_prices.append(ticker_data)

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: "
                f"{len(ticker_data)} rows"
            )

        except Exception as error:

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: FAILED - {error}"
            )

    if not all_prices:
        raise ValueError(
            "No price data was successfully processed."
        )

    price_history = pd.concat(
        all_prices,
        ignore_index=True
    )

    # Add collection timestamp

    price_history["fetched_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # Sort cleanly

    price_history = price_history.sort_values(
        by=[
            "yahoo_ticker",
            "date"
        ]
    )

    # Save CSV

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    price_history.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Summary

    successful_tickers = (
        price_history["yahoo_ticker"]
        .nunique()
    )

    total_rows = len(price_history)

    print("\n================================")
    print("Price history collection complete")
    print("================================")

    print(
        f"Stocks with history: "
        f"{successful_tickers}/{len(tickers)}"
    )

    print(
        f"Total price rows: "
        f"{total_rows:,}"
    )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    fetch_price_history()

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
OUTPUT_FILE = DATA_DIR / "fundamentals.csv"


# --------------------------------------------------
# SAFE VALUE HELPER
# --------------------------------------------------

def safe_value(data, key):
    """
    Safely retrieve a value from a dictionary.
    Returns None if missing or invalid.
    """

    value = data.get(key)

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


# --------------------------------------------------
# FETCH ONE COMPANY
# --------------------------------------------------

def fetch_company_fundamentals(ticker):

    try:

        stock = yf.Ticker(ticker)

        info = stock.info

        return {

            "yahoo_ticker": ticker,

            # Company information
            "company_name": safe_value(
                info,
                "longName"
            ),

            "sector": safe_value(
                info,
                "sector"
            ),

            "industry_yahoo": safe_value(
                info,
                "industry"
            ),

            # Market information
            "current_price": safe_value(
                info,
                "currentPrice"
            ),

            "market_cap": safe_value(
                info,
                "marketCap"
            ),

            "enterprise_value": safe_value(
                info,
                "enterpriseValue"
            ),

            # Valuation
            "trailing_pe": safe_value(
                info,
                "trailingPE"
            ),

            "forward_pe": safe_value(
                info,
                "forwardPE"
            ),

            "price_to_book": safe_value(
                info,
                "priceToBook"
            ),

            "enterprise_to_ebitda": safe_value(
                info,
                "enterpriseToEbitda"
            ),

            # Growth
            "revenue_growth": safe_value(
                info,
                "revenueGrowth"
            ),

            "earnings_growth": safe_value(
                info,
                "earningsGrowth"
            ),

            # Profitability
            "return_on_equity": safe_value(
                info,
                "returnOnEquity"
            ),

            "return_on_assets": safe_value(
                info,
                "returnOnAssets"
            ),

            "operating_margin": safe_value(
                info,
                "operatingMargins"
            ),

            "profit_margin": safe_value(
                info,
                "profitMargins"
            ),

            # Balance sheet
            "debt_to_equity": safe_value(
                info,
                "debtToEquity"
            ),

            "total_debt": safe_value(
                info,
                "totalDebt"
            ),

            "total_cash": safe_value(
                info,
                "totalCash"
            ),

            # Cash flow
            "operating_cash_flow": safe_value(
                info,
                "operatingCashflow"
            ),

            "free_cash_flow": safe_value(
                info,
                "freeCashflow"
            ),

            # Share information
            "shares_outstanding": safe_value(
                info,
                "sharesOutstanding"
            ),

            "dividend_yield": safe_value(
                info,
                "dividendYield"
            ),

            "beta": safe_value(
                info,
                "beta"
            ),

            # Data quality
            "fetch_status": "success",
            "error_message": None,
        }

    except Exception as error:

        return {

            "yahoo_ticker": ticker,

            "fetch_status": "failed",

            "error_message": str(error)[:500],
        }


# --------------------------------------------------
# FETCH COMPLETE UNIVERSE
# --------------------------------------------------

def fetch_fundamentals():

    print("Loading Nifty 500 universe...")

    if not UNIVERSE_FILE.exists():

        raise FileNotFoundError(
            f"Universe file not found: "
            f"{UNIVERSE_FILE}"
        )

    universe = pd.read_csv(
        UNIVERSE_FILE
    )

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

    print(
        f"Found {len(tickers)} stocks."
    )

    print(
        "Starting fundamentals collection...\n"
    )

    results = []

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        result = (
            fetch_company_fundamentals(
                ticker
            )
        )

        results.append(result)

        print(
            f"[{index}/{len(tickers)}] "
            f"{ticker}: "
            f"{result['fetch_status']}"
        )

        # Conservative delay to reduce
        # risk of throttling
        time.sleep(0.25)

    fundamentals = pd.DataFrame(
        results
    )

    # Add timestamp

    fundamentals[
        "fetched_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    # Merge official universe metadata

    metadata_columns = [
        column
        for column in [
            "symbol",
            "industry",
            "isin_code",
            "yahoo_ticker",
        ]
        if column in universe.columns
    ]

    fundamentals = fundamentals.merge(
        universe[metadata_columns],
        on="yahoo_ticker",
        how="left",
    )

    # Save

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fundamentals.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Summary

    successful = (
        fundamentals[
            "fetch_status"
        ] == "success"
    ).sum()

    failed = (
        fundamentals[
            "fetch_status"
        ] == "failed"
    ).sum()

    print("\n================================")
    print("Fundamentals collection complete")
    print("================================")

    print(
        f"Total stocks: "
        f"{len(fundamentals)}"
    )

    print(
        f"Successful: "
        f"{successful}"
    )

    print(
        f"Failed: "
        f"{failed}"
    )

    if len(fundamentals) > 0:

        success_rate = (
            successful
            / len(fundamentals)
            * 100
        )

        print(
            f"Success rate: "
            f"{success_rate:.2f}%"
        )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )

    # Data completeness report

    important_columns = [

        "trailing_pe",
        "price_to_book",
        "enterprise_to_ebitda",
        "revenue_growth",
        "return_on_equity",
        "debt_to_equity",
        "free_cash_flow",
    ]

    print("\nData completeness:")

    for column in important_columns:

        if column in fundamentals.columns:

            available = (
                fundamentals[column]
                .notna()
                .sum()
            )

            percentage = (
                available
                / len(fundamentals)
                * 100
            )

            print(
                f"{column}: "
                f"{available}/{len(fundamentals)} "
                f"({percentage:.1f}%)"
            )


if __name__ == "__main__":
    fetch_fundamentals()

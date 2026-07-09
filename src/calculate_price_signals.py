from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

PRICE_HISTORY_FILE = DATA_DIR / "price_history.csv"
UNIVERSE_FILE = DATA_DIR / "nifty500_universe.csv"
OUTPUT_FILE = DATA_DIR / "price_signals.csv"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def safe_return(current_price, past_price):
    """Calculate percentage return safely."""

    if pd.isna(current_price) or pd.isna(past_price):
        return np.nan

    if past_price == 0:
        return np.nan

    return ((current_price / past_price) - 1) * 100


def get_past_price(stock_data, trading_days_ago):
    """
    Return closing price approximately N trading days ago.

    Uses available rows rather than calendar days.
    """

    if len(stock_data) <= trading_days_ago:
        return np.nan

    return stock_data.iloc[-(trading_days_ago + 1)]["close"]


def calculate_max_drawdown(close_prices):
    """Calculate maximum drawdown in percentage terms."""

    if close_prices.empty:
        return np.nan

    rolling_peak = close_prices.cummax()

    drawdown = (
        (close_prices - rolling_peak)
        / rolling_peak
    ) * 100

    return drawdown.min()


# --------------------------------------------------
# CALCULATE SIGNALS FOR ONE STOCK
# --------------------------------------------------

def calculate_stock_signals(ticker, stock_data):

    stock_data = stock_data.copy()

    stock_data["date"] = pd.to_datetime(
        stock_data["date"]
    )

    stock_data = stock_data.sort_values("date")

    stock_data = stock_data.dropna(
        subset=["close"]
    )

    if stock_data.empty:
        return None

    current_price = stock_data.iloc[-1]["close"]
    latest_date = stock_data.iloc[-1]["date"]

    # Approximate trading-day windows
    price_1m = get_past_price(stock_data, 21)
    price_3m = get_past_price(stock_data, 63)
    price_6m = get_past_price(stock_data, 126)
    price_1y = get_past_price(stock_data, 252)

    return_1m = safe_return(
        current_price,
        price_1m
    )

    return_3m = safe_return(
        current_price,
        price_3m
    )

    return_6m = safe_return(
        current_price,
        price_6m
    )

    return_1y = safe_return(
        current_price,
        price_1y
    )

    # Moving averages

    moving_average_50 = (
        stock_data["close"]
        .rolling(window=50)
        .mean()
        .iloc[-1]
    )

    moving_average_200 = (
        stock_data["close"]
        .rolling(window=200)
        .mean()
        .iloc[-1]
    )

    pct_vs_ma50 = safe_return(
        current_price,
        moving_average_50
    )

    pct_vs_ma200 = safe_return(
        current_price,
        moving_average_200
    )

    # 52-week range

    last_252_days = stock_data.tail(252)

    high_52_week = last_252_days["high"].max()
    low_52_week = last_252_days["low"].min()

    pct_below_52_week_high = safe_return(
        current_price,
        high_52_week
    )

    pct_above_52_week_low = safe_return(
        current_price,
        low_52_week
    )

    # Volatility

    daily_returns = (
        stock_data["close"]
        .pct_change()
        .dropna()
    )

    annualized_volatility = (
        daily_returns.std()
        * np.sqrt(252)
        * 100
    )

    # Maximum drawdown

    max_drawdown = calculate_max_drawdown(
        stock_data["close"]
    )

    return {
        "yahoo_ticker": ticker,
        "latest_date": latest_date.date(),
        "current_price": current_price,

        "return_1m_pct": return_1m,
        "return_3m_pct": return_3m,
        "return_6m_pct": return_6m,
        "return_1y_pct": return_1y,

        "ma_50": moving_average_50,
        "ma_200": moving_average_200,

        "pct_vs_ma50": pct_vs_ma50,
        "pct_vs_ma200": pct_vs_ma200,

        "52_week_high": high_52_week,
        "52_week_low": low_52_week,

        "pct_below_52_week_high": (
            pct_below_52_week_high
        ),

        "pct_above_52_week_low": (
            pct_above_52_week_low
        ),

        "annualized_volatility_pct": (
            annualized_volatility
        ),

        "max_drawdown_pct": max_drawdown,
    }


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def calculate_price_signals():

    print("Loading historical price data...")

    if not PRICE_HISTORY_FILE.exists():
        raise FileNotFoundError(
            f"Price history not found: "
            f"{PRICE_HISTORY_FILE}"
        )

    price_history = pd.read_csv(
        PRICE_HISTORY_FILE
    )

    print(
        f"Loaded {len(price_history):,} "
        f"historical price rows."
    )

    tickers = (
        price_history["yahoo_ticker"]
        .dropna()
        .unique()
        .tolist()
    )

    print(
        f"Calculating signals for "
        f"{len(tickers)} stocks...\n"
    )

    results = []

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        stock_data = price_history[
            price_history["yahoo_ticker"]
            == ticker
        ]

        try:

            signals = calculate_stock_signals(
                ticker,
                stock_data
            )

            if signals is not None:
                results.append(signals)

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: success"
            )

        except Exception as error:

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: FAILED - {error}"
            )

    signals_df = pd.DataFrame(results)

    # --------------------------------------------------
    # MERGE COMPANY METADATA
    # --------------------------------------------------

    if UNIVERSE_FILE.exists():

        universe = pd.read_csv(
            UNIVERSE_FILE
        )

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

        signals_df = signals_df.merge(
            universe[metadata_columns],
            on="yahoo_ticker",
            how="left",
        )

    # Add calculation timestamp

    signals_df["calculated_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # Sort by ticker

    signals_df = signals_df.sort_values(
        by="yahoo_ticker"
    )

    # Save

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    signals_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n================================")
    print("Price signal calculation complete")
    print("================================")

    print(
        f"Stocks analyzed: "
        f"{len(signals_df)}"
    )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )

    print("\nSample signals:")

    sample_columns = [
        column
        for column in [
            "yahoo_ticker",
            "current_price",
            "return_3m_pct",
            "return_1y_pct",
            "pct_below_52_week_high",
            "annualized_volatility_pct",
            "max_drawdown_pct",
        ]
        if column in signals_df.columns
    ]

    print(
        signals_df[
            sample_columns
        ].head(10).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    calculate_price_signals()

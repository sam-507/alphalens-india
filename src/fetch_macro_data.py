from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_FILE = DATA_DIR / "macro_data.csv"


# Yahoo Finance-compatible macro-market proxies
MACRO_TICKERS = {
    "crude_oil": "CL=F",
    "brent_oil": "BZ=F",
    "gold": "GC=F",
    "usd_inr": "INR=X",
    "us_10y_yield": "^TNX",
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "india_vix": "^INDIAVIX",
}


def calculate_return(series, days):

    if len(series) <= days:
        return None

    current = series.iloc[-1]
    previous = series.iloc[-(days + 1)]

    if previous == 0:
        return None

    return (
        (current / previous) - 1
    ) * 100


def fetch_macro_data():

    print("Starting macro data collection...\n")

    results = []

    for indicator, ticker in MACRO_TICKERS.items():

        print(
            f"Fetching {indicator}: {ticker}"
        )

        try:

            data = yf.download(
                ticker,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )

            if data.empty:

                results.append({
                    "indicator": indicator,
                    "ticker": ticker,
                    "fetch_status": "no_data",
                })

                continue

            close = (
                data["Close"]
                .dropna()
                .squeeze()
            )

            current_value = close.iloc[-1]

            return_1m = calculate_return(
                close,
                21
            )

            return_3m = calculate_return(
                close,
                63
            )

            return_6m = calculate_return(
                close,
                126
            )

            latest_date = (
                close.index[-1]
            )

            results.append({

                "indicator": indicator,

                "ticker": ticker,

                "latest_date": latest_date,

                "current_value": current_value,

                "return_1m_pct": return_1m,

                "return_3m_pct": return_3m,

                "return_6m_pct": return_6m,

                "fetch_status": "success",

            })

        except Exception as error:

            results.append({

                "indicator": indicator,

                "ticker": ticker,

                "fetch_status": "failed",

                "error_message": str(error)[:500],

            })

    macro = pd.DataFrame(
        results
    )

    macro["fetched_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    macro.to_csv(
        OUTPUT_FILE,
        index=False
    )

    successful = (
        macro["fetch_status"]
        == "success"
    ).sum()

    failed = (
        macro["fetch_status"]
        == "failed"
    ).sum()

    no_data = (
        macro["fetch_status"]
        == "no_data"
    ).sum()

    print("\n================================")
    print("Macro data collection complete")
    print("================================")

    print(
        f"Indicators: {len(macro)}"
    )

    print(
        f"Successful: {successful}"
    )

    print(
        f"No data: {no_data}"
    )

    print(
        f"Failed: {failed}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nMacro snapshot:")

    display_columns = [

        column

        for column in [

            "indicator",
            "current_value",
            "return_1m_pct",
            "return_3m_pct",
            "return_6m_pct",
            "fetch_status",

        ]

        if column in macro.columns

    ]

    print(

        macro[
            display_columns
        ].to_string(
            index=False
        )

    )


if __name__ == "__main__":
    fetch_macro_data()

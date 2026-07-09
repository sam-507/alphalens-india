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
OUTPUT_FILE = DATA_DIR / "quarterly_fundamentals.csv"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_value(statement, possible_names, date):
    """
    Try multiple possible row names and return the
    first valid value found for a given reporting date.
    """

    if statement is None or statement.empty:
        return None

    for name in possible_names:

        if name in statement.index:

            try:
                value = statement.loc[name, date]

                if pd.notna(value):
                    return value

            except Exception:
                continue

    return None


# --------------------------------------------------
# FETCH ONE COMPANY
# --------------------------------------------------

def fetch_company_quarterly_data(ticker):

    try:

        stock = yf.Ticker(ticker)

        income = stock.quarterly_income_stmt
        balance = stock.quarterly_balance_sheet
        cashflow = stock.quarterly_cashflow

        all_dates = set()

        if income is not None and not income.empty:
            all_dates.update(income.columns)

        if balance is not None and not balance.empty:
            all_dates.update(balance.columns)

        if cashflow is not None and not cashflow.empty:
            all_dates.update(cashflow.columns)

        all_dates = sorted(
            all_dates,
            reverse=True
        )

        rows = []

        for date in all_dates:

            revenue = get_value(
                income,
                [
                    "Total Revenue",
                    "Operating Revenue",
                ],
                date
            )

            gross_profit = get_value(
                income,
                [
                    "Gross Profit",
                ],
                date
            )

            operating_income = get_value(
                income,
                [
                    "Operating Income",
                    "EBIT",
                ],
                date
            )

            ebitda = get_value(
                income,
                [
                    "EBITDA",
                    "Normalized EBITDA",
                ],
                date
            )

            net_income = get_value(
                income,
                [
                    "Net Income",
                    "Net Income Common Stockholders",
                ],
                date
            )

            total_debt = get_value(
                balance,
                [
                    "Total Debt",
                ],
                date
            )

            cash = get_value(
                balance,
                [
                    "Cash Cash Equivalents And Short Term Investments",
                    "Cash And Cash Equivalents",
                    "Cash Financial",
                ],
                date
            )

            stockholder_equity = get_value(
                balance,
                [
                    "Stockholders Equity",
                    "Total Equity Gross Minority Interest",
                ],
                date
            )

            operating_cash_flow = get_value(
                cashflow,
                [
                    "Operating Cash Flow",
                    "Total Cash From Operating Activities",
                ],
                date
            )

            capital_expenditure = get_value(
                cashflow,
                [
                    "Capital Expenditure",
                    "Capital Expenditures",
                ],
                date
            )

            free_cash_flow = get_value(
                cashflow,
                [
                    "Free Cash Flow",
                ],
                date
            )

            # If Yahoo does not directly provide FCF,
            # estimate it from operating cash flow + capex.
            # Yahoo often represents capex as a negative value.

            if (
                free_cash_flow is None
                and operating_cash_flow is not None
                and capital_expenditure is not None
            ):
                free_cash_flow = (
                    operating_cash_flow
                    + capital_expenditure
                )

            rows.append(
                {
                    "yahoo_ticker": ticker,
                    "report_date": date,
                    "revenue": revenue,
                    "gross_profit": gross_profit,
                    "operating_income": operating_income,
                    "ebitda": ebitda,
                    "net_income": net_income,
                    "total_debt": total_debt,
                    "cash_and_equivalents": cash,
                    "stockholder_equity": stockholder_equity,
                    "operating_cash_flow": operating_cash_flow,
                    "capital_expenditure": capital_expenditure,
                    "free_cash_flow": free_cash_flow,
                    "fetch_status": "success",
                    "error_message": None,
                }
            )

        if not rows:

            return [
                {
                    "yahoo_ticker": ticker,
                    "report_date": None,
                    "fetch_status": "no_data",
                    "error_message": "No quarterly statements available",
                }
            ]

        return rows

    except Exception as error:

        return [
            {
                "yahoo_ticker": ticker,
                "report_date": None,
                "fetch_status": "failed",
                "error_message": str(error)[:500],
            }
        ]


# --------------------------------------------------
# FETCH COMPLETE UNIVERSE
# --------------------------------------------------

def fetch_quarterly_fundamentals():

    print("Loading Nifty 500 universe...")

    if not UNIVERSE_FILE.exists():

        raise FileNotFoundError(
            f"Universe file not found: {UNIVERSE_FILE}"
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
        "Starting quarterly fundamentals collection...\n"
    )

    all_rows = []

    successful = 0
    no_data = 0
    failed = 0

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        rows = fetch_company_quarterly_data(
            ticker
        )

        all_rows.extend(rows)

        statuses = {
            row.get("fetch_status")
            for row in rows
        }

        if "success" in statuses:
            successful += 1
            status = "success"

        elif "no_data" in statuses:
            no_data += 1
            status = "no_data"

        else:
            failed += 1
            status = "failed"

        print(
            f"[{index}/{len(tickers)}] "
            f"{ticker}: {status} "
            f"({len(rows)} rows)"
        )

        # Conservative pause for free source
        time.sleep(0.20)

    quarterly = pd.DataFrame(
        all_rows
    )

    quarterly["fetched_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # Merge company metadata

    metadata_columns = [
        column
        for column in [
            "symbol",
            "company_name",
            "industry",
            "yahoo_ticker",
        ]
        if column in universe.columns
    ]

    quarterly = quarterly.merge(
        universe[metadata_columns],
        on="yahoo_ticker",
        how="left"
    )

    # Sort by ticker and latest quarter first

    if "report_date" in quarterly.columns:

        quarterly["report_date"] = pd.to_datetime(
            quarterly["report_date"],
            errors="coerce"
        )

        quarterly = quarterly.sort_values(
            by=[
                "yahoo_ticker",
                "report_date"
            ],
            ascending=[
                True,
                False
            ]
        )

    # Save

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    quarterly.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n================================")
    print("Quarterly fundamentals complete")
    print("================================")

    print(
        f"Total companies: {len(tickers)}"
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
        f"Total quarterly rows: "
        f"{len(quarterly):,}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    # Data completeness

    important_columns = [
        "revenue",
        "operating_income",
        "ebitda",
        "net_income",
        "total_debt",
        "operating_cash_flow",
        "free_cash_flow",
    ]

    print("\nData completeness:")

    for column in important_columns:

        if column in quarterly.columns:

            available = (
                quarterly[column]
                .notna()
                .sum()
            )

            percentage = (
                available
                / len(quarterly)
                * 100
            )

            print(
                f"{column}: "
                f"{available}/{len(quarterly)} "
                f"({percentage:.1f}%)"
            )


if __name__ == "__main__":
    fetch_quarterly_fundamentals()

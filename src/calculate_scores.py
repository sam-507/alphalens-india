from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

FUNDAMENTALS_FILE = DATA_DIR / "fundamentals.csv"
PRICE_SIGNALS_FILE = DATA_DIR / "price_signals.csv"
OUTPUT_FILE = DATA_DIR / "stock_scores.csv"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def percentile_score(series, higher_is_better=True):
    """
    Convert a metric into a percentile score from 0 to 100.

    Example:
    ROE -> higher is better.
    P/E -> lower is generally better.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    if higher_is_better:
        score = numeric.rank(
            pct=True,
            method="average"
        ) * 100
    else:
        score = (
            1
            - numeric.rank(
                pct=True,
                method="average"
            )
        ) * 100

    return score


def weighted_average_available(
    dataframe,
    score_columns_and_weights
):
    """
    Calculate weighted average using only metrics
    that are actually available for each stock.

    Missing values do not automatically become zero.
    """

    weighted_sum = pd.Series(
        0.0,
        index=dataframe.index
    )

    available_weight = pd.Series(
        0.0,
        index=dataframe.index
    )

    for column, weight in score_columns_and_weights:

        if column not in dataframe.columns:
            continue

        available = dataframe[column].notna()

        weighted_sum.loc[available] += (
            dataframe.loc[available, column]
            * weight
        )

        available_weight.loc[available] += weight

    result = weighted_sum / available_weight

    return result.where(
        available_weight > 0,
        np.nan
    )


# --------------------------------------------------
# MAIN SCORING ENGINE
# --------------------------------------------------

def calculate_scores():

    print("Loading fundamentals and price signals...")

    if not FUNDAMENTALS_FILE.exists():
        raise FileNotFoundError(
            f"Fundamentals file not found: "
            f"{FUNDAMENTALS_FILE}"
        )

    if not PRICE_SIGNALS_FILE.exists():
        raise FileNotFoundError(
            f"Price signals file not found: "
            f"{PRICE_SIGNALS_FILE}"
        )

    fundamentals = pd.read_csv(
        FUNDAMENTALS_FILE
    )

    price_signals = pd.read_csv(
        PRICE_SIGNALS_FILE
    )

    print(
        f"Fundamentals rows: {len(fundamentals)}"
    )

    print(
        f"Price signal rows: {len(price_signals)}"
    )

    # --------------------------------------------------
    # SELECT PRICE COLUMNS
    # --------------------------------------------------

    price_columns = [
        column
        for column in [
            "yahoo_ticker",
            "return_1m_pct",
            "return_3m_pct",
            "return_6m_pct",
            "return_1y_pct",
            "pct_vs_ma50",
            "pct_vs_ma200",
            "pct_below_52_week_high",
            "annualized_volatility_pct",
            "max_drawdown_pct",
        ]
        if column in price_signals.columns
    ]

    df = fundamentals.merge(
        price_signals[price_columns],
        on="yahoo_ticker",
        how="left"
    )

    print(
        f"Merged stocks: {len(df)}"
    )

    # --------------------------------------------------
    # CONVERT IMPORTANT COLUMNS TO NUMERIC
    # --------------------------------------------------

    numeric_columns = [

        # Quality
        "revenue_growth",
        "earnings_growth",
        "return_on_equity",
        "return_on_assets",
        "operating_margin",
        "profit_margin",
        "debt_to_equity",
        "free_cash_flow",

        # Valuation
        "trailing_pe",
        "forward_pe",
        "price_to_book",
        "enterprise_to_ebitda",

        # Price
        "return_3m_pct",
        "return_6m_pct",
        "return_1y_pct",
        "pct_vs_ma200",
        "pct_below_52_week_high",
        "annualized_volatility_pct",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # --------------------------------------------------
    # BUSINESS QUALITY COMPONENTS
    # --------------------------------------------------

    df["score_revenue_growth"] = percentile_score(
        df["revenue_growth"],
        higher_is_better=True
    )

    df["score_earnings_growth"] = percentile_score(
        df["earnings_growth"],
        higher_is_better=True
    )

    df["score_roe"] = percentile_score(
        df["return_on_equity"],
        higher_is_better=True
    )

    df["score_operating_margin"] = percentile_score(
        df["operating_margin"],
        higher_is_better=True
    )

    df["score_profit_margin"] = percentile_score(
        df["profit_margin"],
        higher_is_better=True
    )

    df["score_debt"] = percentile_score(
        df["debt_to_equity"],
        higher_is_better=False
    )

    df["score_free_cash_flow"] = percentile_score(
        df["free_cash_flow"],
        higher_is_better=True
    )

    quality_weights = [

        ("score_revenue_growth", 0.20),
        ("score_earnings_growth", 0.15),
        ("score_roe", 0.20),
        ("score_operating_margin", 0.15),
        ("score_profit_margin", 0.10),
        ("score_debt", 0.10),
        ("score_free_cash_flow", 0.10),

    ]

    df["business_quality_score"] = (
        weighted_average_available(
            df,
            quality_weights
        )
    )

    # --------------------------------------------------
    # VALUATION OPPORTUNITY COMPONENTS
    # --------------------------------------------------

    # Important:
    # Negative P/E and EV/EBITDA values are not treated
    # as "cheap". They are removed from valuation scoring.

    positive_valuation_columns = [
        "trailing_pe",
        "forward_pe",
        "price_to_book",
        "enterprise_to_ebitda",
    ]

    for column in positive_valuation_columns:

        if column in df.columns:

            df.loc[
                df[column] <= 0,
                column
            ] = np.nan

    df["score_trailing_pe"] = percentile_score(
        df["trailing_pe"],
        higher_is_better=False
    )

    df["score_forward_pe"] = percentile_score(
        df["forward_pe"],
        higher_is_better=False
    )

    df["score_price_to_book"] = percentile_score(
        df["price_to_book"],
        higher_is_better=False
    )

    df["score_ev_ebitda"] = percentile_score(
        df["enterprise_to_ebitda"],
        higher_is_better=False
    )

    valuation_weights = [

        ("score_trailing_pe", 0.30),
        ("score_forward_pe", 0.20),
        ("score_price_to_book", 0.20),
        ("score_ev_ebitda", 0.30),

    ]

    df["valuation_opportunity_score"] = (
        weighted_average_available(
            df,
            valuation_weights
        )
    )

    # --------------------------------------------------
    # PRICE SETUP COMPONENTS
    # --------------------------------------------------

    # We deliberately do NOT reward the stocks with the
    # strongest recent returns. Our goal is to avoid
    # merely finding yesterday's winners.

    df["score_distance_from_high"] = percentile_score(
        df["pct_below_52_week_high"],
        higher_is_better=False
    )

    df["score_low_volatility"] = percentile_score(
        df["annualized_volatility_pct"],
        higher_is_better=False
    )

    # Moderate 6-month momentum can be useful.
    # Extreme negative or positive momentum gets less credit.

    if "return_6m_pct" in df.columns:

        df["momentum_distance"] = abs(
            df["return_6m_pct"] - 10
        )

        df["score_moderate_momentum"] = percentile_score(
            df["momentum_distance"],
            higher_is_better=False
        )

    price_weights = [

        ("score_distance_from_high", 0.40),
        ("score_low_volatility", 0.30),
        ("score_moderate_momentum", 0.30),

    ]

    df["price_setup_score"] = (
        weighted_average_available(
            df,
            price_weights
        )
    )

    # --------------------------------------------------
    # DATA COMPLETENESS SCORE
    # --------------------------------------------------

    critical_fields = [

        "revenue_growth",
        "earnings_growth",
        "return_on_equity",
        "operating_margin",
        "debt_to_equity",
        "free_cash_flow",
        "trailing_pe",
        "price_to_book",
        "enterprise_to_ebitda",
        "return_6m_pct",
        "annualized_volatility_pct",

    ]

    available_critical_fields = [
        column
        for column in critical_fields
        if column in df.columns
    ]

    df["data_completeness_pct"] = (
        df[available_critical_fields]
        .notna()
        .mean(axis=1)
        * 100
    )

    # --------------------------------------------------
    # RESEARCH PRIORITY SCORE
    # --------------------------------------------------

    # This is NOT a buy score.
    # It only identifies companies worth deeper research.

    df["research_priority_score"] = (

        df["business_quality_score"] * 0.40
        +
        df["valuation_opportunity_score"] * 0.35
        +
        df["price_setup_score"] * 0.25

    )

    # Penalize very incomplete records.

    df.loc[
        df["data_completeness_pct"] < 50,
        "research_priority_score"
    ] *= 0.75

    # --------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------

    conditions = [

        df["research_priority_score"] >= 75,

        df["research_priority_score"] >= 65,

        df["research_priority_score"] >= 55,

    ]

    choices = [

        "Deep Research",
        "High Priority Watchlist",
        "Monitor",

    ]

    df["research_status"] = np.select(
        conditions,
        choices,
        default="Low Priority"
    )

    # --------------------------------------------------
    # FINAL CLEANUP
    # --------------------------------------------------

    score_columns = [
        column
        for column in df.columns
        if column.startswith("score_")
        or column.endswith("_score")
        or column == "data_completeness_pct"
    ]

    for column in score_columns:

        df[column] = df[column].round(2)

    df["calculated_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    df = df.sort_values(
        by="research_priority_score",
        ascending=False
    )

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n================================")
    print("Stock scoring complete")
    print("================================")

    print(
        f"Stocks scored: {len(df)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nResearch status distribution:")

    print(
        df["research_status"]
        .value_counts()
        .to_string()
    )

    print("\nTop 10 research candidates:")

    display_columns = [
        column
        for column in [
            "symbol",
            "company_name",
            "business_quality_score",
            "valuation_opportunity_score",
            "price_setup_score",
            "research_priority_score",
            "data_completeness_pct",
            "research_status",
        ]
        if column in df.columns
    ]

    print(
        df[
            display_columns
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    calculate_scores()

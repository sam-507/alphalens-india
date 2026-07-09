from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

INFLECTION_FILE = DATA_DIR / "inflection_signals.csv"
OUTPUT_FILE = DATA_DIR / "risk_signals.csv"


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def numeric_value(row, column):
    """Safely return numeric value or NaN."""

    value = row.get(column, np.nan)

    return pd.to_numeric(
        value,
        errors="coerce"
    )


# --------------------------------------------------
# CALCULATE RISK FOR ONE STOCK
# --------------------------------------------------

def calculate_stock_risk(row):

    risk_points = 0
    risk_flags = []

    # ----------------------------------------------
    # 1. LEVERAGE RISK
    # ----------------------------------------------

    debt_to_equity = numeric_value(
        row,
        "debt_to_equity"
    )

    if pd.notna(debt_to_equity):

        if debt_to_equity >= 200:
            risk_points += 15
            risk_flags.append(
                "Very high debt-to-equity"
            )

        elif debt_to_equity >= 100:
            risk_points += 8
            risk_flags.append(
                "Elevated debt-to-equity"
            )

    # ----------------------------------------------
    # 2. NEGATIVE FREE CASH FLOW
    # ----------------------------------------------

    free_cash_flow = numeric_value(
        row,
        "free_cash_flow"
    )

    if pd.notna(free_cash_flow):

        if free_cash_flow < 0:
            risk_points += 10
            risk_flags.append(
                "Negative free cash flow"
            )

    # ----------------------------------------------
    # 3. NEGATIVE OPERATING CASH FLOW
    # ----------------------------------------------

    operating_cash_flow = numeric_value(
        row,
        "operating_cash_flow"
    )

    if pd.notna(operating_cash_flow):

        if operating_cash_flow < 0:
            risk_points += 12
            risk_flags.append(
                "Negative operating cash flow"
            )

    # ----------------------------------------------
    # 4. WEAK PROFITABILITY
    # ----------------------------------------------

    profit_margin = numeric_value(
        row,
        "profit_margin"
    )

    if pd.notna(profit_margin):

        if profit_margin < 0:
            risk_points += 12
            risk_flags.append(
                "Negative profit margin"
            )

        elif profit_margin < 0.03:
            risk_points += 5
            risk_flags.append(
                "Very thin profit margin"
            )

    # ----------------------------------------------
    # 5. NEGATIVE EARNINGS GROWTH
    # ----------------------------------------------

    earnings_growth = numeric_value(
        row,
        "earnings_growth"
    )

    if pd.notna(earnings_growth):

        if earnings_growth <= -0.30:
            risk_points += 10
            risk_flags.append(
                "Severe earnings contraction"
            )

        elif earnings_growth < 0:
            risk_points += 5
            risk_flags.append(
                "Negative earnings growth"
            )

    # ----------------------------------------------
    # 6. QUARTERLY REVENUE DECLINE
    # ----------------------------------------------

    revenue_yoy = numeric_value(
        row,
        "revenue_yoy_pct"
    )

    if pd.notna(revenue_yoy):

        if revenue_yoy <= -20:
            risk_points += 10
            risk_flags.append(
                "Severe YoY revenue decline"
            )

        elif revenue_yoy < 0:
            risk_points += 5
            risk_flags.append(
                "YoY revenue decline"
            )

    # ----------------------------------------------
    # 7. MARGIN DETERIORATION
    # ----------------------------------------------

    margin_change = numeric_value(
        row,
        "operating_margin_change_pp"
    )

    if pd.notna(margin_change):

        if margin_change <= -5:
            risk_points += 10
            risk_flags.append(
                "Severe operating margin contraction"
            )

        elif margin_change <= -2:
            risk_points += 5
            risk_flags.append(
                "Operating margin contraction"
            )

    # ----------------------------------------------
    # 8. DEBT INCREASING
    # ----------------------------------------------

    debt_reduction = numeric_value(
        row,
        "debt_reduction_pct"
    )

    if pd.notna(debt_reduction):

        if debt_reduction <= -30:
            risk_points += 10
            risk_flags.append(
                "Rapid debt increase"
            )

        elif debt_reduction < -10:
            risk_points += 5
            risk_flags.append(
                "Debt increasing"
            )

    # ----------------------------------------------
    # 9. EXTREME VALUATION
    # ----------------------------------------------

    trailing_pe = numeric_value(
        row,
        "trailing_pe"
    )

    if pd.notna(trailing_pe):

        if trailing_pe >= 100:
            risk_points += 10
            risk_flags.append(
                "Extremely high P/E"
            )

        elif trailing_pe >= 60:
            risk_points += 5
            risk_flags.append(
                "High P/E"
            )

    # ----------------------------------------------
    # 10. VOLATILITY RISK
    # ----------------------------------------------

    volatility = numeric_value(
        row,
        "annualized_volatility_pct"
    )

    if pd.notna(volatility):

        if volatility >= 70:
            risk_points += 10
            risk_flags.append(
                "Extreme price volatility"
            )

        elif volatility >= 50:
            risk_points += 5
            risk_flags.append(
                "High price volatility"
            )

    # ----------------------------------------------
    # 11. DRAWDOWN RISK
    # ----------------------------------------------

    max_drawdown = numeric_value(
        row,
        "max_drawdown_pct"
    )

    if pd.notna(max_drawdown):

        if max_drawdown <= -60:
            risk_points += 10
            risk_flags.append(
                "Extreme historical drawdown"
            )

        elif max_drawdown <= -40:
            risk_points += 5
            risk_flags.append(
                "Large historical drawdown"
            )

    # ----------------------------------------------
    # 12. DATA QUALITY RISK
    # ----------------------------------------------

    data_completeness = numeric_value(
        row,
        "data_completeness_pct"
    )

    if pd.notna(data_completeness):

        if data_completeness < 40:
            risk_points += 10
            risk_flags.append(
                "Very low data completeness"
            )

        elif data_completeness < 60:
            risk_points += 5
            risk_flags.append(
                "Low data completeness"
            )

    # ----------------------------------------------
    # CAP RISK SCORE AT 100
    # ----------------------------------------------

    risk_score = min(
        risk_points,
        100
    )

    # ----------------------------------------------
    # CLASSIFICATION
    # ----------------------------------------------

    if risk_score >= 50:
        risk_level = "Very High Risk"

    elif risk_score >= 35:
        risk_level = "High Risk"

    elif risk_score >= 20:
        risk_level = "Moderate Risk"

    elif risk_score > 0:
        risk_level = "Low Risk"

    else:
        risk_level = "No Major Quantitative Flags"

    return pd.Series(
        {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_flag_count": len(
                risk_flags
            ),
            "risk_flags": " | ".join(
                risk_flags
            ),
        }
    )


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def calculate_risk_signals():

    print("Loading inflection signals...")

    if not INFLECTION_FILE.exists():

        raise FileNotFoundError(
            f"Inflection file not found: "
            f"{INFLECTION_FILE}"
        )

    df = pd.read_csv(
        INFLECTION_FILE
    )

    print(
        f"Loaded {len(df)} companies."
    )

    print(
        "Calculating quantitative risk signals...\n"
    )

    risk_results = df.apply(
        calculate_stock_risk,
        axis=1
    )

    df = pd.concat(
        [
            df,
            risk_results
        ],
        axis=1
    )

    # ----------------------------------------------
    # RISK-ADJUSTED OPPORTUNITY SCORE
    # ----------------------------------------------

    if (
        "early_opportunity_score"
        in df.columns
    ):

        df[
            "risk_adjusted_opportunity_score"
        ] = (

            df["early_opportunity_score"]

            -

            (
                df["risk_score"]
                * 0.35
            )

        )

        df[
            "risk_adjusted_opportunity_score"
        ] = (

            df[
                "risk_adjusted_opportunity_score"
            ]

            .clip(
                lower=0,
                upper=100
            )

        )

    # ----------------------------------------------
    # HARD WARNING
    # ----------------------------------------------

    df["requires_risk_review"] = (

        df["risk_score"] >= 35

    )

    # ----------------------------------------------
    # ROUND
    # ----------------------------------------------

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    df[numeric_columns] = (

        df[numeric_columns]
        .round(2)

    )

    # ----------------------------------------------
    # TIMESTAMP
    # ----------------------------------------------

    df[
        "risk_calculated_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    # ----------------------------------------------
    # SORT
    # ----------------------------------------------

    sort_column = (

        "risk_adjusted_opportunity_score"

        if (
            "risk_adjusted_opportunity_score"
            in df.columns
        )

        else "risk_score"

    )

    df = df.sort_values(

        by=sort_column,

        ascending=False

    )

    # ----------------------------------------------
    # SAVE
    # ----------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ----------------------------------------------
    # SUMMARY
    # ----------------------------------------------

    print("\n================================")
    print("Risk signal calculation complete")
    print("================================")

    print(
        f"Companies analyzed: {len(df)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nRisk level distribution:")

    print(

        df["risk_level"]
        .value_counts()
        .to_string()

    )

    print(
        "\nTop 10 risk-adjusted opportunities:"
    )

    display_columns = [

        column

        for column in [

            "symbol",
            "company_name",
            "peer_group",
            "early_opportunity_score",
            "risk_score",
            "risk_level",
            "risk_adjusted_opportunity_score",
            "risk_flag_count",
            "risk_flags",

        ]

        if column in df.columns

    ]

    print(

        df[
            display_columns
        ]

        .head(10)

        .to_string(
            index=False
        )

    )


if __name__ == "__main__":
    calculate_risk_signals()

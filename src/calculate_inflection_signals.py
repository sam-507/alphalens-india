from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

QUARTERLY_FILE = DATA_DIR / "quarterly_fundamentals.csv"
SECTOR_SCORES_FILE = DATA_DIR / "sector_scores.csv"
OUTPUT_FILE = DATA_DIR / "inflection_signals.csv"


def safe_growth(current, previous):
    """Calculate percentage growth safely."""

    if pd.isna(current) or pd.isna(previous):
        return np.nan

    if previous == 0:
        return np.nan

    return ((current / previous) - 1) * 100


def safe_margin(profit, revenue):
    """Calculate margin percentage safely."""

    if pd.isna(profit) or pd.isna(revenue):
        return np.nan

    if revenue == 0:
        return np.nan

    return (profit / revenue) * 100


def calculate_company_inflection(ticker, company_data):

    df = company_data.copy()

    df["report_date"] = pd.to_datetime(
        df["report_date"],
        errors="coerce"
    )

    df = (
        df.dropna(subset=["report_date"])
        .sort_values("report_date", ascending=False)
        .reset_index(drop=True)
    )

    if len(df) < 2:
        return None

    latest = df.iloc[0]
    previous = df.iloc[1]

    # Same quarter last year, if available
    year_ago = df.iloc[4] if len(df) >= 5 else None

    # --------------------------------------------------
    # QUARTER-ON-QUARTER GROWTH
    # --------------------------------------------------

    revenue_qoq = safe_growth(
        latest.get("revenue"),
        previous.get("revenue")
    )

    net_income_qoq = safe_growth(
        latest.get("net_income"),
        previous.get("net_income")
    )

    ebitda_qoq = safe_growth(
        latest.get("ebitda"),
        previous.get("ebitda")
    )

    # --------------------------------------------------
    # YEAR-ON-YEAR GROWTH
    # --------------------------------------------------

    revenue_yoy = np.nan
    net_income_yoy = np.nan
    ebitda_yoy = np.nan

    if year_ago is not None:

        revenue_yoy = safe_growth(
            latest.get("revenue"),
            year_ago.get("revenue")
        )

        net_income_yoy = safe_growth(
            latest.get("net_income"),
            year_ago.get("net_income")
        )

        ebitda_yoy = safe_growth(
            latest.get("ebitda"),
            year_ago.get("ebitda")
        )

    # --------------------------------------------------
    # MARGIN ANALYSIS
    # --------------------------------------------------

    latest_operating_margin = safe_margin(
        latest.get("operating_income"),
        latest.get("revenue")
    )

    previous_operating_margin = safe_margin(
        previous.get("operating_income"),
        previous.get("revenue")
    )

    operating_margin_change = (
        latest_operating_margin
        - previous_operating_margin
        if (
            pd.notna(latest_operating_margin)
            and pd.notna(previous_operating_margin)
        )
        else np.nan
    )

    latest_net_margin = safe_margin(
        latest.get("net_income"),
        latest.get("revenue")
    )

    previous_net_margin = safe_margin(
        previous.get("net_income"),
        previous.get("revenue")
    )

    net_margin_change = (
        latest_net_margin
        - previous_net_margin
        if (
            pd.notna(latest_net_margin)
            and pd.notna(previous_net_margin)
        )
        else np.nan
    )

    # --------------------------------------------------
    # DEBT CHANGE
    # --------------------------------------------------

    debt_change_pct = safe_growth(
        latest.get("total_debt"),
        previous.get("total_debt")
    )

    debt_reduction_pct = (
        -debt_change_pct
        if pd.notna(debt_change_pct)
        else np.nan
    )

    # --------------------------------------------------
    # CASH FLOW IMPROVEMENT
    # --------------------------------------------------

    operating_cash_flow_growth = safe_growth(
        latest.get("operating_cash_flow"),
        previous.get("operating_cash_flow")
    )

    free_cash_flow_growth = safe_growth(
        latest.get("free_cash_flow"),
        previous.get("free_cash_flow")
    )

    # --------------------------------------------------
    # TURNAROUND SIGNALS
    # --------------------------------------------------

    profit_turnaround = False
    cash_flow_turnaround = False

    if (
        pd.notna(latest.get("net_income"))
        and pd.notna(previous.get("net_income"))
    ):
        profit_turnaround = (
            previous.get("net_income") < 0
            and latest.get("net_income") > 0
        )

    if (
        pd.notna(latest.get("free_cash_flow"))
        and pd.notna(previous.get("free_cash_flow"))
    ):
        cash_flow_turnaround = (
            previous.get("free_cash_flow") < 0
            and latest.get("free_cash_flow") > 0
        )

    # --------------------------------------------------
    # INFLECTION SCORE
    # --------------------------------------------------

    score = 50.0

    # Revenue improvement
    if pd.notna(revenue_yoy):
        if revenue_yoy >= 20:
            score += 10
        elif revenue_yoy >= 10:
            score += 6
        elif revenue_yoy < 0:
            score -= 8

    # Profit improvement
    if pd.notna(net_income_yoy):
        if net_income_yoy >= 30:
            score += 12
        elif net_income_yoy >= 15:
            score += 7
        elif net_income_yoy < 0:
            score -= 10

    # Margin expansion
    if pd.notna(operating_margin_change):
        if operating_margin_change >= 3:
            score += 10
        elif operating_margin_change >= 1:
            score += 5
        elif operating_margin_change <= -3:
            score -= 8

    # Debt reduction
    if pd.notna(debt_reduction_pct):
        if debt_reduction_pct >= 20:
            score += 8
        elif debt_reduction_pct >= 10:
            score += 4

    # Turnaround bonuses
    if profit_turnaround:
        score += 12

    if cash_flow_turnaround:
        score += 8

    score = max(
        0,
        min(100, score)
    )

    # --------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------

    if score >= 75:
        inflection_status = "Strong Positive Inflection"

    elif score >= 65:
        inflection_status = "Positive Inflection"

    elif score >= 45:
        inflection_status = "Stable / Mixed"

    elif score >= 30:
        inflection_status = "Negative Inflection"

    else:
        inflection_status = "Strong Negative Inflection"

    return {

        "yahoo_ticker": ticker,
        "latest_report_date": latest.get("report_date"),
        "quarters_available": len(df),

        "revenue_qoq_pct": revenue_qoq,
        "revenue_yoy_pct": revenue_yoy,

        "net_income_qoq_pct": net_income_qoq,
        "net_income_yoy_pct": net_income_yoy,

        "ebitda_qoq_pct": ebitda_qoq,
        "ebitda_yoy_pct": ebitda_yoy,

        "latest_operating_margin_pct": latest_operating_margin,
        "operating_margin_change_pp": operating_margin_change,

        "latest_net_margin_pct": latest_net_margin,
        "net_margin_change_pp": net_margin_change,

        "debt_reduction_pct": debt_reduction_pct,

        "operating_cash_flow_growth_pct": operating_cash_flow_growth,
        "free_cash_flow_growth_pct": free_cash_flow_growth,

        "profit_turnaround": profit_turnaround,
        "cash_flow_turnaround": cash_flow_turnaround,

        "inflection_score": score,
        "inflection_status": inflection_status,
    }


def calculate_inflection_signals():

    print("Loading quarterly fundamentals...")

    if not QUARTERLY_FILE.exists():

        raise FileNotFoundError(
            f"Quarterly fundamentals not found: "
            f"{QUARTERLY_FILE}"
        )

    quarterly = pd.read_csv(
        QUARTERLY_FILE
    )

    print(
        f"Loaded {len(quarterly):,} quarterly rows."
    )

    tickers = (
        quarterly["yahoo_ticker"]
        .dropna()
        .unique()
        .tolist()
    )

    print(
        f"Companies found: {len(tickers)}"
    )

    results = []

    for index, ticker in enumerate(
        tickers,
        start=1
    ):

        company_data = quarterly[
            quarterly["yahoo_ticker"] == ticker
        ]

        try:

            result = calculate_company_inflection(
                ticker,
                company_data
            )

            if result is not None:
                results.append(result)
                status = "success"
            else:
                status = "insufficient_data"

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: {status}"
            )

        except Exception as error:

            print(
                f"[{index}/{len(tickers)}] "
                f"{ticker}: FAILED - {error}"
            )

    inflection = pd.DataFrame(results)

    # --------------------------------------------------
    # MERGE EXISTING SCORES AND METADATA
    # --------------------------------------------------

    if SECTOR_SCORES_FILE.exists():

        sector_scores = pd.read_csv(
            SECTOR_SCORES_FILE
        )

        useful_columns = [
            column
            for column in [
                "yahoo_ticker",
                "symbol",
                "company_name",
                "sector",
                "industry",
                "peer_group",
                "business_quality_score",
                "valuation_opportunity_score",
                "price_setup_score",
                "research_priority_score",
                "sector_quality_score",
                "sector_valuation_score",
                "adjusted_sector_composite_score",
                "peer_rank",
                "sector_data_confidence_pct",
            ]
            if column in sector_scores.columns
        ]

        inflection = inflection.merge(
            sector_scores[useful_columns],
            on="yahoo_ticker",
            how="left"
        )

    # --------------------------------------------------
    # CALCULATE EARLY OPPORTUNITY SCORE
    # --------------------------------------------------

    score_components = []

    if "business_quality_score" in inflection.columns:
        score_components.append(
            inflection["business_quality_score"] * 0.25
        )

    if "sector_valuation_score" in inflection.columns:
        score_components.append(
            inflection["sector_valuation_score"] * 0.20
        )

    if "price_setup_score" in inflection.columns:
        score_components.append(
            inflection["price_setup_score"] * 0.15
        )

    score_components.append(
        inflection["inflection_score"] * 0.40
    )

    inflection["early_opportunity_score"] = sum(
        score_components
    )

    # --------------------------------------------------
    # ROUND NUMERIC OUTPUT
    # --------------------------------------------------

    numeric_columns = inflection.select_dtypes(
        include=[np.number]
    ).columns

    inflection[numeric_columns] = (
        inflection[numeric_columns]
        .round(2)
    )

    # --------------------------------------------------
    # TIMESTAMP AND SORT
    # --------------------------------------------------

    inflection["calculated_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    inflection = inflection.sort_values(
        by="early_opportunity_score",
        ascending=False
    )

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    inflection.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n================================")
    print("Fundamental inflection complete")
    print("================================")

    print(
        f"Companies analyzed: {len(inflection)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nInflection distribution:")

    print(
        inflection["inflection_status"]
        .value_counts()
        .to_string()
    )

    print("\nTop 10 early opportunity candidates:")

    display_columns = [
        column
        for column in [
            "symbol",
            "company_name",
            "peer_group",
            "revenue_yoy_pct",
            "net_income_yoy_pct",
            "operating_margin_change_pp",
            "debt_reduction_pct",
            "profit_turnaround",
            "inflection_score",
            "early_opportunity_score",
            "inflection_status",
        ]
        if column in inflection.columns
    ]

    print(
        inflection[
            display_columns
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    calculate_inflection_signals()

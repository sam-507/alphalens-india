from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CANDIDATE_FILE = DATA_DIR / "candidate_funnel.csv"
AI_THESIS_FILE = DATA_DIR / "ai_theses.csv"
CATALYST_FILE = DATA_DIR / "catalyst_signals.csv"

OUTPUT_FILE = DATA_DIR / "final_opportunity_ranking.csv"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

VERDICT_SCORES = {
    "HIGH_PRIORITY": 100,
    "RESEARCH": 75,
    "WATCHLIST": 50,
    "REJECT": 0,
}


WEIGHTS = {
    "candidate_score": 0.55,
    "ai_verdict_score": 0.15,
    "ai_confidence_score": 0.10,
    "catalyst_component_score": 0.10,
    "inflection_score": 0.10,
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def safe_numeric(series):
    """
    Convert a pandas Series to numeric values.
    Invalid values become NaN.
    """

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def normalize_catalyst_score(value):
    """
    Convert net catalyst score into a bounded
    0-100 score.

    50 means neutral.
    Positive catalysts move toward 100.
    Negative catalysts move toward 0.
    """

    if pd.isna(value):
        return 50.0

    score = 50 + value

    return float(
        np.clip(
            score,
            0,
            100
        )
    )


def classify_final_opportunity(
    score,
    hard_risk_flag,
    risk_score,
    confidence_score
):
    """
    Convert final opportunity score into
    a research priority classification.
    """

    if hard_risk_flag:
        return "Risk Review Required"

    if pd.notna(risk_score) and risk_score >= 50:
        return "Risk Review Required"

    if (
        score >= 75
        and confidence_score >= 60
    ):
        return "Priority Research"

    if score >= 65:
        return "Strong Watchlist"

    if score >= 50:
        return "Watchlist"

    return "Insufficient Evidence"


# --------------------------------------------------
# BUILD COMPANY-LEVEL CATALYST SUMMARY
# --------------------------------------------------

def build_catalyst_summary(catalysts):

    if catalysts.empty:

        return pd.DataFrame(
            columns=[
                "yahoo_ticker",
                "net_catalyst_score",
                "positive_catalyst_count",
                "negative_catalyst_count",
            ]
        )

    required_columns = [
        "yahoo_ticker",
        "net_catalyst_score",
        "positive_catalyst_count",
        "negative_catalyst_count",
    ]

    available_columns = [
        column
        for column in required_columns
        if column in catalysts.columns
    ]

    if "yahoo_ticker" not in available_columns:

        return pd.DataFrame(
            columns=required_columns
        )

    summary = (
        catalysts[
            available_columns
        ]
        .drop_duplicates(
            subset=["yahoo_ticker"]
        )
        .copy()
    )

    return summary


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def calculate_final_ranking():

    print("Loading candidate funnel...")

    if not CANDIDATE_FILE.exists():

        raise FileNotFoundError(
            f"Candidate funnel not found: "
            f"{CANDIDATE_FILE}"
        )

    candidates = pd.read_csv(
        CANDIDATE_FILE
    )

    print(
        f"Candidates loaded: "
        f"{len(candidates)}"
    )

    # --------------------------------------------------
    # LOAD AI THESES
    # --------------------------------------------------

    if not AI_THESIS_FILE.exists():

        raise FileNotFoundError(
            f"AI thesis file not found: "
            f"{AI_THESIS_FILE}"
        )

    ai_theses = pd.read_csv(
        AI_THESIS_FILE
    )

    successful_ai = ai_theses[
        ai_theses["ai_status"] == "success"
    ].copy()

    print(
        f"Successful AI theses loaded: "
        f"{len(successful_ai)}"
    )

    # --------------------------------------------------
    # KEEP ONLY REQUIRED AI COLUMNS
    # --------------------------------------------------

    ai_columns = [

        column

        for column in [

            "yahoo_ticker",
            "investment_thesis",
            "why_now",
            "bull_case",
            "bear_case",
            "key_catalysts",
            "key_risks",
            "valuation_view",
            "inflection_view",
            "what_market_may_be_missing",
            "invalidation_conditions",
            "research_verdict",
            "confidence_score",
            "confidence_reason",

        ]

        if column in successful_ai.columns

    ]

    successful_ai = successful_ai[
        ai_columns
    ].copy()

    # --------------------------------------------------
    # MERGE AI RESULTS
    # --------------------------------------------------

    df = candidates.merge(

        successful_ai,

        on="yahoo_ticker",

        how="inner"

    )

    print(
        f"Companies matched with AI research: "
        f"{len(df)}"
    )

    if df.empty:

        raise ValueError(
            "No companies matched between "
            "candidate funnel and AI theses."
        )

    # --------------------------------------------------
    # LOAD CATALYST SIGNALS
    # --------------------------------------------------

    if CATALYST_FILE.exists():

        catalysts = pd.read_csv(
            CATALYST_FILE
        )

        catalyst_summary = (
            build_catalyst_summary(
                catalysts
            )
        )

        if not catalyst_summary.empty:

            df = df.merge(

                catalyst_summary,

                on="yahoo_ticker",

                how="left",

                suffixes=(
                    "",
                    "_catalyst"
                )

            )

    # --------------------------------------------------
    # HANDLE POSSIBLE CATALYST COLUMN DUPLICATES
    # --------------------------------------------------

    if (
        "net_catalyst_score_catalyst"
        in df.columns
    ):

        df["net_catalyst_score"] = (
            df[
                "net_catalyst_score_catalyst"
            ]
        )

    # --------------------------------------------------
    # ENSURE NUMERIC COLUMNS
    # --------------------------------------------------

    numeric_columns = [

        "candidate_score",
        "confidence_score",
        "inflection_score",
        "risk_score",
        "data_completeness_pct",
        "net_catalyst_score",

    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = safe_numeric(
                df[column]
            )

    # --------------------------------------------------
    # AI VERDICT SCORE
    # --------------------------------------------------

    df["ai_verdict_score"] = (

        df["research_verdict"]

        .astype(str)

        .str.upper()

        .map(
            VERDICT_SCORES
        )

        .fillna(25)

    )

    # --------------------------------------------------
    # AI CONFIDENCE SCORE
    # --------------------------------------------------

    df[
        "ai_confidence_score"
    ] = (

        df["confidence_score"]

        .fillna(0)

        .clip(
            lower=0,
            upper=100
        )

    )

    # --------------------------------------------------
    # CATALYST COMPONENT SCORE
    # --------------------------------------------------

    if "net_catalyst_score" in df.columns:

        df[
            "catalyst_component_score"
        ] = (

            df["net_catalyst_score"]

            .apply(
                normalize_catalyst_score
            )

        )

    else:

        df[
            "net_catalyst_score"
        ] = 0

        df[
            "catalyst_component_score"
        ] = 50

    # --------------------------------------------------
    # DEFAULT MISSING INFLECTION DATA
    #
    # Missing data is neutral rather than zero.
    # --------------------------------------------------

    if "inflection_score" not in df.columns:

        df["inflection_score"] = 50

    df["inflection_score"] = (

        df["inflection_score"]

        .fillna(50)

        .clip(
            lower=0,
            upper=100
        )

    )

    # --------------------------------------------------
    # CALCULATE BASE FINAL SCORE
    # --------------------------------------------------

    df["base_final_score"] = (

        df["candidate_score"].fillna(0)
        * WEIGHTS["candidate_score"]

        +

        df["ai_verdict_score"]
        * WEIGHTS["ai_verdict_score"]

        +

        df["ai_confidence_score"]
        * WEIGHTS["ai_confidence_score"]

        +

        df["catalyst_component_score"]
        * WEIGHTS["catalyst_component_score"]

        +

        df["inflection_score"]
        * WEIGHTS["inflection_score"]

    )

    # --------------------------------------------------
    # ADDITIONAL RISK PENALTY
    #
    # Candidate score already includes some risk.
    # Therefore this is intentionally modest.
    # --------------------------------------------------

    if "risk_score" in df.columns:

        df["additional_risk_penalty"] = (

            df["risk_score"]
            .fillna(0)
            * 0.10

        )

    else:

        df["additional_risk_penalty"] = 0

    # --------------------------------------------------
    # DATA CONFIDENCE PENALTY
    # --------------------------------------------------

    df["data_confidence_penalty"] = 0.0

    if "data_completeness_pct" in df.columns:

        df.loc[

            df[
                "data_completeness_pct"
            ] < 50,

            "data_confidence_penalty"

        ] = 5.0

        df.loc[

            df[
                "data_completeness_pct"
            ] < 30,

            "data_confidence_penalty"

        ] = 10.0

    # --------------------------------------------------
    # FINAL OPPORTUNITY SCORE
    # --------------------------------------------------

    df["final_opportunity_score"] = (

        df["base_final_score"]

        -

        df["additional_risk_penalty"]

        -

        df["data_confidence_penalty"]

    ).clip(
        lower=0,
        upper=100
    )

    # --------------------------------------------------
    # HARD RISK FLAG
    # --------------------------------------------------

    if "hard_risk_flag" not in df.columns:

        df["hard_risk_flag"] = False

    df["hard_risk_flag"] = (

        df["hard_risk_flag"]

        .astype(str)

        .str.lower()

        .isin(
            [
                "true",
                "1",
                "yes",
            ]
        )

    )

    # --------------------------------------------------
    # FINAL CLASSIFICATION
    # --------------------------------------------------

    df[
        "final_opportunity_classification"
    ] = df.apply(

        lambda row: classify_final_opportunity(

            score=row[
                "final_opportunity_score"
            ],

            hard_risk_flag=row[
                "hard_risk_flag"
            ],

            risk_score=row.get(
                "risk_score",
                np.nan
            ),

            confidence_score=row[
                "ai_confidence_score"
            ],

        ),

        axis=1

    )

    # --------------------------------------------------
    # SORT AND RANK
    # --------------------------------------------------

    df = df.sort_values(

        by="final_opportunity_score",

        ascending=False

    ).reset_index(
        drop=True
    )

    df["final_opportunity_rank"] = (

        range(
            1,
            len(df) + 1
        )

    )

    # --------------------------------------------------
    # CONVICTION GAP
    #
    # Shows difference between AI confidence and
    # quantitative candidate score.
    # Large gaps deserve human review.
    # --------------------------------------------------

    df["ai_quant_conviction_gap"] = (

        df["ai_confidence_score"]

        -

        df["candidate_score"]

    )

    df[
        "requires_human_review"
    ] = (

        df[
            "ai_quant_conviction_gap"
        ].abs() >= 25

    )

    # --------------------------------------------------
    # ROUND NUMERIC VALUES
    # --------------------------------------------------

    numeric_output_columns = (

        df.select_dtypes(
            include=[np.number]
        ).columns

    )

    df[
        numeric_output_columns
    ] = (

        df[
            numeric_output_columns
        ]

        .round(2)

    )

    # --------------------------------------------------
    # TIMESTAMP
    # --------------------------------------------------

    df[
        "final_ranking_calculated_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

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
    print("Final opportunity ranking complete")
    print("================================")

    print(
        f"Companies ranked: "
        f"{len(df)}"
    )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )

    print(
        "\nFinal classification distribution:"
    )

    print(

        df[
            "final_opportunity_classification"
        ]

        .value_counts()

        .to_string()

    )

    print(
        "\nFinal opportunity ranking:"
    )

    display_columns = [

        column

        for column in [

            "final_opportunity_rank",
            "symbol",
            "company_name",
            "sector",
            "candidate_score",
            "research_verdict",
            "ai_confidence_score",
            "net_catalyst_score",
            "inflection_score",
            "risk_score",
            "final_opportunity_score",
            "final_opportunity_classification",
            "requires_human_review",

        ]

        if column in df.columns

    ]

    print(

        df[
            display_columns
        ]

        .to_string(
            index=False
        )

    )


if __name__ == "__main__":

    calculate_final_ranking()

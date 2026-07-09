from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

RISK_FILE = DATA_DIR / "risk_signals.csv"
TAILWIND_FILE = DATA_DIR / "sector_tailwinds.csv"

OUTPUT_FILE = DATA_DIR / "candidate_funnel.csv"


def safe_numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce"
    )


def build_candidate_funnel():

    print("Loading quantitative research data...")

    if not RISK_FILE.exists():

        raise FileNotFoundError(
            f"Risk signals not found: {RISK_FILE}"
        )

    risk = pd.read_csv(
        RISK_FILE
    )

    print(
        f"Loaded {len(risk)} companies."
    )

    # --------------------------------------------------
    # MERGE SECTOR TAILWINDS
    # --------------------------------------------------

    if TAILWIND_FILE.exists():

        tailwinds = pd.read_csv(
            TAILWIND_FILE
        )

        if (
            "sector" in risk.columns
            and "sector" in tailwinds.columns
        ):

            useful_columns = [

                column

                for column in [

                    "sector",
                    "sector_tailwind_score",
                    "tailwind_classification",
                    "evidence_count",

                ]

                if column in tailwinds.columns

            ]

            risk = risk.merge(

                tailwinds[useful_columns],

                on="sector",

                how="left"

            )

    # --------------------------------------------------
    # ENSURE NUMERIC DATA
    # --------------------------------------------------

    numeric_columns = [

        "business_quality_score",
        "sector_valuation_score",
        "price_setup_score",
        "inflection_score",
        "sector_tailwind_score",
        "risk_score",
        "data_completeness_pct",
        "sector_data_confidence_pct",

    ]

    for column in numeric_columns:

        if column in risk.columns:

            risk[column] = safe_numeric(
                risk[column]
            )

    # --------------------------------------------------
    # NORMALIZE TAILWIND SCORE
    #
    # Existing score ranges from roughly -100 to +100.
    # Convert to 0-100 for composite calculation.
    # --------------------------------------------------

    if "sector_tailwind_score" in risk.columns:

        risk[
            "normalized_tailwind_score"
        ] = (

            (
                risk["sector_tailwind_score"]
                + 100
            )

            / 2

        ).clip(
            lower=0,
            upper=100
        )

    else:

        risk[
            "normalized_tailwind_score"
        ] = 50

    # Missing macro evidence becomes neutral,
    # not zero.

    risk[
        "normalized_tailwind_score"
    ] = (

        risk[
            "normalized_tailwind_score"
        ]

        .fillna(50)

    )

    # --------------------------------------------------
    # CALCULATE RAW CANDIDATE SCORE
    # --------------------------------------------------

    components = {

        "business_quality_score": 0.20,

        "sector_valuation_score": 0.20,

        "inflection_score": 0.25,

        "price_setup_score": 0.10,

        "normalized_tailwind_score": 0.10,

    }

    weighted_sum = pd.Series(
        0.0,
        index=risk.index
    )

    available_weight = pd.Series(
        0.0,
        index=risk.index
    )

    for column, weight in components.items():

        if column not in risk.columns:
            continue

        available = risk[column].notna()

        weighted_sum.loc[available] += (

            risk.loc[
                available,
                column
            ]

            * weight

        )

        available_weight.loc[
            available
        ] += weight

    risk[
        "raw_candidate_score"
    ] = (

        weighted_sum
        / available_weight

    )

    # --------------------------------------------------
    # RISK PENALTY
    # --------------------------------------------------

    if "risk_score" in risk.columns:

        risk[
            "risk_penalty"
        ] = (

            risk["risk_score"]
            * 0.35

        )

    else:

        risk[
            "risk_penalty"
        ] = 0

    risk[
        "candidate_score"
    ] = (

        risk[
            "raw_candidate_score"
        ]

        -

        risk[
            "risk_penalty"
        ]

    ).clip(
        lower=0,
        upper=100
    )

    # --------------------------------------------------
    # CONFIDENCE PENALTY
    # --------------------------------------------------

    if "data_completeness_pct" in risk.columns:

        risk.loc[

            risk[
                "data_completeness_pct"
            ] < 50,

            "candidate_score"

        ] *= 0.80

    if (
        "sector_data_confidence_pct"
        in risk.columns
    ):

        risk.loc[

            risk[
                "sector_data_confidence_pct"
            ] < 50,

            "candidate_score"

        ] *= 0.90

    # --------------------------------------------------
    # HARD EXCLUSION FLAGS
    #
    # We do not automatically delete companies.
    # We mark them for caution.
    # --------------------------------------------------

    risk[
        "hard_risk_flag"
    ] = False

    if "risk_score" in risk.columns:

        risk.loc[

            risk["risk_score"] >= 50,

            "hard_risk_flag"

        ] = True

    # --------------------------------------------------
    # RESEARCH TIER
    # --------------------------------------------------

    conditions = [

        (
            risk["candidate_score"] >= 70
        )
        &
        (
            risk["hard_risk_flag"] == False
        ),

        (
            risk["candidate_score"] >= 60
        )
        &
        (
            risk["hard_risk_flag"] == False
        ),

        risk["candidate_score"] >= 50,

    ]

    choices = [

        "Tier 1 - Deep Research",

        "Tier 2 - Research",

        "Tier 3 - Watchlist",

    ]

    risk[
        "candidate_tier"
    ] = np.select(

        conditions,

        choices,

        default="Below Research Threshold"

    )

    # --------------------------------------------------
    # RANKING
    # --------------------------------------------------

    risk = risk.sort_values(

        by="candidate_score",

        ascending=False

    )

    risk[
        "candidate_rank"
    ] = range(
        1,
        len(risk) + 1
    )

    # --------------------------------------------------
    # DEEP RESEARCH SHORTLIST
    #
    # Select maximum top 50 companies above threshold.
    # --------------------------------------------------

    risk[
        "selected_for_deep_research"
    ] = False

    eligible = risk[

        (
            risk[
                "candidate_score"
            ] >= 55
        )

        &

        (
            risk[
                "hard_risk_flag"
            ] == False
        )

    ].head(50)

    risk.loc[

        eligible.index,

        "selected_for_deep_research"

    ] = True

    # --------------------------------------------------
    # ROUND
    # --------------------------------------------------

    numeric_output_columns = risk.select_dtypes(
        include=[np.number]
    ).columns

    risk[
        numeric_output_columns
    ] = (

        risk[
            numeric_output_columns
        ]

        .round(2)

    )

    # --------------------------------------------------
    # TIMESTAMP
    # --------------------------------------------------

    risk[
        "candidate_funnel_calculated_at_utc"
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

    risk.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    selected_count = (

        risk[
            "selected_for_deep_research"
        ]

        .sum()

    )

    print("\n================================")
    print("Candidate funnel complete")
    print("================================")

    print(
        f"Companies evaluated: "
        f"{len(risk)}"
    )

    print(
        f"Selected for deep research: "
        f"{selected_count}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nCandidate tier distribution:")

    print(

        risk[
            "candidate_tier"
        ]

        .value_counts()

        .to_string()

    )

    print("\nTop 20 research candidates:")

    display_columns = [

        column

        for column in [

            "candidate_rank",
            "symbol",
            "company_name",
            "sector",
            "business_quality_score",
            "sector_valuation_score",
            "inflection_score",
            "normalized_tailwind_score",
            "risk_score",
            "candidate_score",
            "candidate_tier",

        ]

        if column in risk.columns

    ]

    print(

        risk[
            display_columns
        ]

        .head(20)

        .to_string(
            index=False
        )

    )


if __name__ == "__main__":
    build_candidate_funnel()

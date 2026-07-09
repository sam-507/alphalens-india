from pathlib import Path
from datetime import datetime, timezone
import shutil

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CURRENT_FILE = DATA_DIR / "final_opportunity_ranking.csv"
PREVIOUS_FILE = DATA_DIR / "previous_opportunity_ranking.csv"
OUTPUT_FILE = DATA_DIR / "thesis_changes.csv"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SCORE_CHANGE_THRESHOLD = 3.0
CONFIDENCE_CHANGE_THRESHOLD = 10.0
RISK_CHANGE_THRESHOLD = 10.0
CATALYST_CHANGE_THRESHOLD = 10.0
RANK_CHANGE_THRESHOLD = 3


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def safe_numeric(value):
    """
    Convert a value to float.
    Return NaN if conversion fails.
    """

    return pd.to_numeric(
        value,
        errors="coerce"
    )


def values_different(old_value, new_value):
    """
    Compare two values safely, treating two missing
    values as equal.
    """

    if pd.isna(old_value) and pd.isna(new_value):
        return False

    if pd.isna(old_value) != pd.isna(new_value):
        return True

    return str(old_value) != str(new_value)


def numeric_change(
    old_value,
    new_value
):
    """
    Calculate numeric difference safely.
    """

    old_number = safe_numeric(
        old_value
    )

    new_number = safe_numeric(
        new_value
    )

    if (
        pd.isna(old_number)
        or pd.isna(new_number)
    ):
        return np.nan

    return (
        new_number
        - old_number
    )


# --------------------------------------------------
# BUILD BASELINE
# --------------------------------------------------

def create_baseline(current):

    print(
        "No previous ranking found."
    )

    print(
        "Creating baseline snapshot..."
    )

    current.to_csv(
        PREVIOUS_FILE,
        index=False
    )

    baseline_rows = []

    for _, row in current.iterrows():

        baseline_rows.append({

            "yahoo_ticker": row.get(
                "yahoo_ticker"
            ),

            "symbol": row.get(
                "symbol"
            ),

            "company_name": row.get(
                "company_name"
            ),

            "change_type": "BASELINE_CREATED",

            "change_importance": "INFO",

            "change_summary": (
                "Initial thesis baseline created."
            ),

            "previous_rank": np.nan,

            "current_rank": row.get(
                "final_opportunity_rank"
            ),

            "rank_change": np.nan,

            "previous_score": np.nan,

            "current_score": row.get(
                "final_opportunity_score"
            ),

            "score_change": np.nan,

        })

    baseline = pd.DataFrame(
        baseline_rows
    )

    baseline[
        "detected_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    baseline.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"Baseline companies: "
        f"{len(current)}"
    )

    print(
        f"Saved baseline to: "
        f"{PREVIOUS_FILE}"
    )

    print(
        f"Saved changes to: "
        f"{OUTPUT_FILE}"
    )


# --------------------------------------------------
# DETECT CHANGES FOR ONE COMPANY
# --------------------------------------------------

def detect_company_changes(
    old_row,
    new_row
):

    changes = []

    symbol = new_row.get(
        "symbol"
    )

    company_name = new_row.get(
        "company_name"
    )

    ticker = new_row.get(
        "yahoo_ticker"
    )

    previous_rank = safe_numeric(
        old_row.get(
            "final_opportunity_rank"
        )
    )

    current_rank = safe_numeric(
        new_row.get(
            "final_opportunity_rank"
        )
    )

    rank_change = np.nan

    if (
        pd.notna(previous_rank)
        and pd.notna(current_rank)
    ):

        # Positive means ranking improved.
        rank_change = (
            previous_rank
            - current_rank
        )

        if abs(rank_change) >= (
            RANK_CHANGE_THRESHOLD
        ):

            direction = (
                "improved"
                if rank_change > 0
                else "declined"
            )

            changes.append({

                "change_type": "RANK_CHANGE",

                "change_importance": (
                    "HIGH"
                    if abs(rank_change) >= 5
                    else "MEDIUM"
                ),

                "change_summary": (
                    f"Rank {direction} from "
                    f"{int(previous_rank)} to "
                    f"{int(current_rank)}."
                ),

            })

    # --------------------------------------------------
    # FINAL SCORE CHANGE
    # --------------------------------------------------

    score_change = numeric_change(

        old_row.get(
            "final_opportunity_score"
        ),

        new_row.get(
            "final_opportunity_score"
        )

    )

    if (
        pd.notna(score_change)
        and abs(score_change)
        >= SCORE_CHANGE_THRESHOLD
    ):

        direction = (
            "increased"
            if score_change > 0
            else "decreased"
        )

        changes.append({

            "change_type": "SCORE_CHANGE",

            "change_importance": (
                "HIGH"
                if abs(score_change) >= 10
                else "MEDIUM"
            ),

            "change_summary": (
                f"Final opportunity score "
                f"{direction} by "
                f"{abs(score_change):.2f} points."
            ),

        })

    # --------------------------------------------------
    # AI VERDICT CHANGE
    # --------------------------------------------------

    old_verdict = old_row.get(
        "research_verdict"
    )

    new_verdict = new_row.get(
        "research_verdict"
    )

    if values_different(
        old_verdict,
        new_verdict
    ):

        changes.append({

            "change_type": "AI_VERDICT_CHANGE",

            "change_importance": "HIGH",

            "change_summary": (
                f"AI research verdict changed "
                f"from '{old_verdict}' "
                f"to '{new_verdict}'."
            ),

        })

    # --------------------------------------------------
    # FINAL CLASSIFICATION CHANGE
    # --------------------------------------------------

    old_classification = old_row.get(
        "final_opportunity_classification"
    )

    new_classification = new_row.get(
        "final_opportunity_classification"
    )

    if values_different(
        old_classification,
        new_classification
    ):

        changes.append({

            "change_type": (
                "CLASSIFICATION_CHANGE"
            ),

            "change_importance": "HIGH",

            "change_summary": (
                f"Final classification changed "
                f"from '{old_classification}' "
                f"to '{new_classification}'."
            ),

        })

    # --------------------------------------------------
    # AI CONFIDENCE CHANGE
    # --------------------------------------------------

    confidence_change = numeric_change(

        old_row.get(
            "ai_confidence_score"
        ),

        new_row.get(
            "ai_confidence_score"
        )

    )

    if (
        pd.notna(confidence_change)
        and abs(confidence_change)
        >= CONFIDENCE_CHANGE_THRESHOLD
    ):

        direction = (
            "increased"
            if confidence_change > 0
            else "decreased"
        )

        changes.append({

            "change_type": (
                "AI_CONFIDENCE_CHANGE"
            ),

            "change_importance": "MEDIUM",

            "change_summary": (
                f"AI confidence {direction} "
                f"by "
                f"{abs(confidence_change):.2f} points."
            ),

        })

    # --------------------------------------------------
    # RISK CHANGE
    # --------------------------------------------------

    risk_change = numeric_change(

        old_row.get(
            "risk_score"
        ),

        new_row.get(
            "risk_score"
        )

    )

    if (
        pd.notna(risk_change)
        and abs(risk_change)
        >= RISK_CHANGE_THRESHOLD
    ):

        direction = (
            "increased"
            if risk_change > 0
            else "decreased"
        )

        changes.append({

            "change_type": "RISK_CHANGE",

            "change_importance": (
                "HIGH"
                if risk_change > 0
                else "MEDIUM"
            ),

            "change_summary": (
                f"Risk score {direction} "
                f"by "
                f"{abs(risk_change):.2f} points."
            ),

        })

    # --------------------------------------------------
    # CATALYST CHANGE
    # --------------------------------------------------

    catalyst_change = numeric_change(

        old_row.get(
            "net_catalyst_score"
        ),

        new_row.get(
            "net_catalyst_score"
        )

    )

    if (
        pd.notna(catalyst_change)
        and abs(catalyst_change)
        >= CATALYST_CHANGE_THRESHOLD
    ):

        direction = (
            "improved"
            if catalyst_change > 0
            else "weakened"
        )

        changes.append({

            "change_type": "CATALYST_CHANGE",

            "change_importance": (
                "HIGH"
                if abs(catalyst_change) >= 20
                else "MEDIUM"
            ),

            "change_summary": (
                f"Catalyst evidence {direction} "
                f"by "
                f"{abs(catalyst_change):.2f} points."
            ),

        })

    # --------------------------------------------------
    # THESIS TEXT CHANGE
    # --------------------------------------------------

    old_thesis = old_row.get(
        "investment_thesis"
    )

    new_thesis = new_row.get(
        "investment_thesis"
    )

    if values_different(
        old_thesis,
        new_thesis
    ):

        changes.append({

            "change_type": "THESIS_UPDATED",

            "change_importance": "INFO",

            "change_summary": (
                "AI investment thesis text changed."
            ),

        })

    # --------------------------------------------------
    # ADD COMMON FIELDS
    # --------------------------------------------------

    output_rows = []

    for change in changes:

        output_rows.append({

            "yahoo_ticker": ticker,

            "symbol": symbol,

            "company_name": company_name,

            "change_type": change[
                "change_type"
            ],

            "change_importance": change[
                "change_importance"
            ],

            "change_summary": change[
                "change_summary"
            ],

            "previous_rank": previous_rank,

            "current_rank": current_rank,

            "rank_change": rank_change,

            "previous_score": safe_numeric(
                old_row.get(
                    "final_opportunity_score"
                )
            ),

            "current_score": safe_numeric(
                new_row.get(
                    "final_opportunity_score"
                )
            ),

            "score_change": score_change,

        })

    return output_rows


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def detect_thesis_changes():

    print(
        "Loading current final ranking..."
    )

    if not CURRENT_FILE.exists():

        raise FileNotFoundError(
            f"Current ranking not found: "
            f"{CURRENT_FILE}"
        )

    current = pd.read_csv(
        CURRENT_FILE
    )

    print(
        f"Current companies loaded: "
        f"{len(current)}"
    )

    # --------------------------------------------------
    # FIRST RUN: CREATE BASELINE
    # --------------------------------------------------

    if not PREVIOUS_FILE.exists():

        create_baseline(
            current
        )

        return

    # --------------------------------------------------
    # LOAD PREVIOUS SNAPSHOT
    # --------------------------------------------------

    previous = pd.read_csv(
        PREVIOUS_FILE
    )

    print(
        f"Previous companies loaded: "
        f"{len(previous)}"
    )

    current_lookup = (
        current
        .set_index(
            "yahoo_ticker",
            drop=False
        )
    )

    previous_lookup = (
        previous
        .set_index(
            "yahoo_ticker",
            drop=False
        )
    )

    all_changes = []

    # --------------------------------------------------
    # COMPARE EXISTING COMPANIES
    # --------------------------------------------------

    common_tickers = (

        set(
            current_lookup.index
        )

        &

        set(
            previous_lookup.index
        )

    )

    for ticker in common_tickers:

        old_row = previous_lookup.loc[
            ticker
        ]

        new_row = current_lookup.loc[
            ticker
        ]

        company_changes = (
            detect_company_changes(
                old_row,
                new_row
            )
        )

        all_changes.extend(
            company_changes
        )

    # --------------------------------------------------
    # NEW COMPANIES
    # --------------------------------------------------

    new_tickers = (

        set(
            current_lookup.index
        )

        -

        set(
            previous_lookup.index
        )

    )

    for ticker in new_tickers:

        row = current_lookup.loc[
            ticker
        ]

        all_changes.append({

            "yahoo_ticker": ticker,

            "symbol": row.get(
                "symbol"
            ),

            "company_name": row.get(
                "company_name"
            ),

            "change_type": (
                "NEW_RESEARCH_CANDIDATE"
            ),

            "change_importance": "HIGH",

            "change_summary": (
                "Company entered the final "
                "research ranking."
            ),

            "previous_rank": np.nan,

            "current_rank": row.get(
                "final_opportunity_rank"
            ),

            "rank_change": np.nan,

            "previous_score": np.nan,

            "current_score": row.get(
                "final_opportunity_score"
            ),

            "score_change": np.nan,

        })

    # --------------------------------------------------
    # REMOVED COMPANIES
    # --------------------------------------------------

    removed_tickers = (

        set(
            previous_lookup.index
        )

        -

        set(
            current_lookup.index
        )

    )

    for ticker in removed_tickers:

        row = previous_lookup.loc[
            ticker
        ]

        all_changes.append({

            "yahoo_ticker": ticker,

            "symbol": row.get(
                "symbol"
            ),

            "company_name": row.get(
                "company_name"
            ),

            "change_type": (
                "REMOVED_FROM_RANKING"
            ),

            "change_importance": "HIGH",

            "change_summary": (
                "Company dropped out of the "
                "final research ranking."
            ),

            "previous_rank": row.get(
                "final_opportunity_rank"
            ),

            "current_rank": np.nan,

            "rank_change": np.nan,

            "previous_score": row.get(
                "final_opportunity_score"
            ),

            "current_score": np.nan,

            "score_change": np.nan,

        })

    # --------------------------------------------------
    # BUILD OUTPUT
    # --------------------------------------------------

    if all_changes:

        changes = pd.DataFrame(
            all_changes
        )

    else:

        changes = pd.DataFrame(
            columns=[
                "yahoo_ticker",
                "symbol",
                "company_name",
                "change_type",
                "change_importance",
                "change_summary",
                "previous_rank",
                "current_rank",
                "rank_change",
                "previous_score",
                "current_score",
                "score_change",
            ]
        )

    # --------------------------------------------------
    # SORT BY IMPORTANCE
    # --------------------------------------------------

    importance_order = {
        "HIGH": 1,
        "MEDIUM": 2,
        "INFO": 3,
    }

    if not changes.empty:

        changes[
            "_importance_order"
        ] = (

            changes[
                "change_importance"
            ]

            .map(
                importance_order
            )

            .fillna(4)

        )

        changes = (

            changes

            .sort_values(
                by=[
                    "_importance_order",
                    "current_rank",
                ],
                ascending=[
                    True,
                    True,
                ],
                na_position="last"
            )

            .drop(
                columns=[
                    "_importance_order"
                ]
            )

        )

    # --------------------------------------------------
    # TIMESTAMP
    # --------------------------------------------------

    changes[
        "detected_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    # --------------------------------------------------
    # SAVE CHANGES
    # --------------------------------------------------

    changes.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # UPDATE PREVIOUS SNAPSHOT
    #
    # Current becomes previous for next run.
    # --------------------------------------------------

    shutil.copy2(
        CURRENT_FILE,
        PREVIOUS_FILE
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n================================")
    print("Thesis change detection complete")
    print("================================")

    print(
        f"Changes detected: "
        f"{len(changes)}"
    )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )

    print(
        f"Updated snapshot: "
        f"{PREVIOUS_FILE}"
    )

    if not changes.empty:

        print(
            "\nChange importance distribution:"
        )

        print(

            changes[
                "change_importance"
            ]

            .value_counts()

            .to_string()

        )

        print(
            "\nDetected changes:"
        )

        print(

            changes[
                [
                    "symbol",
                    "company_name",
                    "change_importance",
                    "change_type",
                    "change_summary",
                ]
            ]

            .head(30)

            .to_string(
                index=False
            )

        )

    else:

        print(
            "\nNo material thesis changes detected."
        )


if __name__ == "__main__":

    detect_thesis_changes()

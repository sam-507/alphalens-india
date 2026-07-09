from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

MACRO_FILE = DATA_DIR / "macro_data.csv"
OUTPUT_FILE = DATA_DIR / "sector_tailwinds.csv"


# --------------------------------------------------
# MACRO TO SECTOR IMPACT MAP
#
# direction:
# +1 = indicator rising generally helps sector
# -1 = indicator rising generally hurts sector
#
# sensitivity:
# strength of assumed relationship
# --------------------------------------------------

IMPACT_MAP = [

    {
        "indicator": "crude_oil",
        "sector": "Energy",
        "direction": 1,
        "sensitivity": 1.0,
        "reason": "Higher crude prices may support upstream energy realizations."
    },

    {
        "indicator": "crude_oil",
        "sector": "Consumer Cyclical",
        "direction": -1,
        "sensitivity": 0.6,
        "reason": "Higher crude may increase logistics and input costs."
    },

    {
        "indicator": "crude_oil",
        "sector": "Industrials",
        "direction": -1,
        "sensitivity": 0.4,
        "reason": "Higher energy costs can pressure margins for energy-intensive businesses."
    },

    {
        "indicator": "usd_inr",
        "sector": "Technology",
        "direction": 1,
        "sensitivity": 0.8,
        "reason": "INR weakness may benefit export-oriented technology companies."
    },

    {
        "indicator": "usd_inr",
        "sector": "Healthcare",
        "direction": 1,
        "sensitivity": 0.6,
        "reason": "INR weakness may benefit pharmaceutical exporters."
    },

    {
        "indicator": "usd_inr",
        "sector": "Consumer Cyclical",
        "direction": -1,
        "sensitivity": 0.4,
        "reason": "INR weakness can increase imported input costs."
    },

    {
        "indicator": "us_10y_yield",
        "sector": "Technology",
        "direction": -1,
        "sensitivity": 0.6,
        "reason": "Higher global yields may pressure valuations of long-duration growth stocks."
    },

    {
        "indicator": "india_vix",
        "sector": "Financial Services",
        "direction": -1,
        "sensitivity": 0.5,
        "reason": "Higher market volatility can indicate risk-off conditions."
    },

    {
        "indicator": "india_vix",
        "sector": "Technology",
        "direction": -1,
        "sensitivity": 0.4,
        "reason": "Higher volatility can pressure growth-stock valuations."
    },

    {
        "indicator": "nasdaq",
        "sector": "Technology",
        "direction": 1,
        "sensitivity": 0.5,
        "reason": "Positive global technology sentiment may support Indian technology valuations."
    },

    {
        "indicator": "sp500",
        "sector": "Technology",
        "direction": 1,
        "sensitivity": 0.3,
        "reason": "Positive global risk sentiment may support export-oriented technology companies."
    },

    {
        "indicator": "gold",
        "sector": "Basic Materials",
        "direction": 1,
        "sensitivity": 0.4,
        "reason": "Higher gold prices may benefit precious-metal-linked businesses."
    },

]


def normalize_macro_move(value):
    """
    Convert 3-month percentage move into a bounded
    signal between -1 and +1.

    A 20% move or greater maps approximately to 1.
    """

    if pd.isna(value):
        return np.nan

    return np.clip(
        value / 20,
        -1,
        1
    )


def classify_tailwind(score):

    if pd.isna(score):
        return "Insufficient Data"

    if score >= 60:
        return "Strong Tailwind"

    if score >= 20:
        return "Moderate Tailwind"

    if score > -20:
        return "Neutral / Mixed"

    if score > -60:
        return "Moderate Headwind"

    return "Strong Headwind"


def calculate_sector_tailwinds():

    print("Loading macro data...")

    if not MACRO_FILE.exists():

        raise FileNotFoundError(
            f"Macro data file not found: {MACRO_FILE}"
        )

    macro = pd.read_csv(
        MACRO_FILE
    )

    impact_map = pd.DataFrame(
        IMPACT_MAP
    )

    print(
        f"Macro indicators loaded: {len(macro)}"
    )

    print(
        f"Impact relationships configured: {len(impact_map)}"
    )

    macro_columns = [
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

    combined = impact_map.merge(
        macro[macro_columns],
        on="indicator",
        how="left"
    )

    combined["macro_move_signal"] = (
        combined["return_3m_pct"]
        .apply(normalize_macro_move)
    )

    combined["relationship_score"] = (

        combined["macro_move_signal"]

        * combined["direction"]

        * combined["sensitivity"]

        * 100
    )

    sector_rows = []

    for sector, group in combined.groupby(
        "sector"
    ):

        valid = group.dropna(
            subset=["relationship_score"]
        )

        if valid.empty:

            sector_score = np.nan
            evidence_count = 0

        else:

            total_sensitivity = (
                valid["sensitivity"].sum()
            )

            sector_score = (

                (
                    valid["relationship_score"]
                    * valid["sensitivity"]
                ).sum()

                / total_sensitivity
            )

            evidence_count = len(valid)

        strongest_tailwinds = (

            valid[
                valid["relationship_score"] > 0
            ]

            .sort_values(
                "relationship_score",
                ascending=False
            )

            ["indicator"]
            .head(3)
            .tolist()
        )

        strongest_headwinds = (

            valid[
                valid["relationship_score"] < 0
            ]

            .sort_values(
                "relationship_score",
                ascending=True
            )

            ["indicator"]
            .head(3)
            .tolist()
        )

        evidence = []

        for _, row in valid.iterrows():

            evidence.append(

                f"{row['indicator']}: "
                f"{row['relationship_score']:.1f} "
                f"({row['reason']})"

            )

        sector_rows.append({

            "sector": sector,

            "sector_tailwind_score": sector_score,

            "tailwind_classification": (
                classify_tailwind(
                    sector_score
                )
            ),

            "evidence_count": evidence_count,

            "strongest_tailwinds": (
                " | ".join(
                    strongest_tailwinds
                )
            ),

            "strongest_headwinds": (
                " | ".join(
                    strongest_headwinds
                )
            ),

            "evidence_summary": (
                " || ".join(evidence)
            ),

        })

    sector_tailwinds = pd.DataFrame(
        sector_rows
    )

    sector_tailwinds[
        "sector_tailwind_score"
    ] = (

        sector_tailwinds[
            "sector_tailwind_score"
        ]

        .round(2)
    )

    sector_tailwinds[
        "calculated_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    sector_tailwinds = (
        sector_tailwinds
        .sort_values(
            "sector_tailwind_score",
            ascending=False
        )
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sector_tailwinds.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n================================")
    print("Sector tailwind calculation complete")
    print("================================")

    print(
        f"Sectors analyzed: "
        f"{len(sector_tailwinds)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nSector tailwinds:")

    print(

        sector_tailwinds[
            [
                "sector",
                "sector_tailwind_score",
                "tailwind_classification",
                "evidence_count",
                "strongest_tailwinds",
                "strongest_headwinds",
            ]
        ]

        .to_string(
            index=False
        )

    )


if __name__ == "__main__":
    calculate_sector_tailwinds()

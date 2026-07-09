from pathlib import Path
from datetime import datetime, timezone
import re

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

NEWS_FILE = DATA_DIR / "candidate_news.csv"
OUTPUT_FILE = DATA_DIR / "catalyst_signals.csv"


# --------------------------------------------------
# CATALYST RULES
# --------------------------------------------------

CATALYST_RULES = {

    "ORDER_WIN": {
        "keywords": [
            "wins order",
            "bags order",
            "secures order",
            "receives order",
            "order worth",
            "contract awarded",
            "wins contract",
            "new contract",
        ],
        "score": 15,
    },

    "CAPACITY_EXPANSION": {
        "keywords": [
            "capacity expansion",
            "expands capacity",
            "new plant",
            "new facility",
            "new factory",
            "commissioning",
            "capex plan",
            "investment plan",
            "expansion plan",
        ],
        "score": 12,
    },

    "EARNINGS_POSITIVE": {
        "keywords": [
            "profit rises",
            "profit jumps",
            "profit surges",
            "revenue rises",
            "revenue jumps",
            "strong results",
            "earnings beat",
            "beats estimates",
            "record profit",
            "record revenue",
        ],
        "score": 12,
    },

    "GUIDANCE_POSITIVE": {
        "keywords": [
            "raises guidance",
            "upgrades guidance",
            "positive outlook",
            "strong outlook",
            "expects strong growth",
            "growth guidance",
            "raises forecast",
        ],
        "score": 15,
    },

    "DEBT_REDUCTION": {
        "keywords": [
            "debt reduction",
            "reduces debt",
            "cuts debt",
            "deleveraging",
            "debt free",
            "repays debt",
            "loan repayment",
        ],
        "score": 12,
    },

    "ACQUISITION": {
        "keywords": [
            "acquires",
            "acquisition",
            "buys stake",
            "strategic investment",
            "merger",
        ],
        "score": 7,
    },

    "PRODUCT_LAUNCH": {
        "keywords": [
            "launches new",
            "new product",
            "product launch",
            "introduces new",
            "unveils new",
        ],
        "score": 6,
    },

    "REGULATORY_POSITIVE": {
        "keywords": [
            "regulatory approval",
            "gets approval",
            "receives approval",
            "government approval",
            "policy boost",
            "approved by",
        ],
        "score": 10,
    },

    "PARTNERSHIP": {
        "keywords": [
            "partnership",
            "partners with",
            "collaboration",
            "strategic alliance",
            "joint venture",
            "signs mou",
        ],
        "score": 7,
    },

    "EARNINGS_NEGATIVE": {
        "keywords": [
            "profit falls",
            "profit declines",
            "profit drops",
            "revenue falls",
            "revenue declines",
            "weak results",
            "misses estimates",
            "loss widens",
        ],
        "score": -15,
    },

    "GUIDANCE_NEGATIVE": {
        "keywords": [
            "cuts guidance",
            "lowers guidance",
            "weak outlook",
            "profit warning",
            "lowers forecast",
        ],
        "score": -18,
    },

    "REGULATORY_NEGATIVE": {
        "keywords": [
            "regulatory action",
            "penalty imposed",
            "fined by",
            "investigation",
            "show cause notice",
            "regulatory probe",
        ],
        "score": -15,
    },

    "MANAGEMENT_NEGATIVE": {
        "keywords": [
            "ceo resigns",
            "cfo resigns",
            "auditor resigns",
            "management resignation",
            "director resigns",
        ],
        "score": -12,
    },

}


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """
    Convert headline to lowercase normalized text.
    """

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# --------------------------------------------------
# CLASSIFY ONE HEADLINE
# --------------------------------------------------

def classify_headline(headline):
    """
    Classify one news headline using catalyst rules.
    """

    normalized = normalize_text(
        headline
    )

    matches = []

    for catalyst_type, config in CATALYST_RULES.items():

        matched_keywords = [

            keyword

            for keyword in config["keywords"]

            if keyword in normalized

        ]

        if matched_keywords:

            matches.append(
                {
                    "catalyst_type": catalyst_type,
                    "catalyst_score": config["score"],
                    "matched_keywords": " | ".join(
                        matched_keywords
                    ),
                }
            )

    if not matches:

        return {
            "catalyst_type": "UNCLASSIFIED",
            "catalyst_score": 0,
            "matched_keywords": "",
        }

    # Choose the strongest absolute catalyst signal.

    strongest = max(
        matches,
        key=lambda item: abs(
            item["catalyst_score"]
        )
    )

    return strongest


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def classify_catalysts():

    print("Loading candidate news...")

    if not NEWS_FILE.exists():

        raise FileNotFoundError(
            f"Candidate news file not found: "
            f"{NEWS_FILE}"
        )

    news = pd.read_csv(
        NEWS_FILE
    )

    print(
        f"Loaded {len(news)} rows."
    )

    if "news_title" not in news.columns:

        raise ValueError(
            "Column 'news_title' not found."
        )

    # --------------------------------------------------
    # CLASSIFY ALL HEADLINES
    # --------------------------------------------------

    results = (
        news["news_title"]
        .apply(classify_headline)
        .apply(pd.Series)
    )

    df = pd.concat(
        [
            news,
            results,
        ],
        axis=1
    )

    # --------------------------------------------------
    # BUILD COMPANY-LEVEL SUMMARY
    # --------------------------------------------------

    valid_news = df[
        df["catalyst_type"]
        != "UNCLASSIFIED"
    ].copy()

    if not valid_news.empty:

        company_summary = (
            valid_news
            .groupby("yahoo_ticker")
            .agg(

                positive_catalyst_count=(
                    "catalyst_score",
                    lambda x: (x > 0).sum()
                ),

                negative_catalyst_count=(
                    "catalyst_score",
                    lambda x: (x < 0).sum()
                ),

                net_catalyst_score=(
                    "catalyst_score",
                    "sum"
                ),

                strongest_positive_catalyst=(
                    "catalyst_score",
                    "max"
                ),

                strongest_negative_catalyst=(
                    "catalyst_score",
                    "min"
                ),

            )
            .reset_index()
        )

    else:

        company_summary = pd.DataFrame(
            columns=[
                "yahoo_ticker",
                "positive_catalyst_count",
                "negative_catalyst_count",
                "net_catalyst_score",
                "strongest_positive_catalyst",
                "strongest_negative_catalyst",
            ]
        )

    # --------------------------------------------------
    # MERGE SUMMARY BACK TO ARTICLE DATA
    # --------------------------------------------------

    df = df.merge(
        company_summary,
        on="yahoo_ticker",
        how="left"
    )

    summary_columns = [
        "positive_catalyst_count",
        "negative_catalyst_count",
        "net_catalyst_score",
        "strongest_positive_catalyst",
        "strongest_negative_catalyst",
    ]

    for column in summary_columns:

        df[column] = (
            pd.to_numeric(
                df[column],
                errors="coerce"
            )
            .fillna(0)
        )

    # --------------------------------------------------
    # COMPANY CATALYST STATUS
    # --------------------------------------------------

    df["company_catalyst_status"] = np.select(

        [
            df["net_catalyst_score"] >= 25,
            df["net_catalyst_score"] >= 10,
            df["net_catalyst_score"] <= -20,
            df["net_catalyst_score"] < 0,
        ],

        [
            "Strong Positive Catalysts",
            "Positive Catalysts",
            "Strong Negative Catalysts",
            "Negative Catalysts",
        ],

        default="Neutral / No Clear Catalyst"
    )

    # --------------------------------------------------
    # TIMESTAMP
    # --------------------------------------------------

    df["classified_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # --------------------------------------------------
    # SORT OUTPUT
    # --------------------------------------------------

    df = df.sort_values(
        by=[
            "net_catalyst_score",
            "catalyst_score",
        ],
        ascending=[
            False,
            False,
        ]
    )

    # --------------------------------------------------
    # SAVE OUTPUT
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
    # SUMMARY METRICS
    # --------------------------------------------------

    classified_count = (
        df["catalyst_type"]
        .ne("UNCLASSIFIED")
        .sum()
    )

    if len(df) > 0:

        classification_rate = (
            classified_count
            / len(df)
            * 100
        )

    else:

        classification_rate = 0

    # --------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------

    print("\n================================")
    print("Catalyst classification complete")
    print("================================")

    print(
        f"News articles analyzed: "
        f"{len(df)}"
    )

    print(
        f"Articles classified: "
        f"{classified_count}"
    )

    print(
        f"Classification rate: "
        f"{classification_rate:.1f}%"
    )

    print(
        f"Saved to: "
        f"{OUTPUT_FILE}"
    )

    print("\nCatalyst type distribution:")

    print(
        df["catalyst_type"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------
    # TOP COMPANY CATALYST SIGNALS
    # --------------------------------------------------

    print("\nTop company catalyst signals:")

    company_display = (
        df
        .drop_duplicates(
            subset=[
                "yahoo_ticker"
            ]
        )
        .sort_values(
            "net_catalyst_score",
            ascending=False
        )
    )

    display_columns = [

        column

        for column in [

            "symbol",
            "company_name",
            "positive_catalyst_count",
            "negative_catalyst_count",
            "net_catalyst_score",
            "company_catalyst_status",

        ]

        if column in company_display.columns

    ]

    print(
        company_display[
            display_columns
        ]
        .head(20)
        .to_string(
            index=False
        )
    )


if __name__ == "__main__":
    classify_catalysts()

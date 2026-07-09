from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

STOCK_SCORES_FILE = DATA_DIR / "stock_scores.csv"
OUTPUT_FILE = DATA_DIR / "sector_scores.csv"


def percentile_within_group(
    dataframe,
    metric,
    group_column,
    higher_is_better=True
):
    """
    Calculate percentile score from 0 to 100
    within each sector or industry.
    """

    if metric not in dataframe.columns:
        return pd.Series(
            np.nan,
            index=dataframe.index
        )

    numeric = pd.to_numeric(
        dataframe[metric],
        errors="coerce"
    )

    def rank_group(series):

        valid_count = series.notna().sum()

        if valid_count < 3:
            return pd.Series(
                np.nan,
                index=series.index
            )

        rank = series.rank(
            pct=True,
            method="average"
        ) * 100

        if not higher_is_better:
            rank = 100 - rank

        return rank

    temp = dataframe.copy()

    temp["_metric"] = numeric

    return (
        temp
        .groupby(
            group_column,
            dropna=False
        )["_metric"]
        .transform(rank_group)
    )


def weighted_average_available(
    dataframe,
    columns_and_weights
):
    """
    Weighted average using only available metrics.
    """

    weighted_sum = pd.Series(
        0.0,
        index=dataframe.index
    )

    available_weight = pd.Series(
        0.0,
        index=dataframe.index
    )

    for column, weight in columns_and_weights:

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


def calculate_discount_to_group_median(
    dataframe,
    metric,
    group_column
):
    """
    Calculate percentage discount or premium
    versus group median.

    Positive value = cheaper than sector median.
    Negative value = more expensive than sector median.
    """

    numeric = pd.to_numeric(
        dataframe[metric],
        errors="coerce"
    )

    valid_numeric = numeric.where(
        numeric > 0
    )

    group_median = (
        valid_numeric
        .groupby(dataframe[group_column])
        .transform("median")
    )

    discount = (
        (group_median - valid_numeric)
        / group_median
    ) * 100

    return discount


def calculate_sector_scores():

    print("Loading stock scores...")

    if not STOCK_SCORES_FILE.exists():

        raise FileNotFoundError(
            f"Stock scores not found: "
            f"{STOCK_SCORES_FILE}"
        )

    df = pd.read_csv(
        STOCK_SCORES_FILE
    )

    print(
        f"Loaded {len(df)} stocks."
    )

    # ----------------------------------------------
    # CHOOSE PEER GROUP
    # ----------------------------------------------

    if "sector" in df.columns:

        df["peer_group"] = (
            df["sector"]
            .fillna("Unknown")
        )

    elif "industry" in df.columns:

        df["peer_group"] = (
            df["industry"]
            .fillna("Unknown")
        )

    else:

        raise ValueError(
            "Neither sector nor industry "
            "column exists."
        )

    print(
        f"Peer groups found: "
        f"{df['peer_group'].nunique()}"
    )

    # ----------------------------------------------
    # GROUP SIZE
    # ----------------------------------------------

    df["peer_group_size"] = (
        df.groupby("peer_group")[
            "yahoo_ticker"
        ]
        .transform("count")
    )

    # ----------------------------------------------
    # QUALITY SCORES WITHIN SECTOR
    # ----------------------------------------------

    quality_metrics = {

        "revenue_growth": True,
        "earnings_growth": True,
        "return_on_equity": True,
        "operating_margin": True,
        "profit_margin": True,
        "debt_to_equity": False,
        "free_cash_flow": True,

    }

    quality_score_columns = []

    for metric, higher_is_better in (
        quality_metrics.items()
    ):

        if metric not in df.columns:
            continue

        score_column = (
            f"sector_score_{metric}"
        )

        df[score_column] = (
            percentile_within_group(
                dataframe=df,
                metric=metric,
                group_column="peer_group",
                higher_is_better=(
                    higher_is_better
                )
            )
        )

        quality_score_columns.append(
            score_column
        )

    quality_weights = [

        (
            "sector_score_revenue_growth",
            0.20
        ),

        (
            "sector_score_earnings_growth",
            0.15
        ),

        (
            "sector_score_return_on_equity",
            0.20
        ),

        (
            "sector_score_operating_margin",
            0.15
        ),

        (
            "sector_score_profit_margin",
            0.10
        ),

        (
            "sector_score_debt_to_equity",
            0.10
        ),

        (
            "sector_score_free_cash_flow",
            0.10
        ),

    ]

    df["sector_quality_score"] = (
        weighted_average_available(
            df,
            quality_weights
        )
    )

    # ----------------------------------------------
    # VALUATION SCORES WITHIN SECTOR
    # ----------------------------------------------

    valuation_metrics = [

        "trailing_pe",
        "forward_pe",
        "price_to_book",
        "enterprise_to_ebitda",

    ]

    for metric in valuation_metrics:

        if metric not in df.columns:
            continue

        # Negative valuation values are invalid

        df.loc[
            pd.to_numeric(
                df[metric],
                errors="coerce"
            ) <= 0,
            metric
        ] = np.nan

        score_column = (
            f"sector_score_{metric}"
        )

        df[score_column] = (
            percentile_within_group(
                dataframe=df,
                metric=metric,
                group_column="peer_group",
                higher_is_better=False
            )
        )

        discount_column = (
            f"discount_vs_sector_"
            f"{metric}_pct"
        )

        df[discount_column] = (
            calculate_discount_to_group_median(
                dataframe=df,
                metric=metric,
                group_column="peer_group"
            )
        )

    valuation_weights = [

        (
            "sector_score_trailing_pe",
            0.30
        ),

        (
            "sector_score_forward_pe",
            0.20
        ),

        (
            "sector_score_price_to_book",
            0.20
        ),

        (
            "sector_score_enterprise_to_ebitda",
            0.30
        ),

    ]

    df["sector_valuation_score"] = (
        weighted_average_available(
            df,
            valuation_weights
        )
    )

    # ----------------------------------------------
    # SECTOR COMPOSITE SCORE
    # ----------------------------------------------

    df["sector_composite_score"] = (

        df["sector_quality_score"] * 0.55

        +

        df["sector_valuation_score"] * 0.45

    )

    # ----------------------------------------------
    # PEER RANK
    # ----------------------------------------------

    df["peer_rank"] = (

        df.groupby(
            "peer_group"
        )[
            "sector_composite_score"
        ]

        .rank(
            ascending=False,
            method="min"
        )

    )

    # ----------------------------------------------
    # DATA CONFIDENCE
    # ----------------------------------------------

    expected_score_columns = (

        quality_score_columns

        + [

            f"sector_score_{metric}"

            for metric
            in valuation_metrics

            if (
                f"sector_score_{metric}"
                in df.columns
            )

        ]

    )

    df["sector_data_confidence_pct"] = (

        df[
            expected_score_columns
        ]

        .notna()

        .mean(axis=1)

        * 100

    )

    # ----------------------------------------------
    # PENALIZE SMALL PEER GROUPS
    # ----------------------------------------------

    df["peer_group_confidence"] = np.where(

        df["peer_group_size"] >= 10,
        1.00,

        np.where(

            df["peer_group_size"] >= 5,
            0.90,

            0.75

        )

    )

    df[
        "adjusted_sector_composite_score"
    ] = (

        df["sector_composite_score"]

        * df["peer_group_confidence"]

    )

    # ----------------------------------------------
    # ROUND SCORES
    # ----------------------------------------------

    score_columns = [

        column

        for column in df.columns

        if (
            "score" in column

            or "discount_vs_sector" in column

            or "confidence" in column
        )

    ]

    for column in score_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).round(2)

    # ----------------------------------------------
    # TIMESTAMP
    # ----------------------------------------------

    df[
        "sector_scores_calculated_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    # ----------------------------------------------
    # SORT
    # ----------------------------------------------

    df = df.sort_values(

        by=(
            "adjusted_sector_composite_score"
        ),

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
    print("Sector scoring complete")
    print("================================")

    print(
        f"Stocks scored: {len(df)}"
    )

    print(
        f"Peer groups: "
        f"{df['peer_group'].nunique()}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nTop 10 sector-relative candidates:")

    display_columns = [

        column

        for column in [

            "symbol",
            "company_name",
            "peer_group",
            "peer_group_size",
            "sector_quality_score",
            "sector_valuation_score",
            "adjusted_sector_composite_score",
            "peer_rank",
            "sector_data_confidence_pct",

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
    calculate_sector_scores()

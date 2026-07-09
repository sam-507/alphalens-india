from pathlib import Path
from datetime import datetime, timezone
import json
import os
import time

import pandas as pd
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CANDIDATE_FILE = DATA_DIR / "candidate_funnel.csv"
CATALYST_FILE = DATA_DIR / "catalyst_signals.csv"

OUTPUT_FILE = DATA_DIR / "ai_theses.csv"

TOP_CANDIDATES_TO_ANALYZE = 10

MODEL_NAME = "gpt-4.1-mini"

SLEEP_BETWEEN_REQUESTS = 1


def safe_value(row, column):

    value = row.get(column)

    if pd.isna(value):
        return None

    return value


def build_catalyst_summary(
    ticker,
    catalysts
):

    if catalysts.empty:
        return []

    company_news = catalysts[
        catalysts["yahoo_ticker"]
        == ticker
    ].copy()

    if company_news.empty:
        return []

    company_news = company_news[
        company_news["news_title"].notna()
    ]

    company_news = company_news.head(10)

    results = []

    for _, row in company_news.iterrows():

        results.append({

            "headline": row.get(
                "news_title"
            ),

            "source": row.get(
                "news_source"
            ),

            "published_at": row.get(
                "published_at"
            ),

            "catalyst_type": row.get(
                "catalyst_type"
            ),

            "catalyst_score": row.get(
                "catalyst_score"
            ),

        })

    return results


def build_company_payload(
    row,
    catalysts
):

    ticker = row.get(
        "yahoo_ticker"
    )

    payload = {

        "identity": {

            "symbol": safe_value(
                row,
                "symbol"
            ),

            "company_name": safe_value(
                row,
                "company_name"
            ),

            "sector": safe_value(
                row,
                "sector"
            ),

            "industry": safe_value(
                row,
                "industry"
            ),

        },

        "candidate_ranking": {

            "candidate_rank": safe_value(
                row,
                "candidate_rank"
            ),

            "candidate_score": safe_value(
                row,
                "candidate_score"
            ),

            "candidate_tier": safe_value(
                row,
                "candidate_tier"
            ),

        },

        "business_quality": {

            "business_quality_score": safe_value(
                row,
                "business_quality_score"
            ),

            "sector_quality_score": safe_value(
                row,
                "sector_quality_score"
            ),

        },

        "valuation": {

            "sector_valuation_score": safe_value(
                row,
                "sector_valuation_score"
            ),

            "trailing_pe": safe_value(
                row,
                "trailing_pe"
            ),

            "forward_pe": safe_value(
                row,
                "forward_pe"
            ),

            "price_to_book": safe_value(
                row,
                "price_to_book"
            ),

            "enterprise_to_ebitda": safe_value(
                row,
                "enterprise_to_ebitda"
            ),

        },

        "fundamental_inflection": {

            "inflection_score": safe_value(
                row,
                "inflection_score"
            ),

            "inflection_status": safe_value(
                row,
                "inflection_status"
            ),

            "revenue_yoy_pct": safe_value(
                row,
                "revenue_yoy_pct"
            ),

            "net_income_yoy_pct": safe_value(
                row,
                "net_income_yoy_pct"
            ),

            "operating_margin_change_pp": safe_value(
                row,
                "operating_margin_change_pp"
            ),

            "debt_reduction_pct": safe_value(
                row,
                "debt_reduction_pct"
            ),

            "profit_turnaround": safe_value(
                row,
                "profit_turnaround"
            ),

            "cash_flow_turnaround": safe_value(
                row,
                "cash_flow_turnaround"
            ),

        },

        "price_setup": {

            "price_setup_score": safe_value(
                row,
                "price_setup_score"
            ),

            "return_3m_pct": safe_value(
                row,
                "return_3m_pct"
            ),

            "return_6m_pct": safe_value(
                row,
                "return_6m_pct"
            ),

            "return_1y_pct": safe_value(
                row,
                "return_1y_pct"
            ),

            "pct_below_52_week_high": safe_value(
                row,
                "pct_below_52_week_high"
            ),

        },

        "macro_tailwind": {

            "sector_tailwind_score": safe_value(
                row,
                "sector_tailwind_score"
            ),

            "tailwind_classification": safe_value(
                row,
                "tailwind_classification"
            ),

        },

        "risk": {

            "risk_score": safe_value(
                row,
                "risk_score"
            ),

            "risk_level": safe_value(
                row,
                "risk_level"
            ),

            "risk_flags": safe_value(
                row,
                "risk_flags"
            ),

        },

        "recent_catalysts": (
            build_catalyst_summary(
                ticker,
                catalysts
            )
        ),

    }

    return payload


SYSTEM_PROMPT = """
You are an equity research analyst evaluating Indian listed companies.

Your job is NOT to recommend stocks blindly.

You must evaluate whether a company deserves deeper investment research based only on the evidence provided.

Important rules:

1. Never invent financial facts.
2. Never assume missing data.
3. Distinguish clearly between evidence, inference, and uncertainty.
4. A high quantitative score is not proof of a good investment.
5. Explicitly challenge the bullish thesis.
6. Look for possible value traps.
7. Recent news headlines may be incomplete or misleading.
8. Do not claim certainty about future stock returns.
9. Prefer evidence-based reasoning over generic commentary.
10. Return valid JSON only.

Return exactly this JSON structure:

{
    "investment_thesis": "2-4 sentence evidence-based thesis",
    "why_now": "Why this company may deserve attention now",
    "bull_case": [
        "point 1",
        "point 2",
        "point 3"
    ],
    "bear_case": [
        "point 1",
        "point 2",
        "point 3"
    ],
    "key_catalysts": [
        "catalyst 1",
        "catalyst 2"
    ],
    "key_risks": [
        "risk 1",
        "risk 2",
        "risk 3"
    ],
    "valuation_view": "Assessment of valuation evidence",
    "inflection_view": "Assessment of whether fundamentals are genuinely improving",
    "what_market_may_be_missing": "Possible overlooked factor, or state that evidence is insufficient",
    "invalidation_conditions": [
        "condition 1",
        "condition 2",
        "condition 3"
    ],
    "research_verdict": "HIGH_PRIORITY | RESEARCH | WATCHLIST | REJECT",
    "confidence_score": 0,
    "confidence_reason": "Reason for confidence score"
}
"""


def generate_thesis(
    client,
    company_payload
):

    user_prompt = (
        "Analyze this company using only "
        "the supplied evidence.\n\n"
        + json.dumps(
            company_payload,
            indent=2,
            default=str
        )
    )

    response = client.responses.create(

        model=MODEL_NAME,

        input=[

            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },

            {
                "role": "user",
                "content": user_prompt,
            },

        ],

    )

    text = response.output_text.strip()

    if text.startswith("```json"):
        text = text[7:]

    if text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    return json.loads(
        text.strip()
    )


def generate_ai_theses():

    print(
        "Loading candidate funnel..."
    )

    if not CANDIDATE_FILE.exists():

        raise FileNotFoundError(

            f"Candidate funnel not found: "
            f"{CANDIDATE_FILE}"

        )

    api_key = os.getenv(
        "OPENAI_API_KEY"
    )

    if not api_key:

        raise ValueError(
            "OPENAI_API_KEY is not configured."
        )

    client = OpenAI(
        api_key=api_key
    )

    candidates = pd.read_csv(
        CANDIDATE_FILE
    )

    candidates = candidates.sort_values(
        "candidate_score",
        ascending=False
    )

    candidates = candidates.head(
        TOP_CANDIDATES_TO_ANALYZE
    )

    if CATALYST_FILE.exists():

        catalysts = pd.read_csv(
            CATALYST_FILE
        )

    else:

        catalysts = pd.DataFrame()

    print(
        f"Companies selected for AI analysis: "
        f"{len(candidates)}"
    )

    results = []

    for position, (_, row) in enumerate(
        candidates.iterrows(),
        start=1
    ):

        ticker = row.get(
            "yahoo_ticker"
        )

        company_name = row.get(
            "company_name"
        )

        print(
            f"[{position}/{len(candidates)}] "
            f"Analyzing {company_name}..."
        )

        payload = build_company_payload(
            row,
            catalysts
        )

        try:

            thesis = generate_thesis(
                client,
                payload
            )

            result = {

                "yahoo_ticker": ticker,

                "symbol": row.get(
                    "symbol"
                ),

                "company_name": company_name,

                "candidate_rank": row.get(
                    "candidate_rank"
                ),

                "candidate_score": row.get(
                    "candidate_score"
                ),

                "investment_thesis": (
                    thesis.get(
                        "investment_thesis"
                    )
                ),

                "why_now": thesis.get(
                    "why_now"
                ),

                "bull_case": json.dumps(
                    thesis.get(
                        "bull_case",
                        []
                    ),
                    ensure_ascii=False
                ),

                "bear_case": json.dumps(
                    thesis.get(
                        "bear_case",
                        []
                    ),
                    ensure_ascii=False
                ),

                "key_catalysts": json.dumps(
                    thesis.get(
                        "key_catalysts",
                        []
                    ),
                    ensure_ascii=False
                ),

                "key_risks": json.dumps(
                    thesis.get(
                        "key_risks",
                        []
                    ),
                    ensure_ascii=False
                ),

                "valuation_view": thesis.get(
                    "valuation_view"
                ),

                "inflection_view": thesis.get(
                    "inflection_view"
                ),

                "what_market_may_be_missing": (
                    thesis.get(
                        "what_market_may_be_missing"
                    )
                ),

                "invalidation_conditions": (
                    json.dumps(
                        thesis.get(
                            "invalidation_conditions",
                            []
                        ),
                        ensure_ascii=False
                    )
                ),

                "research_verdict": thesis.get(
                    "research_verdict"
                ),

                "confidence_score": thesis.get(
                    "confidence_score"
                ),

                "confidence_reason": thesis.get(
                    "confidence_reason"
                ),

                "ai_status": "success",

                "error_message": None,

            }

        except Exception as error:

            result = {

                "yahoo_ticker": ticker,

                "symbol": row.get(
                    "symbol"
                ),

                "company_name": company_name,

                "candidate_rank": row.get(
                    "candidate_rank"
                ),

                "candidate_score": row.get(
                    "candidate_score"
                ),

                "ai_status": "failed",

                "error_message": (
                    str(error)[:1000]
                ),

            }

        results.append(
            result
        )

        time.sleep(
            SLEEP_BETWEEN_REQUESTS
        )

    output = pd.DataFrame(
        results
    )

    output[
        "generated_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    successful = (
        output["ai_status"]
        == "success"
    ).sum()

    failed = (
        output["ai_status"]
        == "failed"
    ).sum()

    print("\n================================")
    print("AI thesis generation complete")
    print("================================")

    print(
        f"Successful: {successful}"
    )

    print(
        f"Failed: {failed}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    if successful > 0:

        print("\nResearch verdict distribution:")

        print(
            output[
                output["ai_status"]
                == "success"
            ][
                "research_verdict"
            ]
            .value_counts()
            .to_string()
        )


if __name__ == "__main__":
    generate_ai_theses()

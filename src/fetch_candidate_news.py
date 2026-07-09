from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote_plus
import time

import pandas as pd
import requests
import feedparser


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CANDIDATE_FILE = DATA_DIR / "candidate_funnel.csv"
OUTPUT_FILE = DATA_DIR / "candidate_news.csv"


MAX_ARTICLES_PER_COMPANY = 10

REQUEST_TIMEOUT = 30

SLEEP_BETWEEN_REQUESTS = 0.25


def build_google_news_rss_url(
    company_name
):
    """
    Build a Google News RSS search URL
    focused on recent Indian business news.
    """

    query = (
        f'"{company_name}" '
        f'stock OR shares OR company '
        f'when:7d'
    )

    encoded_query = quote_plus(query)

    return (
        "https://news.google.com/rss/search"
        f"?q={encoded_query}"
        "&hl=en-IN"
        "&gl=IN"
        "&ceid=IN:en"
    )


def fetch_company_news(
    ticker,
    symbol,
    company_name
):

    url = build_google_news_rss_url(
        company_name
    )

    headers = {

        "User-Agent": (
            "Mozilla/5.0 "
            "(Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 "
            "Chrome/120.0 Safari/537.36"
        )

    }

    try:

        response = requests.get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        feed = feedparser.parse(
            response.content
        )

        rows = []

        for entry in (
            feed.entries[
                :MAX_ARTICLES_PER_COMPANY
            ]
        ):

            title = entry.get(
                "title"
            )

            link = entry.get(
                "link"
            )

            published = entry.get(
                "published"
            )

            source = None

            if (
                "source" in entry
                and entry.source
            ):

                source = entry.source.get(
                    "title"
                )

            rows.append({

                "yahoo_ticker": ticker,

                "symbol": symbol,

                "company_name": company_name,

                "news_title": title,

                "news_url": link,

                "published_at": published,

                "news_source": source,

                "fetch_status": "success",

                "error_message": None,

            })

        if not rows:

            rows.append({

                "yahoo_ticker": ticker,

                "symbol": symbol,

                "company_name": company_name,

                "fetch_status": "no_news",

                "error_message": None,

            })

        return rows

    except Exception as error:

        return [

            {

                "yahoo_ticker": ticker,

                "symbol": symbol,

                "company_name": company_name,

                "fetch_status": "failed",

                "error_message": (
                    str(error)[:500]
                ),

            }

        ]


def fetch_candidate_news():

    print(
        "Loading candidate funnel..."
    )

    if not CANDIDATE_FILE.exists():

        raise FileNotFoundError(

            f"Candidate funnel not found: "
            f"{CANDIDATE_FILE}"

        )

    candidates = pd.read_csv(
        CANDIDATE_FILE
    )

    if (
        "selected_for_deep_research"
        not in candidates.columns
    ):

        raise ValueError(

            "Column "
            "'selected_for_deep_research' "
            "not found."

        )

    selected = candidates[

        candidates[
            "selected_for_deep_research"
        ].astype(str).str.lower()
        == "true"

    ].copy()

    print(

        f"Companies selected for "
        f"news research: {len(selected)}"

    )

    all_rows = []

    for index, row in selected.iterrows():

        ticker = row.get(
            "yahoo_ticker"
        )

        symbol = row.get(
            "symbol"
        )

        company_name = row.get(
            "company_name"
        )

        print(

            f"Fetching news for "
            f"{company_name} "
            f"({symbol})..."

        )

        company_rows = (
            fetch_company_news(
                ticker=ticker,
                symbol=symbol,
                company_name=company_name
            )
        )

        all_rows.extend(
            company_rows
        )

        time.sleep(
            SLEEP_BETWEEN_REQUESTS
        )

    news = pd.DataFrame(
        all_rows
    )

    news[
        "fetched_at_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    news.to_csv(
        OUTPUT_FILE,
        index=False
    )

    successful_articles = (

        news[
            "news_title"
        ]

        .notna()

        .sum()

        if "news_title" in news.columns

        else 0

    )

    companies_with_news = (

        news[
            news[
                "news_title"
            ].notna()
        ][
            "yahoo_ticker"
        ]

        .nunique()

        if (
            "news_title" in news.columns
        )

        else 0

    )

    print("\n================================")
    print("Candidate news collection complete")
    print("================================")

    print(

        f"Selected companies: "
        f"{len(selected)}"

    )

    print(

        f"Companies with news: "
        f"{companies_with_news}"

    )

    print(

        f"Articles collected: "
        f"{successful_articles}"

    )

    print(

        f"Saved to: "
        f"{OUTPUT_FILE}"

    )


if __name__ == "__main__":

    fetch_candidate_news()

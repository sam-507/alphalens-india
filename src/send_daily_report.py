from pathlib import Path
from datetime import datetime
import ast
import html
import os
import smtplib
import ssl

import pandas as pd

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

RANKING_FILE = DATA_DIR / "final_opportunity_ranking.csv"
CHANGES_FILE = DATA_DIR / "thesis_changes.csv"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TOP_OPPORTUNITIES = 5

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def safe_text(value, default="Not available"):
    """
    Convert value safely to escaped HTML text.
    """

    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    return html.escape(str(value))


def safe_number(value, decimals=1):
    """
    Format a numeric value safely.
    """

    number = pd.to_numeric(
        value,
        errors="coerce"
    )

    if pd.isna(number):
        return "N/A"

    return f"{number:.{decimals}f}"


def parse_list(value):
    """
    Parse JSON-like or Python-list-like strings.
    """

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    if isinstance(value, list):
        return value

    try:
        parsed = ast.literal_eval(
            str(value)
        )

        if isinstance(parsed, list):
            return parsed

    except (ValueError, SyntaxError):
        pass

    return [str(value)]


def build_list_html(items):
    """
    Convert list items into HTML bullets.
    """

    if not items:
        return "<li>No evidence available.</li>"

    return "".join(
        f"<li>{safe_text(item)}</li>"
        for item in items
    )


# --------------------------------------------------
# BUILD TOP OPPORTUNITY CARD
# --------------------------------------------------

def build_opportunity_card(row, rank):

    company_name = safe_text(
        row.get("company_name")
    )

    symbol = safe_text(
        row.get("symbol")
    )

    sector = safe_text(
        row.get("sector")
    )

    score = safe_number(
        row.get("final_opportunity_score")
    )

    classification = safe_text(
        row.get(
            "final_opportunity_classification"
        )
    )

    candidate_score = safe_number(
        row.get("candidate_score")
    )

    confidence = safe_number(
        row.get("ai_confidence_score")
    )

    risk_score = safe_number(
        row.get("risk_score")
    )

    thesis = safe_text(
        row.get("investment_thesis")
    )

    why_now = safe_text(
        row.get("why_now")
    )

    bull_case = parse_list(
        row.get("bull_case")
    )

    bear_case = parse_list(
        row.get("bear_case")
    )

    catalysts = parse_list(
        row.get("key_catalysts")
    )

    risks = parse_list(
        row.get("key_risks")
    )

    invalidation_conditions = parse_list(
        row.get("invalidation_conditions")
    )

    return f"""
    <div style="
        border: 1px solid #dddddd;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        background-color: #ffffff;
    ">

        <h2 style="
            margin-top: 0;
            color: #1f2937;
        ">
            #{rank} {company_name} ({symbol})
        </h2>

        <p>
            <strong>Sector:</strong> {sector}<br>
            <strong>Final Score:</strong> {score}/100<br>
            <strong>Classification:</strong> {classification}<br>
            <strong>Quant Candidate Score:</strong> {candidate_score}/100<br>
            <strong>AI Confidence:</strong> {confidence}/100<br>
            <strong>Risk Score:</strong> {risk_score}/100
        </p>

        <h3>Investment Thesis</h3>
        <p>{thesis}</p>

        <h3>Why Now?</h3>
        <p>{why_now}</p>

        <h3>Bull Case</h3>
        <ul>
            {build_list_html(bull_case)}
        </ul>

        <h3>Bear Case</h3>
        <ul>
            {build_list_html(bear_case)}
        </ul>

        <h3>Key Catalysts</h3>
        <ul>
            {build_list_html(catalysts)}
        </ul>

        <h3>Key Risks</h3>
        <ul>
            {build_list_html(risks)}
        </ul>

        <h3>What Would Invalidate the Thesis?</h3>
        <ul>
            {build_list_html(
                invalidation_conditions
            )}
        </ul>

    </div>
    """


# --------------------------------------------------
# BUILD CHANGE SUMMARY
# --------------------------------------------------

def build_changes_html(changes):

    if changes.empty:

        return """
        <p>
            No material thesis changes detected
            since the previous run.
        </p>
        """

    if "change_importance" not in changes.columns:

        return """
        <p>
            No structured thesis-change data
            is available yet.
        </p>
        """

    meaningful = changes[
        changes["change_importance"].isin(
            ["HIGH", "MEDIUM"]
        )
    ].copy()

    if meaningful.empty:

        return """
        <p>
            No high or medium importance changes
            detected since the previous run.
        </p>
        """

    items = []

    for _, row in (
        meaningful
        .head(15)
        .iterrows()
    ):

        company = safe_text(
            row.get("company_name")
        )

        importance = safe_text(
            row.get("change_importance")
        )

        summary = safe_text(
            row.get("change_summary")
        )

        items.append(
            f"""
            <li>
                <strong>
                    [{importance}] {company}
                </strong>:
                {summary}
            </li>
            """
        )

    return (
        "<ul>"
        + "".join(items)
        + "</ul>"
    )


# --------------------------------------------------
# BUILD COMPLETE EMAIL
# --------------------------------------------------

def build_email_html(ranking, changes):

    today = datetime.now().strftime(
        "%d %B %Y"
    )

    top = (
        ranking
        .sort_values(
            "final_opportunity_score",
            ascending=False
        )
        .head(TOP_OPPORTUNITIES)
    )

    cards = []

    for rank, (_, row) in enumerate(
        top.iterrows(),
        start=1
    ):

        cards.append(
            build_opportunity_card(
                row,
                rank
            )
        )

    opportunity_html = "".join(cards)

    changes_html = build_changes_html(
        changes
    )

    number_of_opportunities = len(top)

    return f"""
    <html>
    <body style="
        font-family: Arial, sans-serif;
        background-color: #f4f6f8;
        color: #1f2937;
        padding: 20px;
    ">

        <div style="
            max-width: 850px;
            margin: auto;
        ">

            <div style="
                background-color: #111827;
                color: white;
                padding: 24px;
                border-radius: 10px;
                margin-bottom: 20px;
            ">

                <h1 style="margin: 0;">
                    AlphaLens India
                </h1>

                <p style="
                    margin-bottom: 0;
                    margin-top: 8px;
                ">
                    Daily Investment Research Brief
                    · {today}
                </p>

            </div>

            <div style="
                background-color: #ffffff;
                border-radius: 10px;
                padding: 20px;
                margin-bottom: 20px;
            ">

                <h2>
                    What Changed?
                </h2>

                {changes_html}

            </div>

            <h2>
                Top {number_of_opportunities}
                Research Opportunities
            </h2>

            {opportunity_html}

            <div style="
                background-color: #ffffff;
                border-radius: 10px;
                padding: 20px;
                margin-top: 20px;
                font-size: 13px;
                color: #6b7280;
            ">

                <strong>Important:</strong>
                This report is generated for research
                and educational purposes. It is not
                financial advice or a recommendation
                to buy or sell securities. Verify
                financial data, filings, valuations,
                risks, and investment suitability
                independently before making decisions.

            </div>

        </div>

    </body>
    </html>
    """


# --------------------------------------------------
# SEND EMAIL
# --------------------------------------------------

def send_email():

    print(
        "Loading final opportunity ranking..."
    )

    if not RANKING_FILE.exists():

        raise FileNotFoundError(
            f"Ranking file not found: "
            f"{RANKING_FILE}"
        )

    ranking = pd.read_csv(
        RANKING_FILE
    )

    print(
        f"Companies loaded: "
        f"{len(ranking)}"
    )

    if ranking.empty:

        raise ValueError(
            "Final opportunity ranking is empty."
        )

    if "final_opportunity_score" not in ranking.columns:

        raise ValueError(
            "Column 'final_opportunity_score' "
            "not found in ranking file."
        )

    if CHANGES_FILE.exists():

        changes = pd.read_csv(
            CHANGES_FILE
        )

    else:

        changes = pd.DataFrame()

    gmail_address = os.getenv(
        "GMAIL_ADDRESS"
    )

    gmail_app_password = os.getenv(
        "GMAIL_APP_PASSWORD"
    )

    if not gmail_address:

        raise ValueError(
            "GMAIL_ADDRESS is not configured."
        )

    if not gmail_app_password:

        raise ValueError(
            "GMAIL_APP_PASSWORD is not configured."
        )

    email_html = build_email_html(
        ranking,
        changes
    )

    today = datetime.now().strftime(
        "%d %b %Y"
    )

    subject = (
        f"AlphaLens India Daily Research Brief "
        f"· {today}"
    )

    message = MIMEMultipart(
        "alternative"
    )

    message["Subject"] = subject
    message["From"] = gmail_address
    message["To"] = gmail_address

    plain_text = (
        "AlphaLens India Daily Research Brief\n\n"
        "This email contains the latest ranked "
        "research opportunities generated by your "
        "AlphaLens pipeline. Please view the HTML "
        "version for the complete report."
    )

    message.attach(
        MIMEText(
            plain_text,
            "plain",
            "utf-8"
        )
    )

    message.attach(
        MIMEText(
            email_html,
            "html",
            "utf-8"
        )
    )

    print(
        f"Sending report to: "
        f"{gmail_address}"
    )

    context = ssl.create_default_context()

    with smtplib.SMTP_SSL(
        SMTP_SERVER,
        SMTP_PORT,
        context=context
    ) as server:

        server.login(
            gmail_address,
            gmail_app_password
        )

        server.sendmail(
            gmail_address,
            gmail_address,
            message.as_string()
        )

    companies_included = min(
        TOP_OPPORTUNITIES,
        len(ranking)
    )

    print("\n================================")
    print("Daily research email sent")
    print("================================")

    print(
        f"Recipient: "
        f"{gmail_address}"
    )

    print(
        f"Companies included: "
        f"{companies_included}"
    )


if __name__ == "__main__":
    send_email()

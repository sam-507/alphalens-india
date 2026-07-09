from pathlib import Path
import pandas as pd
import requests
from io import StringIO


# Official Nifty 500 constituent CSV
NIFTY_500_URL = (
    "https://www.niftyindices.com/IndexConstituent/"
    "ind_nifty500list.csv"
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = DATA_DIR / "nifty500_universe.csv"


def fetch_nifty500_universe():
    """Fetch the latest Nifty 500 constituents and save them locally."""

    print("Fetching latest Nifty 500 universe...")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
        )
    }

    response = requests.get(
        NIFTY_500_URL,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    # Standardise column names
    df.columns = [
        column.strip().lower().replace(" ", "_")
        for column in df.columns
    ]

    # Add Yahoo Finance compatible ticker
    if "symbol" in df.columns:
        df["yahoo_ticker"] = df["symbol"] + ".NS"

    # Add metadata
    df["active"] = True
    df["universe"] = "NIFTY_500"

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Success! Saved {len(df)} companies.")
    print(f"File created at: {OUTPUT_FILE}")
    print("\nFirst 5 companies:")
    print(df.head())


if __name__ == "__main__":
    fetch_nifty500_universe()

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_FILE = DATA_DIR / "india_macro_data.csv"


# --------------------------------------------------
# INDIA MACRO INDICATORS
#
# V1 uses a structured configuration layer.
# These values should later be replaced by automated
# official-source collection.
# --------------------------------------------------

INDIA_MACRO_INDICATORS = [

    {
        "indicator": "rbi_repo_rate",
        "display_name": "RBI Repo Rate",
        "value": None,
        "unit": "percent",
        "frequency": "policy_cycle",
        "source_type": "official_required",
    },

    {
        "indicator": "cpi_inflation",
        "display_name": "CPI Inflation",
        "value": None,
        "unit": "percent_yoy",
        "frequency": "monthly",
        "source_type": "official_required",
    },

    {
        "indicator": "real_gdp_growth",
        "display_name": "Real GDP Growth",
        "value": None,
        "unit": "percent_yoy",
        "frequency": "quarterly",
        "source_type": "official_required",
    },

    {
        "indicator": "manufacturing_pmi",
        "display_name": "Manufacturing PMI",
        "value": None,
        "unit": "index",
        "frequency": "monthly",
        "source_type": "public_data_required",
    },

    {
        "indicator": "services_pmi",
        "display_name": "Services PMI",
        "value": None,
        "unit": "index",
        "frequency": "monthly",
        "source_type": "public_data_required",
    },

    {
        "indicator": "iip_growth",
        "display_name": "Industrial Production Growth",
        "value": None,
        "unit": "percent_yoy",
        "frequency": "monthly",
        "source_type": "official_required",
    },

    {
        "indicator": "bank_credit_growth",
        "display_name": "Bank Credit Growth",
        "value": None,
        "unit": "percent_yoy",
        "frequency": "fortnightly",
        "source_type": "official_required",
    },

    {
        "indicator": "fiscal_deficit",
        "display_name": "Fiscal Deficit",
        "value": None,
        "unit": "percent_of_gdp",
        "frequency": "annual",
        "source_type": "official_required",
    },

    {
        "indicator": "government_capex_growth",
        "display_name": "Government Capex Growth",
        "value": None,
        "unit": "percent_yoy",
        "frequency": "annual",
        "source_type": "official_required",
    },

]


def build_india_macro_dataset():

    print("Building India macro indicator framework...")

    macro = pd.DataFrame(
        INDIA_MACRO_INDICATORS
    )

    macro["latest_period"] = None

    macro["previous_value"] = None

    macro["change"] = None

    macro["trend"] = "data_pending"

    macro["source_name"] = None

    macro["source_url"] = None

    macro["data_status"] = "pending_source"

    macro["fetched_at_utc"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    macro.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n================================")
    print("India macro framework complete")
    print("================================")

    print(
        f"Indicators configured: "
        f"{len(macro)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nConfigured indicators:")

    print(
        macro[
            [
                "indicator",
                "display_name",
                "frequency",
                "data_status",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    build_india_macro_dataset()

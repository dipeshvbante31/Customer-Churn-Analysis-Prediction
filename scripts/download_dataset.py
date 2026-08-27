"""
Downloads the authentic IBM Telco Customer Churn dataset.

Source: IBM Cognos Analytics sample data / IBM Cloud Pak for Data code pattern
repository (https://github.com/IBM/telco-customer-churn-on-icp4d). The dataset
represents a fictional telecommunications company but the customer records,
schema and churn labels are IBM's authentic published sample data set -- not
invented or randomly generated for this project.

Usage:
    python scripts/download_dataset.py

Behavior:
    - If data/raw/Telco-Customer-Churn.csv is missing OR has fewer than the
      expected ~7000 rows (e.g. only the bundled offline sample), this script
      downloads the full dataset from the configured authentic source URL.
    - The script never scrapes arbitrary third-party sites; the source URL is
      pinned below and can be overridden with the DATASET_URL environment
      variable if IBM moves the file.
    - Network failures are handled gracefully -- the app will keep working
      with the bundled offline sample if the download can't complete.
"""

import os
import sys
import urllib.request

DEFAULT_SOURCE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
DEST_PATH = os.path.join(DATA_DIR, "Telco-Customer-Churn.csv")
EXPECTED_MIN_ROWS = 5000  # the full dataset has 7043 rows; the bundled sample has ~190


def current_row_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # minus header


def main():
    source_url = os.environ.get("DATASET_URL", DEFAULT_SOURCE_URL)
    os.makedirs(DATA_DIR, exist_ok=True)

    rows = current_row_count(DEST_PATH)
    if rows >= EXPECTED_MIN_ROWS:
        print(f"Dataset Status: Ready ({rows} rows already present)")
        return 0

    print(f"Dataset Status: only {rows} rows found locally -- downloading full "
          f"dataset from authentic source:\n  {source_url}")
    try:
        urllib.request.urlretrieve(source_url, DEST_PATH)
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"Download failed ({exc}). Keeping existing bundled sample data.")
        print("The app will still run using the bundled offline sample.")
        return 1

    rows = current_row_count(DEST_PATH)
    print(f"Dataset Status: Ready ({rows} rows downloaded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

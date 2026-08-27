"""Dataset loading and validation for the Customer Churn Analytics app."""

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "PaymentMethod",
    "Churn",
]

# Columns that identify a customer rather than describe their behavior --
# never fed to the model as features.
ID_COLUMNS = ["customerID", "name"]

NUMERIC_ID_LIKE = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "Churn",
]

TARGET_COLUMN = "Churn"

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Telco-Customer-Churn.csv")


class DatasetValidationError(Exception):
    """Raised when an uploaded / loaded dataset fails validation."""


def load_dataset(path=None):
    """Load the churn dataset from disk, cleaning common data issues.

    Never raises on normal data-quality problems (missing values, blank
    TotalCharges) -- those are cleaned. Raises DatasetValidationError only
    for structural problems (missing required columns, empty file).
    """
    path = path or DATA_PATH
    if not os.path.exists(path):
        raise DatasetValidationError(f"Dataset file not found at {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DatasetValidationError(f"Could not read CSV file: {exc}")

    if df.empty:
        raise DatasetValidationError("Dataset is empty.")

    df = normalize_columns(df)
    validate_columns(df)
    df = clean_dataset(df)
    return df


def normalize_columns(df):
    """Normalize identifier columns so the rest of the pipeline and the
    database schema can rely on consistent names: 'customerID' and 'name'.
    Treats CustomerID/Name as identifiers, never as ML features.
    """
    df = df.copy()

    if "CustomerID" in df.columns and "customerID" not in df.columns:
        df = df.rename(columns={"CustomerID": "customerID"})
    if "customerID" not in df.columns:
        df["customerID"] = ["CUST{:05d}".format(i + 1) for i in range(len(df))]

    if "Name" in df.columns and "name" not in df.columns:
        df = df.rename(columns={"Name": "name"})
    if "name" not in df.columns:
        df["name"] = df["customerID"]

    return df


def validate_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError(
            "Dataset validation failed. Please check the required columns. "
            "Missing: " + ", ".join(missing)
        )

    if df[TARGET_COLUMN].isna().all():
        raise DatasetValidationError(
            "Dataset validation failed. The target column 'Churn' has no usable values."
        )


def clean_dataset(df):
    """Clean common Telco-dataset quirks: blank TotalCharges, duplicate IDs, whitespace."""
    df = df.copy()

    # TotalCharges is sometimes a blank string for brand-new customers (tenure=0);
    # some uploaded datasets omit it entirely -- fall back to a reasonable estimate.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
    elif "MonthlyCharges" in df.columns:
        tenure_for_estimate = df["tenure"] if "tenure" in df.columns else 1
        df["TotalCharges"] = df["MonthlyCharges"] * tenure_for_estimate.clip(lower=1) if hasattr(tenure_for_estimate, "clip") else df["MonthlyCharges"]

    for col in NUMERIC_ID_LIKE:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Duplicate CustomerIDs -- keep the first occurrence, log the rest
    if "customerID" in df.columns:
        dup_mask = df["customerID"].duplicated()
        n_dupes = int(dup_mask.sum())
        if n_dupes:
            logger.info("Dropped %s duplicate customerID row(s) during cleaning", n_dupes)
            df = df[~dup_mask]

    # Drop exact duplicate rows too
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %s duplicate row(s) during cleaning", dropped)

    # Normalize churn target to Yes/No strings if it came in as 0/1
    if df["Churn"].dtype != object:
        df["Churn"] = df["Churn"].map({1: "Yes", 0: "No"}).fillna(df["Churn"])

    df["Churn"] = df["Churn"].astype(str).str.strip()
    # Any value that isn't recognizably Yes/No is treated as missing and imputed below
    df.loc[~df["Churn"].str.lower().isin(["yes", "no"]), "Churn"] = pd.NA

    # Fill any remaining missing values sensibly
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = [c for c in df.select_dtypes(include="object").columns if c not in ("customerID", "name")]
    for col in categorical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna("Unknown")

    df = df.dropna(subset=["Churn"])

    return df


def validation_report(df):
    """Return a list of (ok: bool, message: str) tuples for display in the UI."""
    report = []
    report.append((True, "Dataset loaded"))

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.append((False, "Missing required columns: " + ", ".join(missing_cols)))
    else:
        report.append((True, "Required columns found"))

    report.append((TARGET_COLUMN in df.columns, "Target column found" if TARGET_COLUMN in df.columns
                    else "Target column missing"))

    n_missing = int(df.isna().sum().sum())
    report.append((n_missing == 0, f"Missing values detected: {n_missing}" if n_missing
                    else "No missing values"))

    n_dupes = int(df.duplicated().sum())
    report.append((True, f"Duplicate check complete ({n_dupes} found)"))

    return report

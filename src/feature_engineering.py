"""Feature engineering and preprocessing pipeline for the churn model."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns that make sense as model features for the Telco dataset. The app
# checks at runtime which of these actually exist in the loaded dataset, so
# it degrades gracefully for datasets with fewer columns.
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ID_COLUMNS = ["customerID", "name"]
TARGET_COLUMN = "Churn"


def tenure_band(tenure):
    """Bucket a tenure value (months) into a human-readable band, used by
    analytics and segmentation views."""
    if tenure <= 12:
        return "0-12 mo"
    if tenure <= 24:
        return "13-24 mo"
    if tenure <= 48:
        return "25-48 mo"
    return "49+ mo"


def available_features(df):
    """Return (numeric, categorical) feature lists that actually exist in df."""
    numeric = [c for c in NUMERIC_FEATURES if c in df.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return numeric, categorical


def build_preprocessor(df):
    """Build a ColumnTransformer sized to whichever columns are present."""
    numeric, categorical = available_features(df)

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical),
    ])

    return preprocessor, numeric, categorical


def get_feature_matrix(df):
    numeric, categorical = available_features(df)
    feature_cols = numeric + categorical
    X = df[feature_cols]
    y = (df[TARGET_COLUMN].astype(str).str.strip().str.lower() == "yes").astype(int)
    return X, y, feature_cols

"""Train, evaluate and select the best churn model, then serialize it."""

import json
import logging
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.evaluate_model import evaluate_classifier
from src.feature_engineering import build_preprocessor, get_feature_matrix

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

CANDIDATE_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
    ),
}


def train_and_select_best(df=None, test_size=0.2, random_state=42):
    """Train all candidate models, evaluate them, and persist the best one.

    Model selection uses F1 score primarily (imbalanced classes), with
    ROC-AUC as a tie-breaker -- never plain accuracy alone.
    """
    df = df if df is not None else load_dataset()
    X, y, feature_cols = get_feature_matrix(df)

    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            "Dataset validation failed. The target column needs both churned and "
            "retained customers to train a model."
        )
    if class_counts.min() < 2:
        raise ValueError(
            "Dataset validation failed. Each churn class needs at least 2 examples "
            "to train and evaluate a model -- this dataset is too small."
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        # Fall back to a non-stratified split for very small/imbalanced datasets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    preprocessor, numeric, categorical = build_preprocessor(df)

    results = {}
    fitted_pipelines = {}

    for name, estimator in CANDIDATE_MODELS.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_classifier(pipeline, X_test, y_test)
        results[name] = metrics
        fitted_pipelines[name] = pipeline
        logger.info("%s: %s", name, metrics)

    # Select best by F1, tie-break on ROC-AUC
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["roc_auc"]))
    best_pipeline = fitted_pipelines[best_name]

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "feature_cols": feature_cols,
            "numeric_features": numeric,
            "categorical_features": categorical,
            "model_name": best_name,
        },
        MODEL_PATH,
    )

    metrics_payload = {"models": results, "best_model": best_name}
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    payload = train_and_select_best()
    print(json.dumps(payload, indent=2))

"""Loads the trained model once and exposes prediction + risk classification.

The model is NOT retrained on every request -- train_model.py is run once
(at setup time, or automatically on first app startup if no model file
exists yet) and the serialized pipeline is loaded into memory here.
"""

import logging
import os

import joblib
import pandas as pd

from src.train_model import MODEL_PATH, train_and_select_best

logger = logging.getLogger(__name__)

# Configurable risk thresholds (spec: "Make these thresholds configurable")
RISK_THRESHOLDS = {
    "low_max": 0.30,
    "medium_max": 0.70,
}

_model_cache = {}


def get_model():
    """Return the cached loaded model bundle, training one if none exists yet."""
    if "bundle" in _model_cache:
        return _model_cache["bundle"]

    if not os.path.exists(MODEL_PATH):
        logger.info("No trained model found -- training one now (first run only).")
        train_and_select_best()

    bundle = joblib.load(MODEL_PATH)
    _model_cache["bundle"] = bundle
    return bundle


def reload_model():
    """Force a reload from disk (e.g. after retraining on a new upload)."""
    _model_cache.pop("bundle", None)
    return get_model()


def risk_level(probability):
    if probability <= RISK_THRESHOLDS["low_max"]:
        return "Low"
    if probability <= RISK_THRESHOLDS["medium_max"]:
        return "Medium"
    return "High"


def predict_one(customer: dict):
    """Predict churn probability for a single customer dict of raw field values."""
    bundle = get_model()
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    row = {col: customer.get(col) for col in feature_cols}
    X = pd.DataFrame([row])

    # Coerce numeric fields
    for col in bundle["numeric_features"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    proba = float(pipeline.predict_proba(X)[0, 1])
    prediction = "Will Churn" if proba >= 0.5 else "Will Stay"

    return {
        "prediction": prediction,
        "probability": round(proba, 4),
        "risk_level": risk_level(proba),
    }


def predict_batch(df: pd.DataFrame):
    """Predict churn probability for every row of a dataframe. Returns df with
    added prediction/probability/risk_level columns."""
    bundle = get_model()
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    missing = [c for c in feature_cols if c not in df.columns]
    for col in missing:
        df[col] = None

    X = df[feature_cols].copy()
    for col in bundle["numeric_features"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    probas = pipeline.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = probas.round(4)
    out["prediction"] = ["Will Churn" if p >= 0.5 else "Will Stay" for p in probas]
    out["risk_level"] = [risk_level(p) for p in probas]
    return out

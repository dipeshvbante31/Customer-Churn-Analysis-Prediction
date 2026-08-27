"""Explainable AI: feature-importance based explanations.

Uses the trained model's own feature importance (Random Forest) or
coefficients (Logistic Regression) rather than SHAP, to keep the deployment
simple and dependency-light. Explanations are always phrased as
"contributed to the prediction", never as a causal claim.
"""

import numpy as np


def _get_feature_names(preprocessor):
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []


def global_feature_importance(bundle, top_n=10):
    """Return the model's overall top features, for the Analytics page."""
    pipeline = bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    names = _get_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return []

    if not names or len(names) != len(importances):
        return []

    order = np.argsort(importances)[::-1][:top_n]
    return [
        {"feature": _friendly_name(names[i]), "importance": round(float(importances[i]), 4)}
        for i in order
    ]


def explain_prediction(bundle, customer_row, top_n=5):
    """Approximate a per-customer explanation using global importances
    weighted by how much this customer's values deviate from 'typical'
    (i.e. which categorical options are active / how extreme numeric values
    are). This is a lightweight, dependency-free stand-in for SHAP.
    """
    global_importance = global_feature_importance(bundle, top_n=20)
    if not global_importance:
        return []

    # naive relevance: keep the categorical one-hot features that are "on"
    # for this customer, plus the top numeric features, ranked by importance
    active_labels = set()
    for col in bundle["categorical_features"]:
        val = customer_row.get(col)
        if val is not None:
            active_labels.add(f"{col}: {val}".lower())

    scored = []
    for item in global_importance:
        feature = item["feature"]
        is_active = any(feature.lower() in label or label in feature.lower() for label in active_labels)
        is_numeric = feature in bundle["numeric_features"]
        if is_active or is_numeric:
            scored.append(item)

    scored = scored[:top_n] if scored else global_importance[:top_n]

    for item in scored:
        if item["importance"] >= 0.15:
            item["impact"] = "High Impact"
        elif item["importance"] >= 0.05:
            item["impact"] = "Medium Impact"
        else:
            item["impact"] = "Lower Impact"
        item["note"] = "This factor contributed to the model's prediction."

    return scored


def _friendly_name(raw_name):
    """Turn 'cat__Contract_Month-to-month' into 'Contract: Month-to-month'."""
    name = raw_name.split("__", 1)[-1]
    if "_" in name:
        parts = name.split("_", 1)
        return f"{parts[0]}: {parts[1]}"
    return name

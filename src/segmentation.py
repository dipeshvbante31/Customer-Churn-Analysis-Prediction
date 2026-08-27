"""Customer segmentation using K-Means clustering on tenure/charges/churn-risk."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEGMENT_NAMES = [
    "High-Value Loyal Customers",
    "New Customers",
    "Price-Sensitive Customers",
    "High-Risk Customers",
    "Low-Engagement Customers",
]


def build_segments(df_with_predictions: pd.DataFrame, n_clusters=5, random_state=42):
    """Cluster customers on tenure, monthly charges and churn probability,
    then label each cluster using its aggregate characteristics.
    """
    features = df_with_predictions[["tenure", "MonthlyCharges", "churn_probability"]].copy()
    features = features.fillna(features.median(numeric_only=True))

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    n_clusters = min(n_clusters, max(2, len(df_with_predictions) // 10 or 2))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)

    out = df_with_predictions.copy()
    out["segment_id"] = labels

    summary = []
    for seg_id in sorted(out["segment_id"].unique()):
        seg = out[out["segment_id"] == seg_id]
        summary.append({
            "segment_id": int(seg_id),
            "label": _label_segment(seg),
            "size": int(len(seg)),
            "avg_tenure": round(float(seg["tenure"].mean()), 1),
            "avg_monthly_charges": round(float(seg["MonthlyCharges"].mean()), 2),
            "avg_churn_probability": round(float(seg["churn_probability"].mean()), 4),
            "churn_rate": round(float((seg["prediction"] == "Will Churn").mean()), 4),
            "revenue_contribution": round(float(seg["MonthlyCharges"].sum()), 2),
        })

    return out, sorted(summary, key=lambda s: -s["revenue_contribution"])


def _label_segment(seg: pd.DataFrame) -> str:
    """Pick a human-readable label from the cluster's aggregate stats."""
    avg_tenure = seg["tenure"].mean()
    avg_charges = seg["MonthlyCharges"].mean()
    avg_risk = seg["churn_probability"].mean()

    if avg_risk >= 0.6:
        return "High-Risk Customers"
    if avg_tenure <= 6:
        return "New Customers"
    if avg_tenure >= 48 and avg_charges >= 70:
        return "High-Value Loyal Customers"
    if avg_charges <= 40:
        return "Price-Sensitive Customers"
    return "Low-Engagement Customers"

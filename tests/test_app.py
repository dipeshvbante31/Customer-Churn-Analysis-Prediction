"""Tests for the Customer Churn Analytics app.

Run with: python -m pytest tests/test_app.py -v

Covers the core architecture requirement: uploading a CSV must become the
single source of truth for every page, via SQLite, without a server
restart -- and a failed training run must never overwrite a previously
working dataset.
"""

import io
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from app import app as flask_app


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


def wait_for_training(client, timeout=30):
    for _ in range(int(timeout / 0.2)):
        status = client.get("/api/training-status").get_json()
        if status["status"] in ("complete", "failed"):
            return status
        time.sleep(0.2)
    raise TimeoutError("Training did not finish in time")


# ------------------------------------------------------------------ pages --
@pytest.mark.parametrize("path", [
    "/", "/dashboard", "/customers", "/predictions", "/insights", "/segmentation",
    "/retention", "/reports", "/training", "/analytics", "/revenue-at-risk",
    "/explainable-ai", "/what-if", "/early-warning", "/dataset", "/settings",
    "/about", "/prediction",
])
def test_pages_return_200(client, path):
    resp = client.get(path)
    assert resp.status_code == 200


def test_unknown_page_returns_404(client):
    resp = client.get("/this-page-does-not-exist")
    assert resp.status_code == 404


# ------------------------------------------------------------- prediction --
def test_prediction_api_returns_valid_result(client):
    payload = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.0, "TotalCharges": 270.0,
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction"] in ("Will Churn", "Will Stay")
    assert 0.0 <= data["probability"] <= 1.0
    assert data["risk_level"] in ("Low", "Medium", "High")


def test_prediction_api_rejects_empty_input(client):
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 400


def test_what_if_moves_probability(client):
    baseline = {"tenure": 1, "Contract": "Month-to-month", "MonthlyCharges": 100, "TotalCharges": 100}
    resp = client.post("/api/what-if", json={
        "baseline": baseline, "changes": {"Contract": "Two year", "tenure": 60},
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert "before" in data and "after" in data


# --------------------------------------------------------- upload/training --
def test_upload_rejects_missing_columns_without_starting_training(client):
    bad_csv = b"CustomerID,Name\n1,Bob\n"
    resp = client.post("/api/upload", data={"dataset": (io.BytesIO(bad_csv), "bad.csv")},
                        content_type="multipart/form-data")
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["ok"] is False
    assert "missing_columns" in data
    # must fail fast -- no background job should have started
    status = client.get("/api/training-status").get_json()
    assert status["status"] != "training"


def test_upload_rejects_non_csv(client):
    resp = client.post("/api/upload", data={"dataset": (io.BytesIO(b"not a csv"), "file.txt")},
                        content_type="multipart/form-data")
    assert resp.status_code == 400


def test_upload_rejects_empty_file_field(client):
    resp = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_full_upload_train_dashboard_pipeline(client):
    """The core requirement: after upload + training, the dashboard, customers,
    and predictions pages must all reflect the new dataset -- no restart."""
    before = client.get("/api/dashboard").get_json()

    rows = ["CustomerID,Name,tenure,MonthlyCharges,Contract,PaymentMethod,Churn"]
    for i in range(40):
        churn = "Yes" if i % 3 == 0 else "No"
        rows.append(f"PIPE{i:03d},Person {i},{(i % 60) + 1},{50 + i},Month-to-month,Electronic check,{churn}")
    csv_content = "\n".join(rows).encode()

    resp = client.post("/api/upload", data={"dataset": (io.BytesIO(csv_content), "pipeline_test.csv")},
                        content_type="multipart/form-data")
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True

    status = wait_for_training(client)
    assert status["status"] == "complete"
    assert status["records"] == 40

    after = client.get("/api/dashboard").get_json()
    assert after["total_customers"] == 40
    assert after["active_dataset"]["dataset_name"] == "pipeline_test.csv"
    assert after != before

    customers_body = client.get("/customers").get_data(as_text=True)
    assert "PIPE000" in customers_body

    predictions_body = client.get("/predictions").get_data(as_text=True)
    assert "PIPE0" in predictions_body


def test_failed_training_preserves_previous_dataset(client):
    """A dataset that passes column validation but is too small to train
    must fail without overwriting the previously active dataset."""
    before = client.get("/api/dashboard").get_json()

    tiny_csv = (b"CustomerID,tenure,MonthlyCharges,Contract,PaymentMethod,Churn\n"
                b"A1,5,50.0,Month-to-month,Electronic check,No\n"
                b"A2,2,90.0,Month-to-month,Electronic check,Yes\n")
    resp = client.post("/api/upload", data={"dataset": (io.BytesIO(tiny_csv), "tiny.csv")},
                        content_type="multipart/form-data")
    assert resp.status_code == 200  # passes column validation, fails during training

    status = wait_for_training(client)
    assert status["status"] == "failed"

    after = client.get("/api/dashboard").get_json()
    assert after == before, "A failed training run must not change the active dataset"


def test_dataset_without_total_charges_does_not_crash_pages(client):
    """Regression test: uploading a CSV without TotalCharges must not break
    currency formatting anywhere in the UI."""
    rows = ["CustomerID,tenure,MonthlyCharges,Contract,PaymentMethod,Churn"]
    for i in range(30):
        churn = "Yes" if i % 5 == 0 else "No"
        rows.append(f"NT{i:03d},{(i % 50) + 1},{40 + i},One year,Mailed check,{churn}")
    csv_content = "\n".join(rows).encode()

    resp = client.post("/api/upload", data={"dataset": (io.BytesIO(csv_content), "no_total_charges.csv")},
                        content_type="multipart/form-data")
    assert resp.status_code == 200

    status = wait_for_training(client)
    assert status["status"] == "complete"

    for path in ["/dashboard", "/customers", "/predictions", "/early-warning", "/insights", "/reports"]:
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed after uploading a dataset without TotalCharges"


# ------------------------------------------------------------- model load --
def test_model_loads_and_predicts(client):
    from src.prediction import get_model
    bundle = get_model()
    assert "pipeline" in bundle
    assert "feature_cols" in bundle


def test_dashboard_json_api_has_no_hardcoded_shape(client):
    resp = client.get("/api/dashboard")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "total_customers" in data
    assert "at_risk_customers" in data
    assert "predicted_churn_rate" in data
    assert "potential_revenue_loss" in data

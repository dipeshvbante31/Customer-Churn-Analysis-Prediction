"""Customer Churn Analytics -- Flask application entry point.

Architecture: SQLite (src/database.py) is the single source of truth.
Every page and API endpoint reads from the database -- there is no
per-page hardcoded or cached copy of the data. Uploading a new CSV
validates it, trains a model on it in a background thread with live
progress, and only writes to the database (replacing the previous
active dataset) once training has actually succeeded.
"""

import io
import json
import logging
import os
import threading
import traceback

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from src import database
from src.data_loader import (
    DatasetValidationError,
    REQUIRED_COLUMNS,
    clean_dataset,
    load_dataset,
    normalize_columns,
    validate_columns,
)
from src.explainability import explain_prediction, global_feature_importance
from src.prediction import RISK_THRESHOLDS, get_model, predict_batch, predict_one, reload_model
from src.segmentation import build_segments
from src.train_model import METRICS_PATH, train_and_select_best

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB upload limit

database.init_db()

DATASET_INFO_STATIC = {
    "name": "IBM Telco Customer Churn",
    "source": "IBM Cognos Analytics sample data (IBM Cloud Pak for Data code pattern)",
    "source_url": "https://github.com/IBM/telco-customer-churn-on-icp4d",
    "license": "IBM sample / educational use",
}

# ---------------------------------------------------------- training job --
_training_lock = threading.Lock()
_training_state = {
    "status": "idle",          # idle | validating | preparing | training | predicting | updating | complete | failed
    "message": "No training run yet.",
    "dataset_name": None,
    "records": None,
    "model_name": None,
    "predictions_generated": None,
    "error": None,
    "training_id": None,
}


def _set_state(**kwargs):
    with _training_lock:
        _training_state.update(kwargs)


def _get_state():
    with _training_lock:
        return dict(_training_state)


def run_training_job(csv_bytes, filename):
    """Validate -> train -> predict -> persist. Only writes to the database
    if training succeeds, so a failed run never overwrites the previous
    working dataset."""
    training_id = None
    try:
        _set_state(status="validating", message="Validating dataset", error=None, dataset_name=filename)
        df = pd.read_csv(io.BytesIO(csv_bytes))
        if df.empty:
            raise DatasetValidationError("Dataset validation failed. Please check the required columns.")
        df = normalize_columns(df)
        validate_columns(df)
        df = clean_dataset(df)

        _set_state(status="preparing", message="Preparing features")
        training_id = database.start_training_run(filename, len(df))
        _set_state(training_id=training_id)

        _set_state(status="training", message="Training model")
        metrics_payload = train_and_select_best(df=df)
        best_model = metrics_payload["best_model"]
        best_metrics = metrics_payload["models"][best_model]

        _set_state(status="predicting", message="Generating predictions")
        reload_model()
        pred_df = predict_batch(df)

        _set_state(status="updating", message="Updating dashboard")
        database.replace_customers(df)
        database.save_predictions(pred_df)

        total = len(pred_df)
        at_risk = int(pred_df["risk_level"].isin(["Medium", "High"]).sum())
        churn_rate = round(100 * (pred_df["prediction"] == "Will Churn").mean(), 1) if total else 0
        revenue_loss = round(pred_df.loc[pred_df["risk_level"] == "High", "MonthlyCharges"].sum(), 2)
        database.save_dashboard_metrics(total, at_risk, churn_rate, revenue_loss)

        database.complete_training_run(training_id, best_model, best_metrics)

        _set_state(
            status="complete",
            message="Training completed successfully",
            records=total,
            model_name=best_model,
            predictions_generated=total,
        )
    except DatasetValidationError as e:
        if training_id:
            database.fail_training_run(training_id, str(e))
        _set_state(status="failed", message=str(e), error=str(e))
    except Exception as e:
        logger.error("Training failed: %s", traceback.format_exc())
        friendly = "Training failed. Your previous working dataset has been preserved."
        if training_id:
            database.fail_training_run(training_id, str(e))
        _set_state(status="failed", message=friendly, error=str(e))


# -------------------------------------------------------------- bootstrap --
def seed_initial_dataset_if_empty():
    """On first run (empty database), load the bundled authentic sample so
    the app isn't blank before anyone uploads a CSV."""
    if database.has_any_data():
        return
    try:
        df = load_dataset()
        training_id = database.start_training_run("Telco-Customer-Churn.csv (bundled sample)", len(df))
        metrics_payload = train_and_select_best(df=df)
        best_model = metrics_payload["best_model"]
        best_metrics = metrics_payload["models"][best_model]
        pred_df = predict_batch(df)

        database.replace_customers(df)
        database.save_predictions(pred_df)

        total = len(pred_df)
        at_risk = int(pred_df["risk_level"].isin(["Medium", "High"]).sum())
        churn_rate = round(100 * (pred_df["prediction"] == "Will Churn").mean(), 1) if total else 0
        revenue_loss = round(pred_df.loc[pred_df["risk_level"] == "High", "MonthlyCharges"].sum(), 2)
        database.save_dashboard_metrics(total, at_risk, churn_rate, revenue_loss)
        database.complete_training_run(training_id, best_model, best_metrics)
        logger.info("Seeded database with bundled dataset (%s records)", total)
    except Exception:
        logger.error("Failed to seed initial dataset: %s", traceback.format_exc())


seed_initial_dataset_if_empty()


# ---------------------------------------------------------------- helpers --
def get_active_df():
    """The one dataframe every page reads from: customers + predictions,
    joined, with column names matching the rest of the ML pipeline."""
    df = database.get_customers_with_predictions_df()
    if df.empty:
        return df
    df = df.rename(columns={"predicted_churn": "prediction"})
    return df


def active_dataset_info():
    run = database.get_active_training_run()
    total = database.count_customers()
    return {
        "dataset_name": run["dataset_name"] if run else None,
        "records": total,
        "last_trained": run["completed_at"] if run else None,
        "model_name": run["model_name"] if run else None,
        "status": "Ready" if run and run["training_status"] == "completed" else "No data yet",
    }


def dataset_info():
    info = dict(DATASET_INFO_STATIC)
    df = get_active_df()
    info["records"] = len(df)
    info["features"] = max(0, len(df.columns) - 3) if not df.empty else 0
    info["target"] = "Churn"
    return info


def compute_insights(df):
    """Generate plain-language insights from the active dataset -- never
    hardcoded, always derived from whatever data is currently loaded."""
    items = []

    if "Contract" in df.columns:
        grp = df.groupby("Contract")["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean() * 100)
        if len(grp):
            worst = grp.idxmax()
            items.append(f"'{worst}' contracts have the highest churn rate in this dataset, at {grp.max():.1f}%.")

    if "tenure" in df.columns:
        churned = df[df["Churn"].astype(str).str.lower() == "yes"]["tenure"]
        retained = df[df["Churn"].astype(str).str.lower() == "no"]["tenure"]
        if len(churned) and len(retained):
            items.append(
                f"Churned customers have an average tenure of {churned.mean():.1f} months, "
                f"compared to {retained.mean():.1f} months for retained customers -- "
                f"newer customers appear more likely to churn."
            )

    if "MonthlyCharges" in df.columns:
        churned = df[df["Churn"].astype(str).str.lower() == "yes"]["MonthlyCharges"]
        retained = df[df["Churn"].astype(str).str.lower() == "no"]["MonthlyCharges"]
        if len(churned) and len(retained):
            direction = "higher" if churned.mean() > retained.mean() else "lower"
            items.append(
                f"Churned customers pay {direction} average monthly charges "
                f"(${churned.mean():.2f}) than retained customers (${retained.mean():.2f})."
            )

    for service in ["OnlineSecurity", "TechSupport"]:
        if service in df.columns:
            grp = df.groupby(service)["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean() * 100)
            if "No" in grp.index and "Yes" in grp.index:
                items.append(
                    f"Customers without {service} churn at {grp['No']:.1f}%, versus "
                    f"{grp['Yes']:.1f}% for those who have it."
                )

    if "risk_level" in df.columns and "Contract" in df.columns:
        high = df[df["risk_level"] == "High"]
        if len(high):
            top_segment = high["Contract"].value_counts().idxmax()
            items.append(f"Among high-risk customers, '{top_segment}' is the most common contract type.")

    return items


def top_recommendation_text(df):
    """One dynamic sentence for the dashboard's recommendation banner --
    generated from the active dataset, never hardcoded."""
    parts = []
    if "Contract" in df.columns and "risk_level" in df.columns:
        mtm_high = df[(df["Contract"] == "Month-to-month") & (df["risk_level"] == "High")]
        if len(mtm_high):
            parts.append("month-to-month contracts")
    if "MonthlyCharges" in df.columns and "risk_level" in df.columns:
        high = df[df["risk_level"] == "High"]
        if len(high) and high["MonthlyCharges"].mean() > df["MonthlyCharges"].mean():
            parts.append("high monthly charges")
    if parts:
        return "Focus on customers with " + " and ".join(parts) + " to reduce churn."
    return "Review the Insights and Recommendations pages for detailed retention guidance."


def top_churn_drivers(bundle, top_n=5):
    """Feature importances rescaled to a 0-100 bar width, with an
    High/Medium/Low impact label -- used by the dashboard's driver list."""
    importance = global_feature_importance(bundle, top_n=top_n)
    if not importance:
        return []
    max_val = max(item["importance"] for item in importance) or 1
    drivers = []
    for item in importance:
        pct = round(100 * item["importance"] / max_val)
        if item["importance"] >= 0.15:
            impact = "High"
        elif item["importance"] >= 0.05:
            impact = "Medium"
        else:
            impact = "Low"
        drivers.append({"feature": item["feature"], "bar_pct": pct, "impact": impact})
    return drivers


def risk_distribution_stats(df):
    counts = df["risk_level"].value_counts()
    total = len(df) or 1
    low = int(counts.get("Low", 0))
    medium = int(counts.get("Medium", 0))
    high = int(counts.get("High", 0))
    return {
        "low": {"count": low, "pct": round(100 * low / total, 1)},
        "medium": {"count": medium, "pct": round(100 * medium / total, 1)},
        "high": {"count": high, "pct": round(100 * high / total, 1)},
    }


# ---------------------------------------------------------------- errors --
@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", code=404, message="Page not found."), 404


@app.errorhandler(500)
def server_error(e):
    logger.error("Server error: %s", traceback.format_exc())
    return render_template("error.html", code=500, message="Something went wrong on our end."), 500


# --------------------------------------------------------------- pages ----
@app.route("/")
@app.route("/dashboard")
def dashboard():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Dashboard")

    metrics = database.get_dashboard_metrics()
    kpis = {
        "total_customers": metrics["total_customers"] if metrics else len(df),
        "at_risk_customers": metrics["at_risk_customers"] if metrics else int(df["risk_level"].isin(["Medium", "High"]).sum()),
        "predicted_churn_rate": metrics["predicted_churn_rate"] if metrics else 0,
        "potential_revenue_loss": metrics["potential_revenue_loss"] if metrics else 0,
    }

    charts = build_dashboard_charts(df)
    history = database.get_training_history(limit=5)
    has_history = len(history) > 1

    bundle = get_model()
    drivers = top_churn_drivers(bundle, top_n=5)
    risk_stats = risk_distribution_stats(df)
    recommendation_text = top_recommendation_text(df)

    return render_template("dashboard.html", kpis=kpis, charts=charts,
                            active=active_dataset_info(), has_history=has_history,
                            drivers=drivers, risk_stats=risk_stats, risk_thresholds=RISK_THRESHOLDS,
                            recommendation_text=recommendation_text)


def build_dashboard_charts(df):
    charts = {}

    charts["churn_distribution"] = {
        "labels": ["Retained", "Churned"],
        "data": [
            int((df["Churn"].astype(str).str.lower() == "no").sum()),
            int((df["Churn"].astype(str).str.lower() == "yes").sum()),
        ],
    }

    if "Contract" in df.columns:
        grp = df.groupby("Contract")["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean() * 100)
        charts["churn_by_contract"] = {"labels": list(grp.index), "data": [round(v, 1) for v in grp.values]}

        # Share of total customers per contract type (sums to 100%) -- used
        # for the donut, which shows composition, not churn rate.
        share = df["Contract"].value_counts(normalize=True) * 100
        charts["contract_share"] = {"labels": list(share.index), "data": [round(v, 1) for v in share.values]}

    if "tenure" in df.columns:
        bins = [0, 12, 24, 48, 1000]
        labels = ["0-12mo", "13-24mo", "25-48mo", "49mo+"]
        band = pd.cut(df["tenure"], bins=bins, labels=labels, include_lowest=True)
        grp = df.groupby(band, observed=True)["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean() * 100)
        charts["churn_by_tenure"] = {"labels": [str(l) for l in grp.index], "data": [round(v, 1) for v in grp.values]}

    if "MonthlyCharges" in df.columns:
        bins = [0, 35, 70, 105, 10000]
        labels = ["$0-35", "$35-70", "$70-105", "$105+"]
        band = pd.cut(df["MonthlyCharges"], bins=bins, labels=labels, include_lowest=True)
        grp = df.groupby(band, observed=True)["Churn"].apply(lambda s: (s.astype(str).str.lower() == "yes").mean() * 100)
        charts["churn_by_charges"] = {"labels": [str(l) for l in grp.index], "data": [round(v, 1) for v in grp.values]}

    if "risk_level" in df.columns:
        risk_counts = df["risk_level"].value_counts()
        charts["risk_distribution"] = {"labels": list(risk_counts.index), "data": [int(v) for v in risk_counts.values]}

    return charts


@app.route("/customers")
def customers():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Customers")

    page = int(request.args.get("page", 1))
    per_page = 25
    search = request.args.get("search", "").strip().lower()
    sort_by = request.args.get("sort", "")
    risk_filter = request.args.get("risk", "")
    contract_filter = request.args.get("contract", "")

    view = df.copy()
    if search:
        mask = view["customerID"].astype(str).str.lower().str.contains(search)
        if "name" in view.columns:
            mask = mask | view["name"].astype(str).str.lower().str.contains(search)
        view = view[mask]
    if risk_filter and "risk_level" in view.columns:
        view = view[view["risk_level"] == risk_filter]
    if contract_filter and "Contract" in view.columns:
        view = view[view["Contract"] == contract_filter]
    if sort_by and sort_by in view.columns:
        view = view.sort_values(sort_by, ascending=False)

    total = len(view)
    start = (page - 1) * per_page
    page_rows = view.iloc[start:start + per_page]

    columns = ["customerID", "name", "churn_probability", "prediction", "risk_level",
               "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn"]
    columns = [c for c in columns if c in page_rows.columns]

    contracts = sorted(df["Contract"].dropna().unique().tolist()) if "Contract" in df.columns else []

    return render_template("customers.html", rows=page_rows[columns].to_dict(orient="records"),
                            page=page, total_pages=max(1, (total + per_page - 1) // per_page),
                            search=search, total=total, risk_filter=risk_filter,
                            contract_filter=contract_filter, contracts=contracts)


@app.route("/predictions")
def predictions_page():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Predictions")

    risk_filter = request.args.get("risk", "")
    churn_filter = request.args.get("churn", "")

    view = df.copy()
    if risk_filter:
        view = view[view["risk_level"] == risk_filter]
    if churn_filter == "churn":
        view = view[view["prediction"] == "Will Churn"]
    elif churn_filter == "not_churn":
        view = view[view["prediction"] == "Will Stay"]

    view = view.sort_values("churn_probability", ascending=False)
    columns = ["customerID", "name", "churn_probability", "risk_level", "prediction",
               "Contract", "MonthlyCharges", "tenure"]
    columns = [c for c in columns if c in view.columns]

    return render_template("predictions.html", rows=view[columns].head(300).to_dict(orient="records"),
                            risk_filter=risk_filter, churn_filter=churn_filter, total=len(view))


@app.route("/prediction", methods=["GET"])
def prediction_page():
    df = database.get_customers_df()
    fields = field_metadata(df) if not df.empty else []
    return render_template("prediction.html", fields=fields, thresholds=RISK_THRESHOLDS)


def field_metadata(df, exclude=("customerID", "name", "Churn")):
    numeric_types = ("int64", "float64", "int32", "float32")
    fields = []
    for col in df.columns:
        if col in exclude:
            continue
        if str(df[col].dtype) in numeric_types and col != "SeniorCitizen":
            fields.append({"name": col, "type": "number"})
        else:
            options = sorted(x for x in df[col].dropna().unique().tolist())
            if col == "SeniorCitizen":
                options = [0, 1]
            fields.append({"name": col, "type": "select", "options": options})
    return fields


@app.route("/analytics")
def analytics():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Analytics")

    bundle = get_model()
    importance = global_feature_importance(bundle, top_n=12)

    numeric_cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in df.columns]
    stats = {c: {
        "mean": round(float(df[c].mean()), 2),
        "median": round(float(df[c].median()), 2),
        "std": round(float(df[c].std()), 2),
    } for c in numeric_cols}

    corr = df[numeric_cols + ["churn_probability"]].corr().round(2) if numeric_cols else None
    corr_data = {"labels": list(corr.columns), "matrix": corr.values.tolist()} if corr is not None else None

    with open(METRICS_PATH) as f:
        model_metrics = json.load(f)

    return render_template("analytics.html", importance=importance, stats=stats,
                            corr=corr_data, model_metrics=model_metrics)


@app.route("/insights")
def insights():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Insights")
    return render_template("insights.html", items=compute_insights(df))


@app.route("/segmentation")
def segmentation():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Segments")
    _, summary = build_segments(df)
    return render_template("segmentation.html", segments=summary)


@app.route("/revenue-at-risk")
def revenue_at_risk():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Revenue at Risk")

    high = df[df["risk_level"] == "High"]
    medium = df[df["risk_level"] == "Medium"]
    revenue_high = round(high["MonthlyCharges"].sum(), 2)
    revenue_medium = round(medium["MonthlyCharges"].sum(), 2)
    retainable = round(0.4 * revenue_high + 0.15 * revenue_medium, 2)

    return render_template("revenue.html", high_count=len(high), medium_count=len(medium),
                            revenue_high=revenue_high, revenue_medium=revenue_medium, retainable=retainable)


@app.route("/explainable-ai")
def explainable_ai():
    if database.count_customers() == 0:
        return render_template("empty_state.html", target="Explainable AI")
    bundle = get_model()
    importance = global_feature_importance(bundle, top_n=10)
    return render_template("explainable.html", importance=importance)


@app.route("/what-if", methods=["GET"])
def what_if_page():
    df = database.get_customers_df()
    fields = field_metadata(df) if not df.empty else []
    return render_template("simulator.html", fields=fields)


@app.route("/early-warning")
def early_warning():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Early Warning")

    sort_by = request.args.get("sort", "churn_probability")
    risk_filter = request.args.get("risk", "")

    view = df[df["risk_level"].isin(["High", "Medium"])].copy()
    if risk_filter:
        view = view[view["risk_level"] == risk_filter]
    sort_col = sort_by if sort_by in view.columns else "churn_probability"
    view = view.sort_values(sort_col, ascending=False)

    columns = ["customerID", "name", "churn_probability", "risk_level", "tenure",
               "MonthlyCharges", "Contract", "PaymentMethod"]
    columns = [c for c in columns if c in view.columns]

    return render_template("early_warning.html", rows=view[columns].head(200).to_dict(orient="records"),
                            sort_by=sort_by, risk_filter=risk_filter)


@app.route("/retention")
def retention_recommendations():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Recommendations")

    high_risk = df[df["risk_level"] == "High"].head(50)
    recs = []
    for _, row in high_risk.iterrows():
        actions = []
        if row.get("Contract") == "Month-to-month":
            actions.append("Consider offering a suitable long-term contract option.")
        if row.get("MonthlyCharges", 0) and row["MonthlyCharges"] > df["MonthlyCharges"].median():
            actions.append("Review pricing concerns / personalized plan options.")
        if row.get("TechSupport") == "No":
            actions.append("Offer additional support if service issues are present.")
        if row.get("OnlineSecurity") == "No":
            actions.append("Promote the online security add-on.")
        if not actions:
            actions.append("Monitor this customer closely.")
        recs.append({
            "customerID": row.get("customerID"), "name": row.get("name"),
            "risk_level": row.get("risk_level"), "churn_probability": row.get("churn_probability"),
            "actions": actions,
        })

    general = []
    if "Contract" in df.columns:
        mtm_high = df[(df["Contract"] == "Month-to-month") & (df["risk_level"] == "High")]
        if len(mtm_high):
            general.append("High-risk month-to-month customers -> Consider retention offers.")
    if "MonthlyCharges" in df.columns:
        general.append("Customers with high monthly charges -> Consider personalized pricing/plan recommendations.")
    if "OnlineSecurity" in df.columns:
        no_sec_high = df[(df.get("OnlineSecurity") == "No") & (df["risk_level"] == "High")]
        if len(no_sec_high):
            general.append("Customers without online security -> Consider security-service promotion.")

    return render_template("retention.html", recommendations=recs, general=general)


@app.route("/reports")
def reports():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Reports")

    active = active_dataset_info()
    metrics = database.get_dashboard_metrics()
    history = database.get_training_history(limit=10)
    with open(METRICS_PATH) as f:
        model_metrics = json.load(f)

    return render_template("reports.html", active=active, metrics=metrics,
                            history=history, model_metrics=model_metrics)


@app.route("/training", methods=["GET"])
def training_page():
    return render_template("training.html", active=active_dataset_info(),
                            history=database.get_training_history(limit=5))


@app.route("/dataset")
def dataset_page():
    df = get_active_df()
    if df.empty:
        return render_template("empty_state.html", target="Dataset")

    numeric_features = [c for c in df.select_dtypes(include="number").columns if c not in ("SeniorCitizen",)]
    categorical_features = [c for c in df.select_dtypes(include="object").columns if c not in ("customerID", "name")]
    target_dist = df["Churn"].value_counts().to_dict()

    return render_template("dataset.html", info=dataset_info(), missing=int(df.isna().sum().sum()),
                            duplicates=int(df.duplicated().sum()), numeric_features=numeric_features,
                            categorical_features=categorical_features, target_dist=target_dist,
                            active=active_dataset_info())


@app.route("/settings")
def settings_page():
    return render_template("settings.html", thresholds=RISK_THRESHOLDS)


@app.route("/about")
def about():
    return render_template("about.html")


# ------------------------------------------------------------ upload/train
@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("dataset")
    if file is None or file.filename == "":
        return jsonify({"ok": False, "error": "No file provided."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "error": "Only CSV files are accepted."}), 400

    content = file.read()

    # Fast synchronous pre-check so obviously-bad files fail immediately
    # rather than kicking off a background job that's doomed anyway.
    try:
        preview_df = pd.read_csv(io.BytesIO(content))
    except Exception:
        return jsonify({"ok": False, "error": "Could not parse the uploaded file as CSV."}), 400
    if preview_df.empty:
        return jsonify({"ok": False, "error": "Dataset validation failed. Please check the required columns."}), 400
    preview_df = normalize_columns(preview_df)
    try:
        validate_columns(preview_df)
    except DatasetValidationError as e:
        missing = [c for c in REQUIRED_COLUMNS if c not in preview_df.columns]
        return jsonify({"ok": False, "error": str(e), "missing_columns": missing}), 400

    if _get_state()["status"] in ("validating", "preparing", "training", "predicting", "updating"):
        return jsonify({"ok": False, "error": "A training run is already in progress. Please wait for it to finish."}), 409

    thread = threading.Thread(target=run_training_job, args=(content, file.filename), daemon=True)
    thread.start()

    return jsonify({"ok": True, "started": True})


# Backward-compatible alias
@app.route("/upload", methods=["POST"])
def upload_dataset():
    return api_upload()


@app.route("/api/train", methods=["POST"])
def api_train():
    """Retrain on the currently active dataset (no new file)."""
    if database.count_customers() == 0:
        return jsonify({"ok": False, "error": "No dataset is loaded yet. Upload a CSV first."}), 400
    if _get_state()["status"] in ("validating", "preparing", "training", "predicting", "updating"):
        return jsonify({"ok": False, "error": "A training run is already in progress."}), 409

    df = database.get_customers_df()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    content = buf.getvalue().encode()
    active = database.get_active_training_run()
    name = active["dataset_name"] if active else "active_dataset.csv"

    thread = threading.Thread(target=run_training_job, args=(content, name), daemon=True)
    thread.start()
    return jsonify({"ok": True, "started": True})


@app.route("/api/training-status")
def api_training_status():
    return jsonify(_get_state())


# --------------------------------------------------------------- JSON APIs
@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    if not payload:
        return jsonify({"error": "No customer data provided."}), 400
    try:
        result = predict_one(payload)
        return jsonify(result)
    except Exception:
        logger.error("Prediction failed: %s", traceback.format_exc())
        return jsonify({"error": "Prediction failed. Please check the submitted values."}), 500


@app.route("/api/what-if", methods=["POST"])
def api_what_if():
    payload = request.get_json(silent=True) or {}
    baseline = payload.get("baseline", {})
    changes = payload.get("changes", {})
    try:
        before = predict_one(baseline)
        merged = {**baseline, **changes}
        after = predict_one(merged)
        diff = round((after["probability"] - before["probability"]) * 100, 1)
        return jsonify({"before": before, "after": after, "probability_change_pct_points": diff})
    except Exception:
        logger.error("What-if simulation failed: %s", traceback.format_exc())
        return jsonify({"error": "Simulation failed. Please check the submitted values."}), 500


@app.route("/api/explain", methods=["POST"])
def api_explain():
    payload = request.get_json(silent=True) or {}
    try:
        bundle = get_model()
        factors = explain_prediction(bundle, payload, top_n=6)
        return jsonify({"factors": factors})
    except Exception:
        logger.error("Explain failed: %s", traceback.format_exc())
        return jsonify({"error": "Could not generate an explanation."}), 500


@app.route("/api/dashboard")
def api_dashboard():
    df = get_active_df()
    metrics = database.get_dashboard_metrics()
    if df.empty or metrics is None:
        return jsonify({"total_customers": 0, "at_risk_customers": 0,
                         "predicted_churn_rate": 0, "potential_revenue_loss": 0})
    return jsonify({
        "total_customers": metrics["total_customers"],
        "at_risk_customers": metrics["at_risk_customers"],
        "predicted_churn_rate": metrics["predicted_churn_rate"],
        "potential_revenue_loss": metrics["potential_revenue_loss"],
        "active_dataset": active_dataset_info(),
    })


@app.route("/api/customers")
def api_customers():
    df = get_active_df()
    if df.empty:
        return jsonify([])
    columns = ["customerID", "name", "churn_probability", "prediction", "risk_level",
               "tenure", "MonthlyCharges", "Contract"]
    columns = [c for c in columns if c in df.columns]
    return jsonify(df[columns].head(500).to_dict(orient="records"))


@app.route("/api/predictions")
def api_predictions():
    df = get_active_df()
    if df.empty:
        return jsonify([])
    risk_filter = request.args.get("risk", "")
    churn_filter = request.args.get("churn", "")
    view = df.copy()
    if risk_filter:
        view = view[view["risk_level"] == risk_filter]
    if churn_filter == "churn":
        view = view[view["prediction"] == "Will Churn"]
    elif churn_filter == "not_churn":
        view = view[view["prediction"] == "Will Stay"]
    columns = ["customerID", "name", "churn_probability", "risk_level", "prediction", "Contract", "MonthlyCharges", "tenure"]
    columns = [c for c in columns if c in view.columns]
    return jsonify(view[columns].head(500).to_dict(orient="records"))


@app.route("/api/insights")
def api_insights():
    df = get_active_df()
    return jsonify({"items": compute_insights(df) if not df.empty else []})


@app.route("/api/segments")
def api_segments():
    df = get_active_df()
    if df.empty:
        return jsonify([])
    _, summary = build_segments(df)
    return jsonify(summary)


@app.route("/api/revenue-at-risk")
def api_revenue_at_risk():
    df = get_active_df()
    if df.empty:
        return jsonify({"high_risk_customers": 0, "revenue_at_risk": 0})
    high = df[df["risk_level"] == "High"]
    return jsonify({"high_risk_customers": len(high), "revenue_at_risk": round(high["MonthlyCharges"].sum(), 2)})


@app.route("/api/reports")
def api_reports():
    df = get_active_df()
    if df.empty:
        return jsonify({"active_dataset": None})
    metrics = database.get_dashboard_metrics()
    return jsonify({"active_dataset": active_dataset_info(), "metrics": metrics})


@app.route("/customers/export.csv")
def export_customers_csv():
    df = get_active_df()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(io.BytesIO(buf.getvalue().encode()), mimetype="text/csv",
                      as_attachment=True, download_name="customer_churn_export.csv")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")

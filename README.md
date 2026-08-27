# Customer Churn Analytics

A production-ready, SaaS-style Customer Churn Analytics web application built with Flask, Pandas, and Scikit-learn. It predicts which customers are likely to churn, explains why, estimates revenue at risk, and provides data-driven retention insights.

## Project Overview

Customer Churn Analytics analyzes customer behavior using the authentic **IBM Telco Customer Churn** dataset, trains and compares real Machine Learning models (Logistic Regression and Random Forest), and serves live predictions, analytics, and simulations through a Flask web dashboard. Nothing on the dashboard is hardcoded — every KPI, chart, prediction, and segment is computed from the loaded dataset and the trained model at request time.

## Features

- **Dashboard** — dynamic KPIs (total customers, churn rate, retention rate, high-risk customers, revenue at risk) and interactive Plotly charts
- **Customer Prediction** — form-based single-customer churn prediction with probability gauge
- **Analytics** — feature importance, univariate statistics, correlation heatmap, model comparison table
- **Customer Segmentation** — K-Means clustering into behavior-based segments (High-Value Loyal, New, Price-Sensitive, High-Risk, etc.)
- **Revenue at Risk** — estimated monthly revenue tied to at-risk customers, with a documented methodology
- **Explainable AI** — feature-importance based explanations, framed as contribution rather than causation
- **What-If Simulator** — change a customer's attributes and see the model's prediction update live
- **Early Warning System** — sortable, filterable table of high/medium risk customers
- **Retention Recommendations** — practical, data-driven suggestions per high-risk customer
- **Dataset Page** — provenance, license, data-quality report, and CSV upload with automatic validation + retraining
- **Light/Dark Mode**, fully responsive layout
- **CSV Export** of the customer table

## Tech Stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11+, Flask |
| Data Science | Pandas, NumPy, Scikit-learn, Joblib |
| ML Models | Logistic Regression, Random Forest |
| Visualization | Plotly.js |
| Frontend | HTML5, CSS3, vanilla JavaScript |
| Production server | Gunicorn |

Deep learning is intentionally not used — this project focuses on practical, explainable, traditional ML.

## Data Science Workflow

```
Authentic Dataset (IBM Telco Customer Churn)
      -> Data Validation
      -> Data Cleaning (blank TotalCharges, duplicates, missing values)
      -> Feature Engineering
      -> Categorical Encoding + Numerical Scaling (ColumnTransformer)
      -> Train/Test Split (stratified)
      -> Model Training (Logistic Regression, Random Forest)
      -> Model Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
      -> Best Model Selection (by F1 + ROC-AUC, never accuracy alone)
      -> Model Serialization (joblib)
      -> Flask Prediction API
      -> Web Dashboard
```

## Machine Learning Models

Two models are trained and compared on every training run:

- **Logistic Regression** (`class_weight="balanced"`)
- **Random Forest** (200 trees, max depth 8, `class_weight="balanced"`)

The best model is selected by **F1 score**, with **ROC-AUC** as a tie-breaker — churn datasets are imbalanced, so accuracy alone is never used for selection. Metrics for both models are stored in `models/metrics.json` and shown on the Analytics page.

The trained pipeline (preprocessing + model) is serialized with `joblib` and loaded **once** at app startup — it is never retrained on every prediction request. Retraining only happens when you run `train_model.py` manually or upload a new dataset.

## Architecture

**SQLite (`data/processed/app.db`) is the single source of truth.** Every page and every JSON API endpoint reads from it — there is no hardcoded or per-page copy of dashboard numbers, customer lists, or predictions.

```
Upload CSV
    -> Validate columns (fails fast, synchronously, before any training starts)
    -> Background thread: clean data -> train model -> generate predictions
    -> Only on success: write customers + predictions + metrics to SQLite,
       mark this training run as the active one
    -> Dashboard / Customers / Predictions / Insights / Segments /
       Recommendations / Reports all read the new active dataset immediately
```

If training fails (e.g. a dataset too small to split into train/test, or a corrupt file), the database is **never touched** — the previously active dataset keeps serving every page. Only a successful run replaces it.

Training runs in a background thread so the Data Upload / Training page can show live progress (`GET /api/training-status`) — Uploading → Validating → Preparing Features → Training Model → Generating Predictions → Updating Dashboard → Complete — without blocking the request.

Tables: `customers`, `predictions`, `training_runs`, `dashboard_metrics` (see `src/database.py`). All access goes through that module, so swapping SQLite for PostgreSQL later only means changing `database.py`.

## Project Structure

```
customer-churn-analytics/
├── app.py                     # Flask app: routes, pages, JSON APIs
├── requirements.txt
├── Procfile
├── README.md
├── .gitignore
├── .env.example
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv   # bundled authentic offline sample
│   └── processed/
│
├── models/
│   ├── churn_model.joblib     # serialized best pipeline (generated by train_model.py)
│   └── metrics.json           # evaluation metrics for both candidate models
│
├── scripts/
│   └── download_dataset.py    # fetches the full 7,043-row authentic dataset
│
├── src/
│   ├── data_loader.py         # loading, validation, cleaning
│   ├── feature_engineering.py # ColumnTransformer preprocessing pipeline
│   ├── train_model.py         # trains + evaluates + selects + saves best model
│   ├── evaluate_model.py      # Accuracy/Precision/Recall/F1/ROC-AUC/Confusion Matrix
│   ├── prediction.py          # loads model once, single & batch prediction, risk levels
│   ├── explainability.py      # feature-importance based explanations
│   └── segmentation.py        # K-Means customer segmentation
│
├── templates/                 # Jinja2 templates for every page
├── static/css/style.css       # design system (light + dark theme)
│
└── tests/
    └── test_app.py            # page, API, upload-validation, model-load tests
```

## Dataset

**Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — IBM's authentic published sample dataset representing a fictional telecommunications company, widely used for churn-analytics education and demos. It is real customer-record data (~7,043 customers, 21 columns) with an authentic churn label, not synthetic or invented data.

**Bundled offline sample:** `data/raw/Telco-Customer-Churn.csv` ships with ~190 real rows from the same authentic dataset so the app runs immediately without internet access.

**Full dataset:** run the download script to fetch all 7,043 rows from the pinned authentic source URL:

```bash
python scripts/download_dataset.py
```

If the download fails (no internet access), the app keeps working with the bundled offline sample — it never crashes.

## Installation

```bash
git clone <repository-url>
cd customer-churn-analytics

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Dataset Setup

```bash
python scripts/download_dataset.py   # optional: fetches the full 7,043-row dataset
python -m src.train_model            # trains and saves the model (also runs automatically on first request if no model exists yet)
```

## Running Locally

```bash
python app.py
```

Then open **http://127.0.0.1:5000**

## Environment Variables

Copy `.env.example` to `.env` and adjust as needed:

```
SECRET_KEY=change-this-to-a-random-secret-key
FLASK_DEBUG=0
PORT=5000
```

## API Documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/dashboard` | Dynamic KPI summary (from `dashboard_metrics` table) |
| GET | `/api/customers` | Customer list with predictions |
| GET | `/api/predictions` | Predictions, filterable by `?risk=` / `?churn=` |
| GET | `/api/insights` | Plain-language insights generated from the active dataset |
| GET | `/api/segments` | Customer segmentation summary |
| GET | `/api/revenue-at-risk` | Revenue-at-risk summary |
| GET | `/api/reports` | Active dataset + metrics summary |
| POST | `/api/upload` | Validate a new CSV and kick off background training |
| POST | `/api/train` | Retrain on the currently active dataset |
| GET | `/api/training-status` | Poll live training progress |
| POST | `/api/predict` | Predict churn for one customer |
| POST | `/api/what-if` | Re-run prediction with changed attributes |
| POST | `/api/explain` | Per-customer factor explanation |
| GET | `/customers/export.csv` | Export customer table as CSV |

**Example — `POST /api/predict`**

Request body: JSON object of customer fields, e.g. `{"tenure": 3, "MonthlyCharges": 90.0, "Contract": "Month-to-month", ...}`

Response:
```json
{
  "prediction": "Will Churn",
  "probability": 0.82,
  "risk_level": "High"
}
```

## Deployment

The app is deployable behind Gunicorn:

```bash
gunicorn app:app
```

`Procfile` is included for platforms like Heroku/Render that read it automatically. Set `SECRET_KEY` (and optionally `DATASET_URL`) as environment variables in your hosting platform rather than hardcoding them.

## Testing

```bash
python -m pytest tests/test_app.py -v
```

Tests cover: every page returning 200, 404 on unknown routes, valid/invalid prediction input, the what-if simulator actually changing the probability, dataset-upload validation (missing columns, non-CSV, empty file), model loading, and the dashboard JSON API.

## Screenshots

_Add screenshots of the Dashboard, Prediction, and Analytics pages here before publishing to GitHub._

## Future Improvements

- SHAP-based per-customer explanations (currently uses lightweight model feature-importance instead, to keep deployment dependency-light)
- Optional XGBoost as a third candidate model
- Persist uploaded datasets/models across restarts (currently in-memory + local files)
- Authentication for the dataset-upload endpoint in multi-user deployments

## Developer Information

See the **About** page in the running app for developer contact details (placeholders — fill in your own name, email, GitHub, and Instagram in `templates/about.html`).

## Ethics Note

Machine learning predictions in this application are estimates based on historical data — they are not guaranteed outcomes. Explanations describe what contributed to a prediction, not what caused a customer's decision. Revenue-at-risk figures are estimates for prioritization, not guaranteed financial loss.

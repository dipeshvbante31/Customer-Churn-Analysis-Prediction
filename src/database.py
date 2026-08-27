"""SQLite-backed persistence layer -- the application's single source of truth.

Every page reads from here (via app.py), never from hardcoded values or
per-page caches. Structured so it can be swapped for PostgreSQL later:
all access goes through the functions in this module, none of it leaks
raw SQL into app.py or the templates.
"""

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "app.db")

_lock = threading.Lock()  # SQLite + a threaded training job -> serialize writes


def _now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            customerID TEXT PRIMARY KEY,
            name TEXT,
            gender TEXT,
            SeniorCitizen INTEGER,
            Partner TEXT,
            Dependents TEXT,
            tenure REAL,
            PhoneService TEXT,
            MultipleLines TEXT,
            InternetService TEXT,
            OnlineSecurity TEXT,
            OnlineBackup TEXT,
            DeviceProtection TEXT,
            TechSupport TEXT,
            StreamingTV TEXT,
            StreamingMovies TEXT,
            Contract TEXT,
            PaperlessBilling TEXT,
            PaymentMethod TEXT,
            MonthlyCharges REAL,
            TotalCharges REAL,
            Churn TEXT
        );

        CREATE TABLE IF NOT EXISTS predictions (
            customerID TEXT PRIMARY KEY,
            churn_probability REAL,
            predicted_churn TEXT,
            risk_level TEXT,
            prediction_date TEXT
        );

        CREATE TABLE IF NOT EXISTS training_runs (
            training_id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT,
            number_of_records INTEGER,
            training_status TEXT,
            model_name TEXT,
            accuracy REAL,
            precision_score REAL,
            recall REAL,
            f1_score REAL,
            roc_auc REAL,
            error_message TEXT,
            started_at TEXT,
            completed_at TEXT,
            is_active INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS dashboard_metrics (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            total_customers INTEGER,
            at_risk_customers INTEGER,
            predicted_churn_rate REAL,
            potential_revenue_loss REAL,
            updated_at TEXT
        );
        """)


# ------------------------------------------------------------- customers --
def replace_customers(df):
    """Replace the entire customers table with the given dataframe -- the
    uploaded CSV becomes the single source of truth for every page."""
    records = df.to_dict(orient="records")
    with _lock, get_conn() as conn:
        conn.execute("DELETE FROM customers")
        conn.execute("DELETE FROM predictions")
        cols = ["customerID", "name", "gender", "SeniorCitizen", "Partner", "Dependents",
                "tenure", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]
        placeholders = ",".join("?" * len(cols))
        rows = [tuple(r.get(c) for c in cols) for r in records]
        conn.executemany(f"INSERT OR REPLACE INTO customers ({','.join(cols)}) VALUES ({placeholders})", rows)


def get_customers_df():
    import pandas as pd
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM customers").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def count_customers():
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) c FROM customers").fetchone()["c"]


# ------------------------------------------------------------ predictions --
def save_predictions(pred_df):
    now = _now()
    rows = [
        (r["customerID"], float(r["churn_probability"]), r["prediction"], r["risk_level"], now)
        for _, r in pred_df.iterrows()
    ]
    with _lock, get_conn() as conn:
        conn.execute("DELETE FROM predictions")
        conn.executemany(
            "INSERT OR REPLACE INTO predictions "
            "(customerID, churn_probability, predicted_churn, risk_level, prediction_date) "
            "VALUES (?,?,?,?,?)",
            rows,
        )


def get_predictions_df():
    import pandas as pd
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM predictions").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_customers_with_predictions_df():
    """The single dataframe every page should read from: customers joined
    with their latest predictions."""
    import pandas as pd
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT c.*, p.churn_probability, p.predicted_churn, p.risk_level, p.prediction_date
            FROM customers c
            LEFT JOIN predictions p ON c.customerID = p.customerID
        """).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


# ---------------------------------------------------------- training_runs --
def start_training_run(dataset_name, number_of_records):
    """Record that a new training run has begun. Deliberately does NOT touch
    is_active on other rows -- the previous active run stays active until
    (and unless) this new run actually completes successfully."""
    with _lock, get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO training_runs (dataset_name, number_of_records, training_status, started_at, is_active) "
            "VALUES (?,?,?,?,0)",
            (dataset_name, number_of_records, "training", _now()),
        )
        return cur.lastrowid


def complete_training_run(training_id, model_name, metrics):
    with _lock, get_conn() as conn:
        conn.execute("UPDATE training_runs SET is_active = 0")
        conn.execute(
            "UPDATE training_runs SET training_status=?, model_name=?, accuracy=?, precision_score=?, "
            "recall=?, f1_score=?, roc_auc=?, completed_at=?, is_active=1 WHERE training_id=?",
            (
                "completed", model_name, metrics.get("accuracy"), metrics.get("precision"),
                metrics.get("recall"), metrics.get("f1"), metrics.get("roc_auc"), _now(), training_id,
            ),
        )


def fail_training_run(training_id, error_message):
    with _lock, get_conn() as conn:
        conn.execute(
            "UPDATE training_runs SET training_status=?, error_message=?, completed_at=? WHERE training_id=?",
            ("failed", error_message, _now(), training_id),
        )


def get_active_training_run():
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM training_runs WHERE is_active = 1 ORDER BY training_id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def get_training_history(limit=10):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_runs ORDER BY training_id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------ dashboard --
def save_dashboard_metrics(total_customers, at_risk_customers, predicted_churn_rate, potential_revenue_loss):
    # Defensive cast: numpy scalar types (numpy.float64/int64) can be
    # mis-stored as raw BLOB bytes by sqlite3's adapter -- always store
    # plain Python int/float.
    total_customers = int(total_customers)
    at_risk_customers = int(at_risk_customers)
    predicted_churn_rate = float(predicted_churn_rate)
    potential_revenue_loss = float(potential_revenue_loss)
    with _lock, get_conn() as conn:
        conn.execute(
            "INSERT INTO dashboard_metrics (id, total_customers, at_risk_customers, predicted_churn_rate, "
            "potential_revenue_loss, updated_at) VALUES (1,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET total_customers=excluded.total_customers, "
            "at_risk_customers=excluded.at_risk_customers, predicted_churn_rate=excluded.predicted_churn_rate, "
            "potential_revenue_loss=excluded.potential_revenue_loss, updated_at=excluded.updated_at",
            (total_customers, at_risk_customers, predicted_churn_rate, potential_revenue_loss, _now()),
        )


def get_dashboard_metrics():
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM dashboard_metrics WHERE id = 1").fetchone()
    return dict(row) if row else None


def has_any_data():
    return count_customers() > 0

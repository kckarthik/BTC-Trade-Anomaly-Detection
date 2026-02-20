"""
train_model.py
──────────────
V5: Supervised ML pipeline.

Flow:
  Coinbase REST → 60 days 1-min candles
  → engineer features (8 features)
  → create labels via z-score threshold (> 3.0 = anomaly, ~1%)
  → time-based 80/20 train/test split (no leakage)
  → handle class imbalance with class_weight='balanced'
  → train 3 models: RandomForest, XGBoost, LogisticRegression
  → tune decision threshold per model (maximise F1)
  → select best model by F1 on test set
  → evaluate: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix
  → log everything to MLflow
  → register best model in MLflow Model Registry
  → save model + scaler + threshold locally for spark_job

Data quality checks run before training — abort if data is bad.
"""

import json
import logging
import os
import time
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import psycopg2
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from dotenv import load_dotenv

from config import (
    FEATURE_COLS,
    ROLLING_WINDOW,
    ANOMALY_THRESHOLD,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_REGISTRY_NAME,
)

load_dotenv()

MODEL_PATH     = os.getenv("MODEL_PATH",     "./model/classifier.pkl")
SCALER_PATH    = os.getenv("SCALER_PATH",    "./model/scaler.pkl")
THRESHOLD_PATH = os.getenv("THRESHOLD_PATH", "./model/threshold.json")

POSTGRES_HOST     = os.getenv("POSTGRES_HOST",     "localhost")
POSTGRES_PORT     = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB       = os.getenv("POSTGRES_DB",       "btcdb")
POSTGRES_USER     = os.getenv("POSTGRES_USER",     "btcuser")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "btcpass")

# ── Logging ────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("logs/train_model.log", maxBytes=10*1024*1024, backupCount=5),
    ],
)
logger = logging.getLogger("train_model")

COINBASE_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
GRANULARITY  = 60
DAYS_HISTORY = 60


# ── Data Fetching ──────────────────────────────────────────────────

def fetch_coinbase_candles(start: datetime, end: datetime) -> list:
    candles = []
    current = start
    while current < end:
        batch_end = min(current + timedelta(hours=5), end)
        params = {
            "granularity": GRANULARITY,
            "start":       current.isoformat(),
            "end":         batch_end.isoformat(),
        }
        try:
            resp = requests.get(COINBASE_URL, params=params, timeout=10)
            resp.raise_for_status()
            batch = resp.json()
            if isinstance(batch, list) and len(batch) > 0:
                candles.extend(batch)
                logger.info(f"Fetched {len(batch)} candles {current.date()} → {batch_end.date()}")
            else:
                logger.warning(f"Empty response {current} → {batch_end}")
        except requests.RequestException as e:
            logger.error(f"API request failed: {e}. Retrying in 10s...")
            time.sleep(10)
            continue
        current = batch_end
        time.sleep(0.4)
    return candles


def build_dataframe(candles: list) -> pd.DataFrame:
    # Coinbase format: [timestamp, low, high, open, close, volume]
    df = pd.DataFrame(candles, columns=["timestamp", "low", "high", "open", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates(subset="timestamp")
    return df


# ── Data Quality Checks ────────────────────────────────────────────

def run_data_quality_checks(df: pd.DataFrame) -> None:
    """Abort training if data fails quality gates."""
    logger.info("Running data quality checks...")

    checks = {
        "min_rows":            (len(df) >= 50_000,            f"Need 50k rows, got {len(df)}"),
        "no_duplicate_ts":     (df["timestamp"].nunique() == len(df), "Duplicate timestamps found"),
        "price_range":         (df["close"].between(1_000, 500_000).all(), f"Price out of range: min={df['close'].min():.0f} max={df['close'].max():.0f}"),
        "no_null_close":       (df["close"].isnull().sum() == 0,      "Null values in close"),
        "no_zero_close":       ((df["close"] > 0).all(),              "Zero prices found"),
    }

    failed = [(name, msg) for name, (passed, msg) in checks.items() if not passed]

    if failed:
        for name, msg in failed:
            logger.error(f"Data quality FAILED [{name}]: {msg}")
        raise ValueError(f"Data quality checks failed: {[f[0] for f in failed]}")

    logger.info(f"All data quality checks passed. Rows: {len(df)}")


# ── Feature Engineering ────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features from candle data.
    MUST match what spark_job.py computes per candle.
    Two new features vs V4:
      hl_range       = high - low (intra-candle volatility)
      close_position = where close sits in candle range (0=low, 1=high)
    """
    df = df.copy()

    df["price_delta"]    = df["close"].diff()
    df["rolling_mean"]   = df["close"].rolling(window=ROLLING_WINDOW).mean()
    df["rolling_std"]    = df["close"].rolling(window=ROLLING_WINDOW).std()
    df["z_score"]        = (df["close"] - df["rolling_mean"]) / (df["rolling_std"] + 1e-9)
    df["volume_mean"]    = df["volume"].rolling(window=ROLLING_WINDOW).mean()
    df["volume_spike"]   = df["volume"] / (df["volume_mean"] + 1e-9)
    df["pct_return"]     = df["close"].pct_change()
    df["hl_range"]       = df["high"] - df["low"]
    df["close_position"] = (df["close"] - df["low"]) / (df["hl_range"] + 1e-9)

    df.dropna(inplace=True)
    return df


# ── Labelling ──────────────────────────────────────────────────────

def create_labels(df: pd.DataFrame) -> pd.Series:
    """
    Label = 1 if |z_score| > ANOMALY_THRESHOLD else 0.
    Threshold = 3.0 → ~1% anomalies.
    Labels created from z-score computed on training data only — no leakage.
    """
    labels = (df["z_score"].abs() > ANOMALY_THRESHOLD).astype(int)
    anomaly_rate = labels.mean() * 100
    logger.info(f"Labels created. Anomaly rate: {anomaly_rate:.2f}% ({labels.sum()} anomalies / {len(labels)} total)")
    if anomaly_rate < 0.1:
        raise ValueError(f"Anomaly rate {anomaly_rate:.2f}% too low — check threshold {ANOMALY_THRESHOLD}")
    if anomaly_rate > 10.0:
        raise ValueError(f"Anomaly rate {anomaly_rate:.2f}% too high — check threshold {ANOMALY_THRESHOLD}")
    return labels


# ── Threshold Tuning ──────────────────────────────────────────────

def tune_threshold(model, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    Find optimal decision threshold on validation set that maximises F1.
    Default 0.5 is wrong for imbalanced datasets.
    """
    probs = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, probs)

    f1_scores = []
    for p, r in zip(precisions[:-1], recalls[:-1]):
        f1 = 2 * p * r / (p + r + 1e-9)
        f1_scores.append(f1)

    best_idx       = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1        = f1_scores[best_idx]

    logger.info(f"Optimal threshold: {best_threshold:.4f} → F1={best_f1:.4f}")
    return best_threshold


# ── Model Training ─────────────────────────────────────────────────

def get_models() -> dict:
    """Two models to compare. LR dropped — poor performance on imbalanced data."""
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=100,      # reduced from 200 — halves memory
            max_depth=8,           # reduced from 10
            class_weight="balanced",
            random_state=42,
            n_jobs=1,              # single thread — prevents memory spike
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,      # reduced from 200
            max_depth=5,           # reduced from 6
            learning_rate=0.1,
            scale_pos_weight=99,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=1,              # single thread
        ),
    }


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, threshold: float) -> dict:
    """Full evaluation on test set using tuned threshold."""
    probs      = model.predict_proba(X_test)[:, 1]
    y_pred     = (probs >= threshold).astype(int)

    precision  = precision_score(y_test, y_pred, zero_division=0)
    recall     = recall_score(y_test, y_pred, zero_division=0)
    f1         = f1_score(y_test, y_pred, zero_division=0)
    roc_auc    = roc_auc_score(y_test, probs)
    pr_auc     = average_precision_score(y_test, probs)
    cm         = confusion_matrix(y_test, y_pred)

    return {
        "precision":  float(precision),
        "recall":     float(recall),
        "f1":         float(f1),
        "roc_auc":    float(roc_auc),
        "pr_auc":     float(pr_auc),
        "threshold":  float(threshold),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


# ── Postgres — save model run ──────────────────────────────────────

def save_model_run_to_postgres(metrics: dict, model_name: str, mlflow_run_id: str) -> None:
    """Persist eval metrics to model_runs table — Grafana reads from here."""
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
        )
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO model_runs
                (run_id, model_name, trained_at, f1, precision, recall,
                 roc_auc, pr_auc, threshold, tp, fp, tn, fn, promoted)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            mlflow_run_id,
            model_name,
            datetime.utcnow(),
            metrics["f1"],
            metrics["precision"],
            metrics["recall"],
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["threshold"],
            metrics["tp"],
            metrics["fp"],
            metrics["tn"],
            metrics["fn"],
            True,   # this run is promoted (best model)
        ))
        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"Model run saved to Postgres: F1={metrics['f1']:.4f}")
    except Exception as e:
        logger.error(f"Failed to save model run to Postgres: {e}")


# ── Main Training Pipeline ─────────────────────────────────────────

def wait_for_mlflow(uri: str, retries: int = 40, wait: int = 10) -> None:
    """Poll MLflow root URL until it returns 200."""
    for attempt in range(retries):
        try:
            resp = requests.get(uri, timeout=5)
            if resp.status_code == 200:
                logger.info("MLflow is ready")
                return
        except Exception:
            pass
        logger.warning(f"Waiting for MLflow ({attempt+1}/{retries})...")
        time.sleep(wait)
    raise RuntimeError(f"MLflow not reachable at {uri} after {retries} attempts")


def train():
    logger.info("=" * 60)
    logger.info("V5 BTC Anomaly Detection — Supervised Training Pipeline")
    logger.info("=" * 60)

    # Wait for MLflow to be ready before doing anything
    wait_for_mlflow(MLFLOW_TRACKING_URI)

    # 1. Fetch data
    end   = datetime.utcnow()
    start = end - timedelta(days=DAYS_HISTORY)
    logger.info(f"Fetching {DAYS_HISTORY} days: {start.date()} → {end.date()}")
    candles = fetch_coinbase_candles(start, end)
    if not candles:
        raise ValueError("No candles fetched. Check internet connection.")

    df = build_dataframe(candles)
    logger.info(f"Raw candles: {len(df)}")

    # 2. Data quality
    run_data_quality_checks(df)

    # 3. Feature engineering
    df = engineer_features(df)
    logger.info(f"After feature engineering: {len(df)} rows")

    # 4. Labels
    y = create_labels(df)
    X = df[FEATURE_COLS].values

    # 5. Time-based split — NO random shuffle (would cause data leakage)
    split_idx = int(len(X) * 0.8)
    val_idx   = int(len(X) * 0.9)   # 80% train, 10% val, 10% test

    X_train, y_train = X[:split_idx],  y.values[:split_idx]
    X_val,   y_val   = X[split_idx:val_idx], y.values[split_idx:val_idx]
    X_test,  y_test  = X[val_idx:],    y.values[val_idx:]

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    logger.info(f"Train anomaly rate: {y_train.mean()*100:.2f}%")
    logger.info(f"Test  anomaly rate: {y_test.mean()*100:.2f}%")

    # 6. Scale features
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # 7. MLflow setup
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    models      = get_models()
    best_model  = None
    best_f1     = -1
    best_name   = None
    best_metrics = None
    best_run_id  = None
    best_threshold = 0.5

    # 8. Train and evaluate all models
    for model_name, model in models.items():
        logger.info(f"\nTraining {model_name}...")

        with mlflow.start_run(run_name=model_name) as run:
            # Log params
            mlflow.log_params({
                "model":            model_name,
                "n_train":          len(X_train),
                "n_test":           len(X_test),
                "anomaly_threshold": ANOMALY_THRESHOLD,
                "rolling_window":   ROLLING_WINDOW,
                "features":         str(FEATURE_COLS),
                "train_start":      str(start.date()),
                "train_end":        str(end.date()),
            })

            # Train
            model.fit(X_train_s, y_train)

            # Tune threshold on validation set
            threshold = tune_threshold(model, X_val_s, y_val)

            # Evaluate on test set
            metrics = evaluate_model(model, X_test_s, y_test, threshold)

            # Log metrics
            mlflow.log_metrics({
                "precision":  metrics["precision"],
                "recall":     metrics["recall"],
                "f1":         metrics["f1"],
                "roc_auc":    metrics["roc_auc"],
                "pr_auc":     metrics["pr_auc"],
                "threshold":  metrics["threshold"],
                "tp":         metrics["tp"],
                "fp":         metrics["fp"],
                "tn":         metrics["tn"],
                "fn":         metrics["fn"],
            })

            # Log model
            mlflow.sklearn.log_model(model, artifact_path="model")

            logger.info(
                f"{model_name}: F1={metrics['f1']:.4f} "
                f"Precision={metrics['precision']:.4f} "
                f"Recall={metrics['recall']:.4f} "
                f"ROC-AUC={metrics['roc_auc']:.4f} "
                f"PR-AUC={metrics['pr_auc']:.4f}"
            )
            logger.info(
                f"Confusion matrix: TP={metrics['tp']} FP={metrics['fp']} "
                f"TN={metrics['tn']} FN={metrics['fn']}"
            )

            if metrics["f1"] > best_f1:
                best_f1        = metrics["f1"]
                best_model     = model
                best_name      = model_name
                best_metrics   = metrics
                best_run_id    = run.info.run_id
                best_threshold = threshold

    # 9. Register best model in MLflow Model Registry
    logger.info(f"\nBest model: {best_name} (F1={best_f1:.4f})")

    model_uri = f"runs:/{best_run_id}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=MODEL_REGISTRY_NAME)
    logger.info(f"Registered in MLflow Model Registry: {MODEL_REGISTRY_NAME} v{registered.version}")

    # Transition to Production
    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_REGISTRY_NAME,
        version=registered.version,
        stage="Production",
        archive_existing_versions=True,
    )
    logger.info(f"Model promoted to Production stage")

    # 10. Save locally for spark_job
    model_dir = os.path.dirname(MODEL_PATH) or "."
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler,     SCALER_PATH)

    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": best_threshold, "model": best_name}, f)

    logger.info(f"Model     → {MODEL_PATH}")
    logger.info(f"Scaler    → {SCALER_PATH}")
    logger.info(f"Threshold → {THRESHOLD_PATH} ({best_threshold:.4f})")

    # 11. Save run to Postgres for Grafana
    save_model_run_to_postgres(best_metrics, best_name, best_run_id)

    # 12. Final summary
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Best model : {best_name}")
    logger.info(f"  F1         : {best_f1:.4f}")
    logger.info(f"  Precision  : {best_metrics['precision']:.4f}")
    logger.info(f"  Recall     : {best_metrics['recall']:.4f}")
    logger.info(f"  ROC-AUC    : {best_metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC     : {best_metrics['pr_auc']:.4f}")
    logger.info(f"  Threshold  : {best_threshold:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    train()

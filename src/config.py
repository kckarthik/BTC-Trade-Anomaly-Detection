"""
config.py
─────────
Single source of truth for feature names, label config, MLflow settings.

Both train_model.py and spark_job.py import from here.
If features change, change them HERE only — nowhere else.
"""

# ── Features ───────────────────────────────────────────────────────
FEATURE_COLS = [
    "price_delta",
    "rolling_mean",
    "rolling_std",
    "z_score",
    "volume_spike",
    "pct_return",
    "hl_range",          # high - low range (new in V5)
    "close_position",    # where close sits within candle range (new in V5)
]

ROLLING_WINDOW = 20   # number of candles for rolling statistics

# ── Labelling ──────────────────────────────────────────────────────
# z_score threshold for creating anomaly labels
# > 3.0 → ~1% anomalies (strict — catches only real outliers)
ANOMALY_THRESHOLD = 3.0

# ── MLflow ────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI    = "http://mlflow:5000"
MLFLOW_EXPERIMENT_NAME = "btc-anomaly-detection"
MODEL_REGISTRY_NAME    = "btc-anomaly-classifier"

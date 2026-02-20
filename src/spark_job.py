"""
spark_job.py
────────────
V5: Reads BTC ticks from Kafka → aggregates into 1-min candles
→ scores with Production model from MLflow registry
→ writes one row per minute to Postgres.

Two new features vs V4:
  hl_range       = high - low (intra-candle volatility)
  close_position = where close sits within candle range

Model loaded from MLflow Model Registry (Production stage).
Decision threshold loaded from threshold.json (tuned during training).
"""

import json
import logging
import os
import time
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler

import joblib
import mlflow.pyfunc
import numpy as np
import psycopg2
from confluent_kafka import Consumer, KafkaError
from dotenv import load_dotenv

from config import FEATURE_COLS, ROLLING_WINDOW, MLFLOW_TRACKING_URI, MODEL_REGISTRY_NAME

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC             = os.getenv("KAFKA_TOPIC",             "btc-ticks")
POSTGRES_HOST           = os.getenv("POSTGRES_HOST",           "localhost")
POSTGRES_PORT           = int(os.getenv("POSTGRES_PORT",       "5432"))
POSTGRES_DB             = os.getenv("POSTGRES_DB",             "btcdb")
POSTGRES_USER           = os.getenv("POSTGRES_USER",           "btcuser")
POSTGRES_PASSWORD       = os.getenv("POSTGRES_PASSWORD",       "btcpass")
SCALER_PATH             = os.getenv("SCALER_PATH",             "./model/scaler.pkl")
THRESHOLD_PATH          = os.getenv("THRESHOLD_PATH",          "./model/threshold.json")

CANDLE_SECONDS    = 60
PG_RECONNECT_SECS = 1800

# ── Logging ────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("logs/spark_job.log", maxBytes=10*1024*1024, backupCount=5),
    ],
)
logger = logging.getLogger("spark_job")


# ── Postgres ───────────────────────────────────────────────────────

def get_pg_conn():
    return psycopg2.connect(
        host=POSTGRES_HOST, port=POSTGRES_PORT,
        dbname=POSTGRES_DB, user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def init_db(conn):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS btc_scored_candles (
            id             SERIAL PRIMARY KEY,
            candle_time    TIMESTAMP,
            open           DOUBLE PRECISION,
            high           DOUBLE PRECISION,
            low            DOUBLE PRECISION,
            close          DOUBLE PRECISION,
            volume         DOUBLE PRECISION,
            tick_count     INTEGER,
            price_delta    DOUBLE PRECISION,
            rolling_mean   DOUBLE PRECISION,
            rolling_std    DOUBLE PRECISION,
            z_score        DOUBLE PRECISION,
            volume_spike   DOUBLE PRECISION,
            pct_return     DOUBLE PRECISION,
            hl_range       DOUBLE PRECISION,
            close_position DOUBLE PRECISION,
            anomaly_score  DOUBLE PRECISION,
            is_anomaly     BOOLEAN,
            model_version  TEXT,
            ingested_at    TIMESTAMP DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_candle_time ON btc_scored_candles(candle_time);
    """)
    conn.commit()
    cur.close()
    logger.info("Postgres table 'btc_scored_candles' ready")


def insert_candle(conn, row: dict):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO btc_scored_candles
            (candle_time, open, high, low, close, volume, tick_count,
             price_delta, rolling_mean, rolling_std, z_score,
             volume_spike, pct_return, hl_range, close_position,
             anomaly_score, is_anomaly, model_version)
        VALUES
            (%(candle_time)s, %(open)s, %(high)s, %(low)s, %(close)s,
             %(volume)s, %(tick_count)s,
             %(price_delta)s, %(rolling_mean)s, %(rolling_std)s, %(z_score)s,
             %(volume_spike)s, %(pct_return)s, %(hl_range)s, %(close_position)s,
             %(anomaly_score)s, %(is_anomaly)s, %(model_version)s)
    """, row)
    conn.commit()
    cur.close()


# ── Model Loading ──────────────────────────────────────────────────

def load_model_and_threshold():
    """Load Production model from MLflow registry + tuned threshold."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"models:/{MODEL_REGISTRY_NAME}/Production"
    logger.info(f"Loading model from MLflow: {model_uri}")
    model = mlflow.pyfunc.load_model(model_uri)
    logger.info("MLflow model loaded successfully")

    with open(THRESHOLD_PATH) as f:
        threshold_data = json.load(f)
    threshold    = threshold_data["threshold"]
    model_name   = threshold_data["model"]
    model_version = f"{model_name}-production"
    logger.info(f"Threshold: {threshold:.4f} | Model: {model_name}")

    return model, threshold, model_version


# ── Candle Aggregator ──────────────────────────────────────────────

class CandleAggregator:
    def __init__(self, window_seconds: int = CANDLE_SECONDS):
        self.window_seconds = window_seconds
        self.reset()

    def reset(self):
        self.ticks        = []
        self.window_start = time.time()

    def add_tick(self, price: float, volume: float):
        if price <= 0 or volume < 0:
            return None
        self.ticks.append({"price": price, "volume": volume})
        if time.time() - self.window_start >= self.window_seconds:
            return self._close_candle()
        return None

    def window_expired(self) -> bool:
        return len(self.ticks) > 0 and time.time() - self.window_start >= self.window_seconds

    def _close_candle(self) -> dict:
        if not self.ticks:
            self.reset()
            return None

        prices  = [t["price"]  for t in self.ticks]
        volumes = [t["volume"] for t in self.ticks]
        high    = max(prices)
        low     = min(prices)
        close   = prices[-1]

        candle = {
            "candle_time":    datetime.utcfromtimestamp(self.window_start),
            "open":           prices[0],
            "high":           high,
            "low":            low,
            "close":          close,
            "volume":         sum(volumes),
            "tick_count":     len(self.ticks),
            # pre-compute candle-level features here
            "hl_range":       float(high - low),
            "close_position": float((close - low) / (high - low + 1e-9)),
        }

        logger.info(
            f"Candle closed | open={candle['open']:.2f} high={candle['high']:.2f} "
            f"low={candle['low']:.2f} close={candle['close']:.2f} "
            f"volume={candle['volume']:.4f} ticks={candle['tick_count']}"
        )
        self.reset()
        return candle


# ── Feature Window ─────────────────────────────────────────────────

class FeatureWindow:
    def __init__(self):
        self.closes  = deque(maxlen=ROLLING_WINDOW)
        self.volumes = deque(maxlen=ROLLING_WINDOW)

    def compute(self, candle: dict) -> dict:
        close  = candle["close"]
        volume = candle["volume"]

        old_close = self.closes[-1] if self.closes else None
        self.closes.append(close)
        self.volumes.append(volume)

        price_delta = close - old_close if old_close else 0.0
        pct_return  = price_delta / old_close if old_close else 0.0

        if len(self.closes) < 2:
            return {
                "price_delta":    price_delta,
                "rolling_mean":   close,
                "rolling_std":    0.0,
                "z_score":        0.0,
                "volume_spike":   1.0,
                "pct_return":     pct_return,
                "hl_range":       candle["hl_range"],
                "close_position": candle["close_position"],
            }

        arr_c = np.array(self.closes)
        arr_v = np.array(self.volumes)

        rolling_mean = float(np.mean(arr_c))
        rolling_std  = float(np.std(arr_c)) + 1e-9
        z_score      = (close - rolling_mean) / rolling_std
        vol_mean     = float(np.mean(arr_v)) + 1e-9
        volume_spike = volume / vol_mean

        return {
            "price_delta":    price_delta,
            "rolling_mean":   rolling_mean,
            "rolling_std":    rolling_std,
            "z_score":        z_score,
            "volume_spike":   volume_spike,
            "pct_return":     pct_return,
            "hl_range":       candle["hl_range"],
            "close_position": candle["close_position"],
        }


# ── Score One Candle ───────────────────────────────────────────────

def process_candle(candle, feature_window, model, scaler, threshold, model_version, pg_conn):
    features  = feature_window.compute(candle)
    X         = np.array([[features[f] for f in FEATURE_COLS]])
    X_scaled  = scaler.transform(X)

    # MLflow pyfunc returns a dataframe
    import pandas as pd
    probs      = model.predict(pd.DataFrame(X_scaled, columns=FEATURE_COLS))
    # If model returns probabilities use threshold, else direct prediction
    if hasattr(probs, 'iloc'):
        score = float(probs.iloc[0])
    else:
        score = float(probs[0])

    is_anomaly = bool(score >= threshold)

    row = {
        **candle,
        **features,
        "anomaly_score":  score,
        "is_anomaly":     is_anomaly,
        "model_version":  model_version,
    }

    try:
        insert_candle(pg_conn, row)
    except Exception as e:
        logger.error(f"Insert failed: {e}")
        logger.error(f"Row types: { {k: type(v).__name__ for k, v in row.items()} }")
        try:
            pg_conn = get_pg_conn()
            insert_candle(pg_conn, row)
            logger.info("Insert succeeded after reconnect")
        except Exception as e2:
            logger.error(f"Insert failed after reconnect: {e2}")
            raise

    return score, is_anomaly, pg_conn


# ── Main ───────────────────────────────────────────────────────────

def run():
    logger.info("Starting V5 stream processor (1-minute candle mode)...")

    # Wait for Postgres
    pg_conn = None
    for attempt in range(10):
        try:
            pg_conn = get_pg_conn()
            init_db(pg_conn)
            break
        except Exception as e:
            logger.warning(f"Postgres not ready ({attempt+1}/10): {e}")
            time.sleep(5)
    else:
        logger.error("Could not connect to Postgres. Exiting.")
        return

    # Load scaler
    scaler = None
    for attempt in range(12):
        try:
            scaler = joblib.load(SCALER_PATH)
            logger.info(f"Scaler loaded from {SCALER_PATH}")
            break
        except FileNotFoundError:
            logger.warning(f"Scaler not found ({attempt+1}/12), waiting...")
            time.sleep(10)
    else:
        logger.error("Scaler not found. Exiting.")
        return

    # Load model from MLflow
    model, threshold, model_version = None, 0.5, "unknown"
    for attempt in range(12):
        try:
            model, threshold, model_version = load_model_and_threshold()
            break
        except Exception as e:
            logger.warning(f"Model not ready ({attempt+1}/12): {e}")
            time.sleep(10)
    else:
        logger.error("Model could not be loaded from MLflow. Exiting.")
        return

    consumer = Consumer({
        "bootstrap.servers":  KAFKA_BOOTSTRAP_SERVERS,
        "group.id":           "btc-scorer",
        "auto.offset.reset":  "earliest",
        "enable.auto.commit": True,
    })
    consumer.subscribe([KAFKA_TOPIC])
    logger.info(f"Subscribed to Kafka: {KAFKA_TOPIC}")

    aggregator        = CandleAggregator(window_seconds=CANDLE_SECONDS)
    feature_window    = FeatureWindow()
    candles_processed = 0
    anomalies         = 0
    pg_last_connected = time.time()

    try:
        while True:
            if time.time() - pg_last_connected > PG_RECONNECT_SECS:
                try:
                    pg_conn.close()
                    pg_conn = get_pg_conn()
                    pg_last_connected = time.time()
                    logger.info("Postgres connection refreshed")
                except Exception as e:
                    logger.error(f"Postgres reconnect failed: {e}")

            if aggregator.window_expired():
                candle = aggregator._close_candle()
                if candle:
                    try:
                        score, is_anomaly, pg_conn = process_candle(
                            candle, feature_window, model, scaler, threshold, model_version, pg_conn
                        )
                        candles_processed += 1
                        if is_anomaly:
                            anomalies += 1
                        logger.info(
                            f"Candle #{candles_processed} (timeout) | "
                            f"close=${candle['close']:.2f} | "
                            f"score={score:.4f} | anomaly={is_anomaly} | total={anomalies}"
                        )
                    except Exception as e:
                        logger.error(f"Failed to process timeout candle: {e}")
                continue

            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error(f"Kafka error: {msg.error()}")
                continue

            try:
                tick = json.loads(msg.value().decode("utf-8"))
            except json.JSONDecodeError as e:
                logger.error(f"Bad JSON: {e}")
                continue

            price  = float(tick.get("price", 0.0))
            volume = float(tick.get("size",  0.0))
            candle = aggregator.add_tick(price, volume)

            if candle is None:
                continue

            try:
                score, is_anomaly, pg_conn = process_candle(
                    candle, feature_window, model, scaler, threshold, model_version, pg_conn
                )
                candles_processed += 1
                if is_anomaly:
                    anomalies += 1
                logger.info(
                    f"Candle #{candles_processed} | "
                    f"close=${candle['close']:.2f} | ticks={candle['tick_count']} | "
                    f"score={score:.4f} | anomaly={is_anomaly} | total={anomalies}"
                )
            except Exception as e:
                logger.error(f"Failed to process candle: {e}")

    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        consumer.close()
        if pg_conn:
            pg_conn.close()
        logger.info(f"Stopped. Candles={candles_processed} Anomalies={anomalies}")


if __name__ == "__main__":
    run()

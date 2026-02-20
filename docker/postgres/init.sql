-- init.sql — V5
-- Creates 3 databases:
--   btcdb     → BTC pipeline data
--   airflowdb → Airflow internal tables
--   mlflowdb  → MLflow experiment tracking

CREATE DATABASE airflowdb;
GRANT ALL PRIVILEGES ON DATABASE airflowdb TO btcuser;

CREATE DATABASE mlflowdb;
GRANT ALL PRIVILEGES ON DATABASE mlflowdb TO btcuser;

-- BTC scored candles (V5 adds hl_range, close_position, model_version)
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

-- Model runs — Grafana reads eval metrics from here
CREATE TABLE IF NOT EXISTS model_runs (
    id          SERIAL PRIMARY KEY,
    run_id      TEXT,
    model_name  TEXT,
    trained_at  TIMESTAMP,
    f1          DOUBLE PRECISION,
    precision   DOUBLE PRECISION,
    recall      DOUBLE PRECISION,
    roc_auc     DOUBLE PRECISION,
    pr_auc      DOUBLE PRECISION,
    threshold   DOUBLE PRECISION,
    tp          INTEGER,
    fp          INTEGER,
    tn          INTEGER,
    fn          INTEGER,
    promoted    BOOLEAN DEFAULT FALSE
);

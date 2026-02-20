# BTC Anomaly Detection Pipeline

A production-style streaming pipeline that detects anomalies in live Bitcoin trades.

## What This Does
1. Connects to Coinbase WebSocket — free, no API key needed
2. Every BTC-USD trade → published to Kafka
3. Stream processor reads Kafka → engineers features → scores with Isolation Forest ML model
4. Scored ticks written to Postgres
5. Grafana dashboard shows live prices + anomaly flags

---

## Quick Start

```bash
# 1. Clone / copy this folder
# 2. Make sure Docker Desktop is running
# 3. Run:
./start.sh
```

That's it. Everything boots automatically.

---

## What Runs Where

| Component | Where it runs | Why |
|---|---|---|
| Kafka + Zookeeper | Docker | Infrastructure |
| Postgres | Docker | Persistent storage |
| Grafana | Docker | Dashboard |
| Airflow | Docker | Orchestration |
| producer.py | Your machine (local Python) | Streams Coinbase data into Kafka |
| spark_job.py | Your machine (local Python) | Reads Kafka, scores, writes to Postgres |
| train_model.py | Your machine (run once) | Trains + saves the ML model |

---

## URLs After Starting

| Service | URL | Login |
|---|---|---|
| Grafana | http://localhost:3000 | admin / admin |
| Airflow | http://localhost:8080 | admin / admin |
| Postgres | localhost:5432 | btcuser / btcpass / btcdb |

---

## File-by-File Explanation

### `docker-compose.yml`
Defines all Docker services. RAM is capped per service to be safe on 8GB machines.
- Zookeeper: 256MB — Kafka needs this to manage brokers
- Kafka: 512MB — the message queue
- Postgres: 256MB — durable storage, uses alpine (lightweight) image
- Grafana: 256MB — dashboards
- Airflow: 800MB — orchestration + scheduling

### `.env`
All configuration in one place. No hardcoded values anywhere in code.
Change ports, passwords, topic names here — nothing else needs to change.

### `producer.py`
Connects to `wss://ws-feed.exchange.coinbase.com` (public, free).
Subscribes to BTC-USD `matches` channel — fires on every completed trade.
Each trade → JSON message → Kafka topic `btc-ticks`.
Has automatic reconnection logic if WebSocket drops.

### `train_model.py`
Downloads 60 days of hourly BTC data from Yahoo Finance (free).
Engineers 6 features: price_delta, rolling_mean, rolling_std, z_score, volume_spike, pct_return.
Trains an Isolation Forest — unsupervised ML, no labels needed.
Saves model + scaler to `./model/`.
Run this once manually. Airflow re-runs it every Sunday at 2am.

### `spark_job.py`
Reads from Kafka topic `btc-ticks` continuously.
Maintains an in-memory sliding window (last 20 ticks) to compute features.
Loads saved model, scores each tick.
Writes result to Postgres `btc_scored_ticks` table.
Logs every tick with price, z-score, anomaly score.

### `airflow/dags/btc_pipeline_dag.py`
Two DAGs:
1. `btc_anomaly_pipeline` (daily): health checks, ensures scripts are running, logs 24h summary
2. `btc_weekly_retrain` (every Sunday 2am): stops scorer → retrains model → restarts scorer

### `grafana/dashboards/btc_anomaly.json`
Pre-built dashboard with 7 panels:
- Live BTC price with anomaly points highlighted red
- Total ticks and anomaly count (last hour)
- Z-score over time
- Anomaly score over time
- Volume spike over time
- Table of recent anomalies

---

## Watching Logs in Real Time

```bash
# See every tick as it's published
tail -f logs/producer.log

# See every tick as it's scored
tail -f logs/spark_job.log

# See model training progress
tail -f logs/train_model.log
```

---

## Stopping

```bash
./stop.sh
```

Your data stays in Postgres (Docker volume is persistent). Restart anytime with `./start.sh`.

---

## What "Anomaly" Means Here

Isolation Forest learns what normal BTC trading looks like from 60 days of history.
An anomaly is a trade where:
- Price moved unusually far from the rolling mean (high z-score)
- Volume spiked relative to recent average
- Price delta was unusually large

These often correlate with: flash crashes, whale trades, exchange outages, news events.

---

## RAM Usage (approximate)

| Service | ~RAM |
|---|---|
| Zookeeper | ~150MB |
| Kafka | ~400MB |
| Postgres | ~100MB |
| Grafana | ~150MB |
| Airflow | ~700MB |
| producer.py | ~50MB |
| spark_job.py | ~100MB |
| **Total** | **~1.7GB** |

Safe on 8GB — leaves ~6GB for your OS, browser, etc.

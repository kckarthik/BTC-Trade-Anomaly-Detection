# 🔍 BTC Trade Anomaly Detection

> **A production-grade, real-time streaming pipeline that detects anomalous Bitcoin trading activity using Apache Kafka, Isolation Forest ML, and live Grafana dashboards.**

---

## 📌 Overview

This project ingests live BTC-USD trade data from the Coinbase WebSocket feed, streams it through Kafka, scores each tick with a trained Isolation Forest model, and surfaces anomalies (flash crashes, whale trades, news-driven spikes) in a pre-built Grafana dashboard — all running locally via Docker.

```
Coinbase WebSocket
       │
       ▼
  producer.py  ──►  Kafka (btc-ticks)  ──►  spark_job.py  ──►  Postgres
                                                  │
                                            Isolation Forest
                                                  │
                                             Grafana Dashboard
                                           (live prices + anomalies)
```

---

## ✨ Key Features

- **Real-time ingestion** from Coinbase public WebSocket — no API key required
- **Kafka-backed streaming** with automatic producer reconnection
- **Unsupervised ML** via Isolation Forest — no labeled data needed
- **6 engineered features**: price delta, rolling mean/std, z-score, volume spike, pct return
- **Auto-retraining** every Sunday via Apache Airflow DAG
- **Grafana dashboard** with 7 live panels: price, anomaly flags, z-scores, volume spikes
- **Fully Dockerized** infrastructure — one command to start everything
- **Lightweight** — total ~1.7 GB RAM, safe on 8 GB machines

---

## 🏗️ Architecture

| Component | Where It Runs | Role |
|---|---|---|
| **Coinbase WebSocket** | External | Live BTC-USD trade feed |
| **producer.py** | Local Python | Publishes trades → Kafka |
| **Kafka + Zookeeper** | Docker | Message queue backbone |
| **spark_job.py** | Local Python | Feature engineering + ML scoring |
| **Isolation Forest model** | `./model/` | Anomaly scoring |
| **Postgres** | Docker | Persists scored ticks |
| **Grafana** | Docker | Real-time dashboard |
| **Airflow** | Docker | Orchestration + weekly retrain |

---

## 📂 Project Structure

```
BTC-Trade-Anomaly-Detection/
├── dags/                          # Airflow DAG definitions
│   └── btc_pipeline_dag.py        # Daily health check + weekly retrain DAGs
├── docker/                        # Custom Dockerfiles (if any)
├── grafana/
│   └── dashboards/
│       └── btc_anomaly.json       # Pre-built Grafana dashboard (7 panels)
├── logs/                          # Runtime logs for each component
├── model/                         # Saved Isolation Forest model + scaler
├── scripts/                       # start.sh, stop.sh, helper scripts
├── src/
│   ├── producer.py                # Coinbase WebSocket → Kafka
│   ├── spark_job.py               # Kafka → feature engineering → Postgres
│   └── train_model.py             # Model training on historical data
├── tests/                         # Unit & integration tests
├── .env                           # Centralized configuration (ports, credentials)
├── docker-compose.yml             # All Docker services defined here
└── requirements.txt               # Python dependencies
```

---

## 🚀 Quick Start

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (running)
- Python 3.8+ with `pip`
- ~2 GB free RAM

### 1. Clone the repository

```bash
git clone https://github.com/kckarthik/BTC-Trade-Anomaly-Detection.git
cd BTC-Trade-Anomaly-Detection
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model (one-time)

Downloads 60 days of hourly BTC data from Yahoo Finance and trains the Isolation Forest:

```bash
python src/train_model.py
```

### 4. Start everything

```bash
./scripts/start.sh
```

This boots all Docker services and launches the producer and scorer automatically.

### 5. Open your dashboard

| Service | URL | Credentials |
|---|---|---|
| **Grafana** | http://localhost:3000 | `admin` / `admin` |
| **Airflow** | http://localhost:8080 | `admin` / `admin` |
| **Postgres** | `localhost:5432` | `btcuser` / `btcpass` / `btcdb` |

---

## 🧠 How Anomaly Detection Works

The model is trained on **60 days of hourly BTC-USD data** from Yahoo Finance. For each incoming trade tick, six features are computed in a sliding window of the last 20 ticks:

| Feature | Description |
|---|---|
| `price_delta` | Absolute change in price from the previous tick |
| `rolling_mean` | Mean price over the last 20 ticks |
| `rolling_std` | Standard deviation over the last 20 ticks |
| `z_score` | How many standard deviations the current price is from the rolling mean |
| `volume_spike` | Current volume relative to the 20-tick rolling average |
| `pct_return` | Percentage price change tick-over-tick |

**Isolation Forest** is an unsupervised algorithm that isolates anomalies by randomly partitioning feature space. Points that are isolated quickly (shorter average path length in random trees) are scored as anomalies. No labeled training data is required.

Anomalies typically correspond to:
- ⚡ Flash crashes or sudden price recoveries
- 🐋 Whale trades with outsized volume
- 📰 News-driven volatility events
- 🔧 Exchange outages or feed irregularities

---

## 📊 Grafana Dashboard Panels

The pre-built dashboard (`grafana/dashboards/btc_anomaly.json`) includes:

1. **Live BTC Price** — time series with anomaly points highlighted in red
2. **Total Ticks (Last Hour)** — stat panel
3. **Anomaly Count (Last Hour)** — stat panel with alert coloring
4. **Z-Score Over Time** — tracks how far price deviates from rolling mean
5. **Anomaly Score Over Time** — raw Isolation Forest output
6. **Volume Spike Over Time** — relative volume index
7. **Recent Anomalies Table** — scrollable log of flagged events

---

## ⚙️ Configuration

All settings live in `.env` — no hardcoded values anywhere in the codebase:

```env
# Kafka
KAFKA_BROKER=localhost:9092
KAFKA_TOPIC=btc-ticks

# Postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=btcdb
POSTGRES_USER=btcuser
POSTGRES_PASSWORD=btcpass

# Grafana
GRAFANA_PORT=3000

# Airflow
AIRFLOW_PORT=8080
```

Change any value here and the rest of the system adapts automatically.

---

## 📋 Airflow DAGs

Two DAGs are defined in `dags/btc_pipeline_dag.py`:

**`btc_anomaly_pipeline`** (runs daily):
- Health checks on Kafka, Postgres, and the producer/scorer processes
- Logs a 24-hour summary of tick count and anomaly rate

**`btc_weekly_retrain`** (runs every Sunday at 2:00 AM):
- Stops the live scorer gracefully
- Fetches fresh historical data and retrains the Isolation Forest
- Saves new model artifacts to `./model/`
- Restarts the scorer with the updated model

---

## 📈 Resource Usage

| Service | Approx. RAM |
|---|---|
| Zookeeper | ~150 MB |
| Kafka | ~400 MB |
| Postgres | ~100 MB |
| Grafana | ~150 MB |
| Airflow | ~700 MB |
| producer.py | ~50 MB |
| spark_job.py | ~100 MB |
| **Total** | **~1.7 GB** |

Comfortably runs on an 8 GB machine, leaving ~6 GB for your OS and browser.

---

## 🔍 Monitoring Logs in Real Time

```bash
# Every tick published to Kafka
tail -f logs/producer.log

# Every tick scored by the ML model
tail -f logs/spark_job.log

# Model training progress
tail -f logs/train_model.log
```

---

## 🛑 Stopping the Pipeline

```bash
./scripts/stop.sh
```

Your scored data persists in Postgres (Docker volume is not deleted). Restart anytime with `./scripts/start.sh`.

---

## 🧪 Running Tests

```bash
pytest tests/
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-231F20?style=flat&logo=apachekafka&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat&logo=postgresql&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=flat&logo=grafana&logoColor=white)
![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE?style=flat&logo=apacheairflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)

- **Data source**: Coinbase Advanced Trade WebSocket (public, free)
- **Message queue**: Apache Kafka + Zookeeper
- **ML model**: Isolation Forest (`scikit-learn`)
- **Historical data**: Yahoo Finance via `yfinance`
- **Storage**: PostgreSQL
- **Dashboards**: Grafana
- **Orchestration**: Apache Airflow
- **Infrastructure**: Docker + Docker Compose

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is open source. See the repository for license details.

---

<div align="center">
  <sub>Built with ❤️ for real-time ML and crypto data engineering.</sub>
</div>

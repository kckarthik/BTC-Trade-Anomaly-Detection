"""
producer.py
───────────
Connects to Coinbase public WebSocket → publishes every BTC-USD
trade to Kafka topic 'btc-ticks'. Runs forever.

Legal: Public market data feed, free, no account needed.
       Single connection, exponential backoff — respectful usage.
       Personal/research use only, not for reselling data.
"""

import json
import logging
import os
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler

import websocket
from confluent_kafka import Producer
from dotenv import load_dotenv

load_dotenv()

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC             = os.getenv("KAFKA_TOPIC", "btc-ticks")

# ── Logging with rotation ──────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler(
            "logs/producer.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5
        ),
    ],
)
logger = logging.getLogger("producer")

# ── Kafka Producer ─────────────────────────────────────────────────
producer = Producer({
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
    "client.id":         "btc-producer",
    "retries":           3,
    "retry.backoff.ms":  1000,
})


def delivery_report(err, msg):
    if err is not None:
        logger.error(f"Delivery FAILED: {err}")
    else:
        logger.debug(f"Delivered → {msg.topic()} [{msg.partition()}] offset {msg.offset()}")


def on_message(ws, message):
    try:
        data = json.loads(message)

        if data.get("type") != "match":
            return

        tick = {
            "trade_id":  data.get("trade_id"),
            "price":     float(data.get("price", 0)),
            "size":      float(data.get("size", 0)),
            "side":      data.get("side"),
            "timestamp": datetime.utcnow().isoformat(),
        }

        producer.produce(
            topic=KAFKA_TOPIC,
            key=str(tick["trade_id"]),
            value=json.dumps(tick),
            callback=delivery_report,
        )
        producer.poll(0)

        logger.info(f"Tick | price=${tick['price']:.2f} | size={tick['size']} | side={tick['side']}")

    except Exception as e:
        logger.error(f"Error processing message: {e}", exc_info=True)


def on_error(ws, error):
    logger.error(f"WebSocket error: {error}")


def on_close(ws, close_status_code, close_msg):
    logger.warning(f"WebSocket closed: {close_status_code} - {close_msg}")


def on_open(ws):
    logger.info("Connected to Coinbase. Subscribing to BTC-USD matches...")
    ws.send(json.dumps({
        "type":        "subscribe",
        "product_ids": ["BTC-USD"],
        "channels":    ["matches"],
    }))
    logger.info("Subscribed. Waiting for trades...")


def run_producer():
    """
    Exponential backoff on reconnect: 5s → 10s → 20s → 40s → max 60s.
    Never hammers Coinbase on repeated failures.
    """
    logger.info(f"Starting producer | Kafka: {KAFKA_BOOTSTRAP_SERVERS} | Topic: {KAFKA_TOPIC}")

    wait_seconds = 5
    max_wait     = 60
    attempt      = 0

    while True:
        try:
            attempt += 1
            logger.info(f"Connection attempt #{attempt}")

            ws = websocket.WebSocketApp(
                "wss://ws-feed.exchange.coinbase.com",
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            ws.run_forever(ping_interval=30, ping_timeout=10)

            # Clean disconnect — reset backoff
            wait_seconds = 5
            attempt      = 0

        except Exception as e:
            logger.error(f"Producer crashed: {e}", exc_info=True)

        logger.warning(f"Reconnecting in {wait_seconds}s...")
        time.sleep(wait_seconds)
        wait_seconds = min(wait_seconds * 2, max_wait)


if __name__ == "__main__":
    run_producer()

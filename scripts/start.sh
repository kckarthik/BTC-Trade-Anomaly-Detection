#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# scripts/start.sh — One command boots entire pipeline
# Run from project root: ./scripts/start.sh
# ─────────────────────────────────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   BTC Anomaly Detection Pipeline         ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Must run from project root
cd "$(dirname "$0")/.."

mkdir -p logs model

echo "Starting all containers (2-3 mins on first run)..."
docker compose up --build -d

echo ""
echo "Waiting for services to be ready..."
sleep 15

echo ""
echo "✅ Pipeline is running!"
echo ""
echo "  📊 Grafana  → http://localhost:3000  (admin/admin)"
echo "  🌀 Airflow  → http://localhost:8080  (admin/admin)"
echo "  🐘 Postgres → localhost:5432"
echo ""
echo "  Watch live logs:"
echo "    docker compose logs -f producer"
echo "    docker compose logs -f stream-processor"
echo "    docker compose logs -f model-trainer"
echo ""
echo "  Check container health:"
echo "    docker compose ps"
echo ""
echo "  Stop everything:"
echo "    ./scripts/stop.sh"
echo ""

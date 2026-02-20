#!/bin/bash
cd "$(dirname "$0")/.."
echo "Stopping BTC Anomaly Pipeline..."
docker compose down
echo "✅ Stopped. Data is safe in Docker volumes."
echo "   Restart with: ./scripts/start.sh"

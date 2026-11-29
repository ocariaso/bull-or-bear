#!/usr/bin/env bash
# Starts the app in Docker with live reload at http://localhost:5180.
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose up -d --build web
for _ in $(seq 1 60); do
  curl -s -o /dev/null http://localhost:5180 && break
  sleep 1
done
echo "Bull or Bear is running at http://localhost:5180"
echo "Logs: docker compose logs -f web · Stop: ./scripts/stop.sh"

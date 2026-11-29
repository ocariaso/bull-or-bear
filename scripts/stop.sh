#!/usr/bin/env bash
# Stops every Bull or Bear container.
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose down

#!/usr/bin/env bash
# Builds the production site into web/dist (runs the parity tests first).
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose run --rm --build web npm run build </dev/null

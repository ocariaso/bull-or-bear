#!/usr/bin/env bash
# Runs training tests, then type-checks the app and runs browser/Python parity tests.
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose run --rm --build training python -m unittest discover -s . -p 'test_*.py'
docker compose run --rm --build web sh -c "npx tsc && npx vitest run"

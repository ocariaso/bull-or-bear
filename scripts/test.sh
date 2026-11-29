#!/usr/bin/env bash
# Type-checks the app and runs the browser/Python parity tests.
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose run --rm --build web sh -c "npx tsc && npx vitest run"

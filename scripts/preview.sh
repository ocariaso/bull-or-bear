#!/usr/bin/env bash
# Builds the production site and serves it at http://localhost:4173, like the live site.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Serving the production build at http://localhost:4173 (Ctrl+C to stop)"
docker compose run --rm --build -p 4173:4173 web sh -c "npm run build && npx vite preview --host 0.0.0.0 --port 4173 --strictPort"

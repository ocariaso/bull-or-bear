#!/usr/bin/env bash
# Downloads new candles, then retrains, gates and exports each time frame like the nightly job.
# Usage: ./scripts/train.sh            (all time frames)
#        ./scripts/train.sh 30m 4h     (only these)
set -euo pipefail
cd "$(dirname "$0")/.."

intervals=("${@:-30m 1h 4h}")
read -ra intervals <<< "${intervals[*]}"
export UID GID="$(id -g)"
mkdir -p data

# 1h is always downloaded because 30m and 4h also learn from 1h candles.
for iv in $(printf '%s\n' 1h "${intervals[@]}" | sort -u); do
  docker compose run --rm --build training python download.py --interval "$iv"
done

failed=()
for iv in "${intervals[@]}"; do
  docker compose run --rm training python train.py --interval "$iv" --gate --export || failed+=("$iv")
done

./scripts/test.sh
if ((${#failed[@]})); then
  echo "Held back (failed the gate, model files unchanged): ${failed[*]}"
  exit 1
fi
echo "All models passed and were exported: ${intervals[*]}"

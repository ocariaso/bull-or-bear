#!/usr/bin/env bash
# Tests and builds development, then fast-forwards master (the live site) to it.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Commit or stash your changes first." >&2
  exit 1
fi
if [[ "$(git branch --show-current)" != "development" ]]; then
  echo "Switch to the development branch first." >&2
  exit 1
fi

git fetch origin
git pull --ff-only origin development
if ! git merge-base --is-ancestor origin/master development; then
  echo "master has commits that development doesn't; merge master into development first." >&2
  exit 1
fi

./scripts/build.sh
echo
git log --oneline origin/master..development
read -rp "Push these commits to master (the live site)? Type yes: " answer
[[ "$answer" == "yes" ]] || { echo "Cancelled."; exit 1; }

git push origin development
git checkout master
git pull --ff-only origin master
git merge --ff-only development
git push origin master
git checkout development
echo "Released: $(git log --oneline -1 master)"

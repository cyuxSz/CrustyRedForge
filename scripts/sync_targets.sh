#!/usr/bin/env bash
set -euo pipefail

# Generic helper to shallow-clone target repositories into ./targets_workspace
# Pass owner/repo arguments: ./scripts/sync_targets.sh owner/repo1 owner/repo2

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <owner/repo> [owner/repo ...]"
  exit 1
fi

mkdir -p targets_workspace
for repo in "$@"; do
  name="$(basename "$repo")"
  if [ -d "targets_workspace/$name" ]; then
    echo "Updating $repo..."
    git -C "targets_workspace/$name" pull --ff-only
  else
    echo "Cloning $repo (depth 1)..."
    git clone --depth 1 "https://github.com/$repo.git" "targets_workspace/$name"
  fi
done

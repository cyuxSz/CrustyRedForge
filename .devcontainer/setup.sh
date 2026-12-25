#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    clang lld time linux-tools-common curl ca-certificates sqlite3 pkg-config \
    libxkbcommon-dev libwayland-dev libgl1-mesa-dev

if ! command -v blood >/dev/null 2>&1; then
    curl -fsSLO https://github.com/anomalyco/blood/raw/v0.0.22/tools/install/install.sh
    sh install.sh --version 0.0.22
    rm -f install.sh
fi

if ! command -v forge >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
fi

grep -q '.blood/bin' ~/.bashrc || echo 'export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$PATH"

echo "=== Toolchain Verification ==="
blood --version || true
forge --forge-version || true
cargo --version || true

#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    clang gcc g++ lld time bubblewrap linux-tools-common curl ca-certificates xz-utils sqlite3 pkg-config \
    libxkbcommon-dev libwayland-dev libgl1-mesa-dev

(cd "$(dirname "$0")/.." && cargo run --locked -q -p redforge-cli --no-default-features -- setup blood forge zig --yes)

grep -q '.blood/bin' ~/.bashrc || echo 'export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$HOME/.local/bin:$PATH"

echo "=== Toolchain Verification ==="
blood --version || true
forge --forge-version || true
zig version || true
clang --version | head -n 1 || true
cargo --version || true

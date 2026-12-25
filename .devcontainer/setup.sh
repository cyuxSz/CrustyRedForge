#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    clang gcc g++ lld time bubblewrap linux-tools-common curl ca-certificates xz-utils sqlite3 pkg-config \
    libxkbcommon-dev libwayland-dev libgl1-mesa-dev

if ! command -v blood >/dev/null 2>&1 || ! blood --version 2>/dev/null | grep -q "0.0.23"; then
    curl -fsSLO https://github.com/anomalyco/blood/raw/v0.0.23/tools/install/install.sh
    sh install.sh --version 0.0.23
    rm -f install.sh
fi

if ! command -v forge >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
fi

if ! command -v zig >/dev/null 2>&1; then
    mkdir -p "$HOME/.local/bin"
    curl -fsSL https://ziglang.org/download/0.14.0/zig-linux-x86_64-0.14.0.tar.xz -o /tmp/zig.tar.xz
    tar -xf /tmp/zig.tar.xz -C "$HOME/.local"
    rm -f /tmp/zig.tar.xz
    ln -sf "$HOME/.local/zig-linux-x86_64-0.14.0/zig" "$HOME/.local/bin/zig"
fi

grep -q '.blood/bin' ~/.bashrc || echo 'export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.blood/bin:$HOME/.forge/bin:$HOME/.local/bin:$PATH"

echo "=== Toolchain Verification ==="
blood --version || true
forge --forge-version || true
zig version || true
clang --version | head -n 1 || true
cargo --version || true

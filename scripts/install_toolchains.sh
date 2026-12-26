#!/usr/bin/env bash
# Installs the pinned Blood, Forge and Zig toolchains under $HOME (Linux x86_64).
#
# Every download is checked against a SHA-256 written here before anything runs or is unpacked.
# The Blood and Forge installers then check their own release archives against SHA256SUMS.txt.
# To move to a new version, change the version and its digest together.
set -euo pipefail

BLOOD_VERSION=0.0.23
BLOOD_INSTALLER_SHA256=efcfc001edd1fe2ca77705a0efbed7b780ce7efc7516ed6d64ec13699e1c6fc3
FORGE_VERSION=v0.2.4
FORGE_COMMIT=8df6d5b6ec4eaeced5cf2ca24384caf62c3503e9
FORGE_INSTALLER_SHA256=ef28e83b0b54f4e4cd25bfa7afcfd5cd467fcfacb138a48d656b75f75a01a07c
ZIG_VERSION=0.14.0
ZIG_ARCHIVE_SHA256=473ec26806133cf4d1918caf1a410f8403a13d979726a9045b421b685031a982

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# fetch URL SHA256 FILE: downloads to $work/FILE, or fails without leaving it there.
fetch() {
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 "$1" -o "$work/$3.part"
    echo "$2  $work/$3.part" | sha256sum --check --quiet
    mv -- "$work/$3.part" "$work/$3"
}

if ! "$HOME/.blood/bin/blood" --version 2>/dev/null | grep -qF "$BLOOD_VERSION"; then
    fetch "https://raw.githubusercontent.com/anomalyco/blood/v$BLOOD_VERSION/tools/install/install.sh" \
        "$BLOOD_INSTALLER_SHA256" blood-install.sh
    sh "$work/blood-install.sh" --version "$BLOOD_VERSION"
fi

if ! "$HOME/.forge/bin/forge" --forge-version 2>/dev/null | grep -qF "$FORGE_VERSION"; then
    fetch "https://raw.githubusercontent.com/0xtlt/forge/$FORGE_COMMIT/install.sh" \
        "$FORGE_INSTALLER_SHA256" forge-install.sh
    sh "$work/forge-install.sh" --version "$FORGE_VERSION"
fi

zig_dir="$HOME/.local/zig-linux-x86_64-$ZIG_VERSION"
if [ ! -x "$zig_dir/zig" ]; then
    fetch "https://ziglang.org/download/$ZIG_VERSION/zig-linux-x86_64-$ZIG_VERSION.tar.xz" \
        "$ZIG_ARCHIVE_SHA256" zig.tar.xz
    mkdir -p "$HOME/.local"
    tar -xf "$work/zig.tar.xz" -C "$HOME/.local"
fi
mkdir -p "$HOME/.local/bin"
ln -sf "$zig_dir/zig" "$HOME/.local/bin/zig"

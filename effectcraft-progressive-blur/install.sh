#!/usr/bin/env bash
set -euo pipefail

# Build and install the Progressive Blur EffectCraft WASM plugin.
# Installs to: ~/.config/effectcraft/Plug-ins/progressive_blur.wasm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Building progressive_blur.wasm (wasm32-unknown-unknown, release)..."
cargo build --release --target wasm32-unknown-unknown

WASM="target/wasm32-unknown-unknown/release/progressive_blur.wasm"
DEST_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/effectcraft/Plug-ins"
mkdir -p "$DEST_DIR"

cp -f "$WASM" "$DEST_DIR/progressive_blur.wasm"
echo "Installed -> $DEST_DIR/progressive_blur.wasm"
echo "Restart EffectCraft (or it will load on next start)."

#!/usr/bin/env bash
# Leave the tailnet and stop this project's tailscaled (does not touch the Docker container).
DIR="$(cd "$(dirname "$0")" && pwd)"
TS_BIN="${TS_BIN:-/home/minghui/tansang/tools/tailscale}"
SOCK="$DIR/run/tailscaled.sock"; PIDF="$DIR/run/tailscaled.pid"
"$TS_BIN/tailscale" --socket="$SOCK" logout 2>/dev/null || true
[ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null || true
rm -f "$SOCK" "$PIDF"; echo "stopped"

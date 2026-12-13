#!/bin/bash
# Return the API keys in nebius_remote_inference/keys.env (git-ignored; copy keys.env.example) to
# the tailnet, as the node tsang-key-network, and do nothing else: no GPU, no models.
#
#   bash nebius_remote_inference/scripts/start_keys.sh                # in tmux; Ctrl-C stops it
#   curl -fsS http://tsang-key-network:9170/                          # from a tailnet device: JSON
#   eval "$(curl -fsS http://tsang-key-network:9170/env)"             # or export them into a shell
#
# KEYS_PORT moves it from 9170. Every device on the tailnet can read the keys, and, like every port
# on this server, also through its other Tailscale names (colosseum-<robot>) while those are up.
# Stopping it logs the ephemeral node out, so the next run gets the same name.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
export RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)-keys}
KEYS_FILE="$HOST_ROOT/$INFER_DIR/keys.env"
PORT=${KEYS_PORT:-9170}
[ -f "$KEYS_FILE" ] || { echo "ERROR: no $KEYS_FILE; copy keys.env.example there and fill it in" >&2; exit 1; }
chmod 600 "$KEYS_FILE"

source "$HOST_ROOT/$INFER_DIR/scripts/tailscale.sh"
KPID=""
stop() {
    trap - INT TERM HUP EXIT
    [ -z "$KPID" ] || kill "$KPID" 2> /dev/null || true
    ts_down_all
    exit "${1:-0}"
}
trap stop INT TERM HUP
trap 'stop $?' EXIT
ts_up tsang-key-network || stop 1

python3 -I "$HOST_ROOT/$INFER_DIR/scripts/key_server.py" --keys "$KEYS_FILE" --port "$PORT" &
KPID=$!
echo "  http://tsang-key-network:$PORT/ (JSON) and /env (shell exports). Ctrl-C to stop."
wait "$KPID"

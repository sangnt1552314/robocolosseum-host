#!/usr/bin/env bash
# Join the tailnet as its own node (TS_HOSTNAME in .env) so other tailnet machines can reach
# the YAM server at http://<TS_HOSTNAME>:8202. Separate from nebius_remote_inference's nodes.
# Userspace networking: inbound tailnet TCP to this node is forwarded to 127.0.0.1:<same port>,
# so the container stays bound to localhost. No sudo, no interactive login (uses TS_AUTHKEY).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
TS_BIN="${TS_BIN:-/home/minghui/tansang/tools/tailscale}"
env_get() { grep -E "^$1=" "$DIR/.env" 2>/dev/null | cut -d= -f2- | tr -d "\"'" || true; }
KEY="$(env_get TS_AUTHKEY)"; HOST="${TS_HOSTNAME:-$(env_get TS_HOSTNAME)}"; [ -n "$HOST" ] || { echo "ERROR: TS_HOSTNAME missing in $DIR/.env" >&2; exit 1; }
[ -n "$KEY" ] || { echo "ERROR: TS_AUTHKEY missing in $DIR/.env" >&2; exit 1; }
SOCK="$DIR/run/tailscaled.sock"; PIDF="$DIR/run/tailscaled.pid"; mkdir -p "$DIR/run" "$DIR/logs"

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "already running (pid $(cat "$PIDF"))"
else
    rm -f "$SOCK"
    # setsid + nohup: keeps running after this shell / SSH session exits.
    setsid nohup "$TS_BIN/tailscaled" --tun=userspace-networking --state=mem: --socket="$SOCK" --port=0 \
        >> "$DIR/logs/tailscaled.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for _ in $(seq 20); do [ -S "$SOCK" ] && break; sleep 0.5; done
    "$TS_BIN/tailscale" --socket="$SOCK" up --auth-key="$KEY" --hostname="$HOST" --timeout=90s
fi
status=$("$TS_BIN/tailscale" --socket="$SOCK" status --peers=false | head -1)
echo "tailnet: $status"
name=$(awk '{print $2}' <<< "$status")
[ "$name" = "$HOST" ] || echo "WARNING: joined as '$name' (name '$HOST' taken). Use http://$name:8202" >&2
# Tailnet :8202 -> session router (127.0.0.1:8210). HTTP serve adds X-Forwarded-For = caller's
# tailnet IP, which the router uses to give each station its own instance. Serve config lives in
# memory (--state=mem:), so it is re-applied on every run.
"$TS_BIN/tailscale" --socket="$SOCK" serve --bg --http 8202 http://127.0.0.1:8210 > /dev/null
echo "YAM endpoint on tailnet: http://$name:8202 -> router -> one instance per station"

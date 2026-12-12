#!/usr/bin/env bash
# Router assignments, then each instance's own /health.
DIR="$(dirname "$0")"
echo "router:"; curl -sS --fail http://127.0.0.1:8210/router/status | python3 -m json.tool
while read -r name gpu port _; do
  case "$name" in ''|\#*) continue ;; esac
  printf '%-10s gpu%s :%s  ' "$name" "$gpu" "$port"; curl -sS -m 5 --fail "http://127.0.0.1:$port/health" || printf 'DOWN'; echo
done < "$DIR/instances.conf"

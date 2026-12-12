#!/usr/bin/env bash
# Create (if missing) and start every YAM instance in instances.conf plus the session router.
# Safe to re-run: existing containers are left alone, so after adding a line to instances.conf
# just run ./run.sh again (the router picks up the new instance automatically).
# TRACE=1 (default): instances run via serve_traced.py (latency trace + access log).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
env_get() { grep -E "^$1=" "$DIR/.env" 2>/dev/null | cut -d= -f2- | tr -d "\"'" || true; }
need() { local v="${!1:-$(env_get "$1")}"; [ -n "$v" ] || { echo "ERROR: set $1 in $DIR/.env (see .env.example)" >&2; exit 1; }; printf '%s' "$v"; }
IMAGE="${IMAGE:-$(need YAM_IMAGE_TRT)}"       # the TRT image (private: name kept in .env)
ROOT="$(need YAM_IMAGE_ROOT)"                  # the model code directory inside the image
TS_NAME="$(env_get TS_HOSTNAME)"
TRACE="${TRACE:-1}"
ROUTER=yam-act-router

exists() { sudo docker container inspect "$1" > /dev/null 2>&1; }

while read -r name gpu port container _; do
  case "$name" in ''|\#*) continue ;; esac
  # A 4th column names a container managed elsewhere (e.g. run_sglang.sh): not a TRT instance.
  if [ -n "${container:-}" ] && [ "$container" != "$name" ]; then continue; fi
  if exists "$name"; then echo "$name: exists ($(sudo docker inspect -f '{{.State.Status}}' "$name"))"; continue; fi
  extra=() cmd=()
  if [ "$TRACE" = 1 ]; then
    mkdir -p "$DIR/logs/server/$name"
    extra=(-v "$DIR/serve_traced.py:/opt/yam-diag/serve_traced.py:ro"
           -v "$DIR/logs/server/$name:/logs"
           -w "$ROOT" -e PYTHONPATH="$ROOT" -e YAM_SERVE_SCRIPT="$ROOT/scripts/serve_yam_act.py"
           --entrypoint /opt/venv/bin/python)
    cmd=(/opt/yam-diag/serve_traced.py --host 0.0.0.0)
  fi
  sudo docker run -d --name "$name" \
    --gpus "\"device=${gpu}\"" --shm-size=8g --restart unless-stopped \
    -p "127.0.0.1:${port}:8202" \
    "${extra[@]}" "$IMAGE" "${cmd[@]}" > /dev/null
  echo "$name: started on GPU $gpu, 127.0.0.1:$port"
done < "${CONF:-$DIR/instances.conf}"

mkdir -p "$DIR/logs/router"
if exists "$ROUTER"; then
  echo "$ROUTER: exists ($(sudo docker inspect -f '{{.State.Status}}' "$ROUTER"))"
else
  # Uses the YAM image only for its Python; no GPU. Host network so it can reach 127.0.0.1:821x.
  sudo docker run -d --name "$ROUTER" --restart unless-stopped --network host \
    -v "$DIR/router.py:/opt/yam-router/router.py:ro" \
    -v "$DIR:/etc/yam:ro" -e ROUTER_CONF=/etc/yam/instances.conf \
    -v "$DIR/logs/router:/logs" -e ROUTER_LOG=/logs/requests.log \
    -e ROUTER_PORT=8210 -e ROUTER_IDLE_S="${ROUTER_IDLE_S:-300}" \
    --entrypoint /opt/venv/bin/python "$IMAGE" -u /opt/yam-router/router.py > /dev/null
  echo "$ROUTER: started on 127.0.0.1:8210"
fi
echo "Tailnet entry point: ./ts_up.sh (serves ${TS_NAME:-<TS_HOSTNAME>}:8202 -> router). Status: ./health.sh"

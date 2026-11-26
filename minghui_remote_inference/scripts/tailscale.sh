# Sourced by start.sh (after env.sh). ts_up <hostname> joins the tailnet as <hostname> (userspace
# networking, no root, ephemeral, state in memory), so tailnet devices such as the Policy Server
# machine reach http://<hostname>:<port>; incoming connections are forwarded to 127.0.0.1:<port>,
# where the servers listen. Several nodes can run at once (one per robot). ts_down_all logs them
# out, which deletes the ephemeral nodes at once so the next run gets the same names.
# Needs TS_AUTHKEY (reusable + ephemeral auth key) in minghui_remote_inference/.env; optional
# TS_API_KEY lets it delete an OFFLINE device left holding <hostname> by a killed run.

TS_BIN="$TOOLS_ROOT/tailscale"
TS_LOG_DIR="$LOG_ROOT/tailscale"
TS_SOCKS=()
TS_PIDS=()

ts_env() { grep -E "^$1=" "$INFER_ENV_FILE" 2>/dev/null | cut -d= -f2- | tr -d "\"'" || true; }

ts_up() {  # ts_up <hostname>
    local host=$1 sock="$TMPDIR/tailscale-$1.sock" key api status name
    mkdir -p "$TS_LOG_DIR"
    [ -x "$TS_BIN/tailscaled" ] || { echo "ERROR: no tailscaled in $TS_BIN; run 'scripts/setup.sh tailscale'" >&2; return 1; }
    key=$(ts_env TS_AUTHKEY)
    [ -n "$key" ] || { echo "ERROR: TS_AUTHKEY missing from $INFER_ENV_FILE (see .env.example)" >&2; return 1; }

    api=$(ts_env TS_API_KEY)
    if [ -n "$api" ]; then
        TS_API_KEY="$api" TS_HOSTNAME="$host" python3 -I - <<'PY' || echo "WARNING: stale tailnet device cleanup failed" >&2
import json, os, urllib.request
key, host = os.environ["TS_API_KEY"], os.environ["TS_HOSTNAME"]
def call(method, path):
    req = urllib.request.Request("https://api.tailscale.com/api/v2" + path, method=method,
                                 headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()
for d in json.loads(call("GET", "/tailnet/-/devices"))["devices"]:
    if d.get("hostname") == host and d.get("connectedToControl") is False:
        call("DELETE", "/device/" + d["id"])
        print("tailnet: deleted stale offline device", d.get("name"))
PY
    fi

    rm -f "$sock"
    # --port=0: pick a free UDP port, so several nodes can run on this machine.
    "$TS_BIN/tailscaled" --tun=userspace-networking --state=mem: --socket="$sock" --port=0 \
        > "$TS_LOG_DIR/tailscaled.$host.$RUN_ID.log" 2>&1 &
    TS_PIDS+=($!); TS_SOCKS+=("$sock")
    sleep 2
    "$TS_BIN/tailscale" --socket="$sock" up --auth-key="$key" --hostname="$host" --timeout=90s || {
        echo "ERROR: could not join the tailnet as $host; see $TS_LOG_DIR/tailscaled.$host.$RUN_ID.log" >&2; return 1; }
    status=$("$TS_BIN/tailscale" --socket="$sock" status --peers=false | head -1)
    echo "tailnet: $status" | tee "$TS_LOG_DIR/status.$host.$RUN_ID.txt"
    name=$(awk '{print $2}' <<< "$status")
    if [ -n "$name" ] && [ "$name" != "$host" ]; then
        echo "WARNING: joined as '$name', not '$host': another device holds that name (an NSCC/Hopper job," \
             "or an offline node; set TS_API_KEY in .env to clean offline ones). Use http://$name:<port>." >&2
    fi
}

ts_down_all() {
    local s p
    for s in "${TS_SOCKS[@]}"; do "$TS_BIN/tailscale" --socket="$s" logout 2> /dev/null || true; rm -f "$s"; done
    for p in "${TS_PIDS[@]}"; do kill "$p" 2> /dev/null || true; done
    TS_SOCKS=(); TS_PIDS=()
}

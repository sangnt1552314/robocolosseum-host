#!/usr/bin/env bash
# Run an evaluation with the models on this laptop, without NSCC or relays: the Policy Server,
# then the web GUI. The Policy Server starts each model from its `launcher` entry when that model
# is picked; models without a launcher must already be running, and the script waits for them.
# Ctrl-C stops everything. Put this script in the folder that holds robocolosseum-client and
# robocolosseum-policy-server (e.g. ~/Workspace).
#
#   bash ~/Workspace/run_local_eval.sh -e so101
#   bash ~/Workspace/run_local_eval.sh -e yam --offline
#
# Options:
#   -e, --embodiment so101|yam   robot on this laptop (required)
#   --offline                    no Router, nothing uploaded (testing only)
#   --server-config FILE         Policy Server config with local endpoints, relative to the Policy
#                                Server checkout (default: configs/local-runtime-<embodiment>-local.yaml)
#   --policy-dir DIR             Policy Server checkout (default: <script folder>/robocolosseum-policy-server)
#   --client-dir DIR             client checkout (default: <script folder>/robocolosseum-client)
#   --wait SECONDS               how long to wait for models without a launcher (default: 300)
# Environment: POLICY_ENV (default colosseum-policy), CLIENT_ENV (default colosseum-client).
# Logs: robocolosseum-client/local/logs/local-<embodiment>/; model logs go to the config's log_dir.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
healthy() {
    local reply
    reply=$(curl -s -m 5 "http://127.0.0.1:$1/healthz" 2>/dev/null || true)
    case "$reply" in *'"ok"'*) return 0 ;; *) return 1 ;; esac
}
# http models answer /healthz; ws/tcp models only need to accept connections.
model_up() { if [ "$1" = http ]; then healthy "$2"; else port_open "$2"; fi; }

EMBODIMENT=""
OFFLINE=0
WAIT=300
SERVER_CONFIG=""
POLICY_DIR="$SCRIPT_DIR/robocolosseum-policy-server"
CLIENT_DIR="$SCRIPT_DIR/robocolosseum-client"
while [ $# -gt 0 ]; do
    case "$1" in
        -e|--embodiment|--server-config|--policy-dir|--client-dir|--wait)
            [ -n "${2:-}" ] || die "$1 needs a value (see --help)" ;;
    esac
    case "$1" in
        -e|--embodiment) EMBODIMENT=$2; shift 2 ;;
        --offline) OFFLINE=1; shift ;;
        --server-config) SERVER_CONFIG=$2; shift 2 ;;
        --policy-dir) POLICY_DIR=$2; shift 2 ;;
        --client-dir) CLIENT_DIR=$2; shift 2 ;;
        --wait) WAIT=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
done

# The example each embodiment's local config is copied from (in robocolosseum-policy-server/configs).
case "$EMBODIMENT" in
    so101) EXAMPLE=configs/local-runtime-so101.yaml.example ;;
    yam)   EXAMPLE=configs/local-runtime-yam-local.yaml.example ;;
    *) usage >&2; die "-e must be so101 or yam" ;;
esac
case "$WAIT" in ''|*[!0-9]*) die "--wait must be a number of seconds" ;; esac

POLICY_ENV=${POLICY_ENV:-colosseum-policy}
CLIENT_ENV=${CLIENT_ENV:-colosseum-client}
ROBOT_CONFIG=configs/robot.$EMBODIMENT.yaml

# ---------- checks ----------
POLICY_DIR=$(cd "$POLICY_DIR" 2>/dev/null && pwd) || die "no $POLICY_DIR; pass --policy-dir"
CLIENT_DIR=$(cd "$CLIENT_DIR" 2>/dev/null && pwd) || die "no $CLIENT_DIR; pass --client-dir"
LOG_DIR=$CLIENT_DIR/local/logs/local-$EMBODIMENT

# --server-config may be relative to the Policy Server checkout or to the current folder.
if [ -z "$SERVER_CONFIG" ]; then
    SERVER_CONFIG=configs/local-runtime-$EMBODIMENT-local.yaml
    [ -f "$POLICY_DIR/$SERVER_CONFIG" ] || die "missing $POLICY_DIR/$SERVER_CONFIG. Create it with" \
        "'cp $POLICY_DIR/$EXAMPLE $POLICY_DIR/$SERVER_CONFIG' and fill in the paths, or pass --server-config."
fi
case "$SERVER_CONFIG" in
    /*) CONFIG_PATH=$SERVER_CONFIG ;;
    *) if [ -f "$POLICY_DIR/$SERVER_CONFIG" ]; then CONFIG_PATH=$POLICY_DIR/$SERVER_CONFIG
       else CONFIG_PATH=$(cd "$(dirname "$SERVER_CONFIG")" 2>/dev/null && pwd)/$(basename "$SERVER_CONFIG"); fi ;;
esac
[ -f "$CONFIG_PATH" ] || die "no Policy Server config at $SERVER_CONFIG (looked in $POLICY_DIR and the current folder)"
if grep -nE '^[^#]*/path/to' "$CONFIG_PATH" >&2; then
    die "$CONFIG_PATH still has /path/to placeholders (lines above); replace them with real paths"
fi
[ -f "$CLIENT_DIR/$ROBOT_CONFIG" ] || die "missing $CLIENT_DIR/$ROBOT_CONFIG"
[ -f "$CLIENT_DIR/scripts/eval_gui.py" ] || die "missing $CLIENT_DIR/scripts/eval_gui.py"
command -v curl >/dev/null || die "curl not found"

CONDA_BIN=""
for c in "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null || true)" \
         "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [ -n "$c" ] && [ -x "$c" ]; then CONDA_BIN=$c; break; fi
done
[ -n "$CONDA_BIN" ] || die "conda not found; set CONDA_EXE=/path/to/bin/conda"
# shellcheck disable=SC1091
source "$("$CONDA_BIN" info --base)/etc/profile.d/conda.sh"
for env in "$POLICY_ENV" "$CLIENT_ENV"; do
    conda env list | awk -v e="$env" '$1 == e { found = 1 } END { exit !found }' \
        || die "conda env '$env' not found"
done

# Read the config with the Policy Server's own Python (it has PyYAML). One line per model that has a
# local port (in-process LLM agents have none): name, scheme, port, has launcher, missing program.
CONFIG_INFO=$( conda activate "$POLICY_ENV" && python - "$CONFIG_PATH" <<'PY'
import os, shutil, sys
from urllib.parse import urlsplit
import yaml

cfg = yaml.safe_load(open(sys.argv[1])) or {}
print(f"server\t{cfg.get('port') or 8000}")
for m in cfg.get("models") or []:
    e = urlsplit(str(m.get("endpoint", "")))
    if e.scheme not in ("http", "ws", "wss", "tcp") or not e.port:
        continue
    launcher = [str(a) for a in m.get("launcher") or []]
    missing = ""
    if launcher:
        # Skip "/usr/bin/env VAR=value ..." to find the program the launcher really runs.
        rest = launcher[1:] if os.path.basename(launcher[0]) == "env" else launcher
        prog = next((a for a in rest if "=" not in a and not a.startswith("-")), "")
        found = (os.path.isfile(prog) and os.access(prog, os.X_OK)) if os.sep in prog else shutil.which(prog)
        if prog and not found:
            missing = prog
    print(f"model\t{m.get('name') or '?'}\t{e.scheme}\t{e.port}\t{1 if launcher else 0}\t{missing}")
PY
) || die "could not read $CONFIG_PATH with the '$POLICY_ENV' Python"

SERVER_PORT=8000
M_NAME=(); M_SCHEME=(); M_PORT=(); M_LAUNCH=()
while IFS=$'\t' read -r kind a b c d e; do
    case "$kind" in
        server) SERVER_PORT=$a ;;
        model)
            [ -z "$e" ] || die "model $a: launcher program $e not found; fix its launcher in $CONFIG_PATH"
            M_NAME+=("$a"); M_SCHEME+=("$b"); M_PORT+=("$c"); M_LAUNCH+=("$d") ;;
    esac
done <<< "$CONFIG_INFO"

grep -Eq "^policy_server_url:[[:space:]]*[\"']?ws://127\.0\.0\.1:$SERVER_PORT" "$CLIENT_DIR/$ROBOT_CONFIG" \
    || die "$CLIENT_DIR/$ROBOT_CONFIG: policy_server_url must be ws://127.0.0.1:$SERVER_PORT"
port_open "$SERVER_PORT" && die "port $SERVER_PORT is in use; stop the Policy Server that is already running"
# The Policy Server treats a launcher model as started once its port accepts connections, so a model
# left over from an earlier run would be used in place of the one the config describes.
for i in "${!M_NAME[@]}"; do
    [ "${M_LAUNCH[i]}" -eq 1 ] || continue
    port_open "${M_PORT[i]}" && die "port ${M_PORT[i]} (${M_NAME[i]}) is in use, probably by a model from" \
        "an earlier run; find it with: lsof -nP -iTCP:${M_PORT[i]} -sTCP:LISTEN"
done

# ---------- cleanup on exit ----------
SERVER_PID=""
cleanup() {
    trap - EXIT INT TERM
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping the Policy Server..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
        kill -KILL "$SERVER_PID" 2>/dev/null || true
        for i in "${!M_NAME[@]}"; do
            if [ "${M_LAUNCH[i]}" -eq 1 ] && port_open "${M_PORT[i]}"; then
                echo "WARNING: ${M_NAME[i]} still listens on port ${M_PORT[i]};" \
                     "find it with: lsof -nP -iTCP:${M_PORT[i]} -sTCP:LISTEN" >&2
            fi
        done
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
mkdir -p "$LOG_DIR"

# ---------- 1. models ----------
echo "[1/3] Models: $CONFIG_PATH"
WAIT_IDS=()
N_LAUNCH=0
for i in "${!M_NAME[@]}"; do
    if [ "${M_LAUNCH[i]}" -eq 1 ]; then N_LAUNCH=$((N_LAUNCH + 1)); else WAIT_IDS+=("$i"); fi
done
READY=()
n_ready=0
if [ ${#WAIT_IDS[@]} -gt 0 ]; then
    echo "      Waiting up to ${WAIT}s for the ${#WAIT_IDS[@]} model(s) without a launcher (Ctrl-C to abort)..."
    deadline=$((SECONDS + WAIT))
    next_report=$((SECONDS + 15))
    while :; do
        n_ready=0
        for i in "${WAIT_IDS[@]}"; do
            if model_up "${M_SCHEME[i]}" "${M_PORT[i]}"; then READY[i]=1; n_ready=$((n_ready + 1)); else READY[i]=0; fi
        done
        [ "$n_ready" -eq ${#WAIT_IDS[@]} ] && break
        [ "$SECONDS" -ge "$deadline" ] && break
        if [ "$SECONDS" -ge "$next_report" ]; then
            echo "      $n_ready/${#WAIT_IDS[@]} ready..."
            next_report=$((SECONDS + 15))
        fi
        sleep 3
    done
fi
[ ${#M_NAME[@]} -gt 0 ] || echo "      No model with a local port (in-process agents only)."
for i in "${!M_NAME[@]}"; do
    if [ "${M_LAUNCH[i]}" -eq 1 ]; then status="starts when picked"
    elif [ "${READY[i]}" -eq 1 ]; then status="ready"
    else status="NOT READY (no launcher; start it yourself)"; fi
    printf '      %-26s %-24s %s\n' "${M_NAME[i]}" "${M_SCHEME[i]}://127.0.0.1:${M_PORT[i]}" "$status"
done
if [ "$n_ready" -lt ${#WAIT_IDS[@]} ]; then
    [ "$n_ready" -gt 0 ] || [ "$N_LAUNCH" -gt 0 ] || die "no model is running. Start them, add launcher" \
        "entries to $CONFIG_PATH, or use run_nscc_eval.sh for models served from NSCC."
    echo "WARNING: continuing without the models marked NOT READY."
fi

# ---------- 2. Policy Server ----------
echo "[2/3] Policy Server: $CONFIG_PATH"
( conda activate "$POLICY_ENV" && cd "$POLICY_DIR" && exec colosseum-policy-local --config "$CONFIG_PATH" ) \
    > "$LOG_DIR/policy-server.log" 2>&1 &
SERVER_PID=$!
deadline=$((SECONDS + 120))
until port_open "$SERVER_PORT"; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        tail -n 20 "$LOG_DIR/policy-server.log" >&2
        die "the Policy Server exited; see $LOG_DIR/policy-server.log"
    fi
    [ "$SECONDS" -lt "$deadline" ] || die "the Policy Server did not start in 120 s; see $LOG_DIR/policy-server.log"
    sleep 1
done
echo "      Running on ws://127.0.0.1:$SERVER_PORT"

# ---------- 3. web GUI ----------
GUI_ARGS=(--config "$ROBOT_CONFIG" --server-dir "$POLICY_DIR" --server-config "$CONFIG_PATH")
if [ "$OFFLINE" -eq 1 ]; then GUI_ARGS+=(--offline); fi
echo "[3/3] Web GUI: open http://127.0.0.1:8770 (Ctrl-C here stops everything; logs in $LOG_DIR)"
status=0
( conda activate "$CLIENT_ENV" && cd "$CLIENT_DIR" && exec python scripts/eval_gui.py "${GUI_ARGS[@]}" ) || status=$?
exit "$status"

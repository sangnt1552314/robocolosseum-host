#!/bin/bash
# Serve the models for one or more robots on this server: no queue, runs in the foreground until
# Ctrl-C (use tmux). One server process per model, on consecutive ports from 9101 (so101), 9111 (yam)
# or 9121 (franka), in the model order given. The GPUs are split evenly between the robots, in
# order (4 GPUs, so101 + yam: so101 gets the first 2, yam the last 2), so the robots never share a
# GPU. Within its GPUs, each robot's models are placed by estimated memory (largest first, onto the
# GPU with the most free memory left). Each robot joins the tailnet
# as $TS_PREFIX-<robot> (default colosseum-<robot>, as on NSCC/Hopper; stop those jobs
# first, or this run joins as colosseum-<robot>-1).
#
#   bash nebius_remote_inference/scripts/start.sh                      # so101 + yam, default models
#   bash nebius_remote_inference/scripts/start.sh so101                # one robot, default models
#   bash nebius_remote_inference/scripts/start.sh so101=molmoact2:pi05 yam=groot
#
# Options (before the robots):
#   --gpus 4,5,6,7  GPUs to use (default: the first $NUM_GPUS GPUs with no processes; NUM_GPUS=4)
#   --shared        let all robots share all GPUs instead of splitting them per robot
#   --no-tunnel     serve on 127.0.0.1 only (no Tailscale)
#   --dry-run       print the GPU/port plan and exit
# BASE_PORT=9160 starts the first model there instead (one robot), to run beside another start.sh.
#
# Default models: so101 molmoact2:pi05:groot:g05:lingbot:sam3 (ports 9101-9106),
#                 yam   molmoact2:pi05:groot:lingbot:g05:sam3 (ports 9111-9116)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$HOST_ROOT"

GPU_ARG="" TUNNEL=tailscale SPECS=() DRY_RUN=0 SHARED=0
while [ $# -gt 0 ]; do
    case "$1" in
        --gpus) GPU_ARG=${2:?--gpus needs a list, e.g. 4,5}; shift 2 ;;
        --no-tunnel) TUNNEL=""; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --shared) SHARED=1; shift ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        -*) echo "ERROR: unknown option $1" >&2; exit 2 ;;
        *) SPECS+=("$1"); shift ;;
    esac
done
[ ${#SPECS[@]} -gt 0 ] || SPECS=(so101 yam)
export RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}
TS_PREFIX=${TS_PREFIX:-colosseum}

# ---- GPUs -----------------------------------------------------------------------------------
if [ -n "$GPU_ARG" ]; then
    IFS=, read -r -a GPUS <<< "$GPU_ARG"
else
    BUSY=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
    GPUS=()
    while IFS=', ' read -r idx uuid used; do
        if ! grep -q "$uuid" <<< "$BUSY" && [ "$used" -lt 1000 ]; then GPUS+=("$idx"); fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
    GPUS=("${GPUS[@]:0:${NUM_GPUS:-4}}")
fi
[ ${#GPUS[@]} -gt 0 ] || { echo "ERROR: no free GPU found; pass --gpus" >&2; exit 1; }
declare -A FREE
for g in "${GPUS[@]}"; do
    FREE[$g]=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)
done
echo "GPUs: ${GPUS[*]} (free MiB: $(for g in "${GPUS[@]}"; do printf '%s=%s ' "$g" "${FREE[$g]}"; done))"

# ---- Plan: robot, family, port, then GPU by greedy memory placement --------------------------
PLAN=()   # "mem robot family port"
ROBOTS=()
for spec in "${SPECS[@]}"; do
    robot=${spec%%=*}
    models=${spec#*=}; [ "$models" != "$spec" ] || models=$(default_models "$robot")
    port=${BASE_PORT:-$(base_port "$robot")}
    ROBOTS+=("$robot")
    for fam in ${models//:/ }; do
        PLAN+=("$(model_mem_mib "$robot" "$fam") $robot $fam $port")
        port=$((port + 1))
    done
done
# GPUs each robot may use: an even, contiguous share of $GPUS (or all of them with --shared, or
# when there are fewer GPUs than robots).
declare -A ROBOT_GPUS
n_rob=${#ROBOTS[@]}
for i in "${!ROBOTS[@]}"; do
    if [ "$SHARED" = 1 ] || [ ${#GPUS[@]} -lt "$n_rob" ]; then
        ROBOT_GPUS[${ROBOTS[$i]}]="${GPUS[*]}"
    else
        per=$(( ${#GPUS[@]} / n_rob ))
        ROBOT_GPUS[${ROBOTS[$i]}]="${GPUS[*]:$((i * per)):$per}"
    fi
done
for robot in "${ROBOTS[@]}"; do echo "$robot: GPUs ${ROBOT_GPUS[$robot]}"; done
declare -A GPU_OF
while read -r mem robot fam port; do
    best="" bestfree=-999999999
    for g in ${ROBOT_GPUS[$robot]}; do
        if [ "${FREE[$g]}" -gt "$bestfree" ]; then best=$g; bestfree=${FREE[$g]}; fi
    done
    GPU_OF["$robot/$fam"]=$best
    FREE[$best]=$((FREE[$best] - mem))
done < <(printf '%s\n' "${PLAN[@]}" | sort -rn)
for g in "${GPUS[@]}"; do
    [ "${FREE[$g]}" -ge 0 ] || echo "WARNING: GPU $g is planned ~$(( -FREE[$g] )) MiB over its free memory;" \
        "drop some models or add a GPU (--gpus)." >&2
done

if [ "$DRY_RUN" = 1 ]; then
    for line in "${PLAN[@]}"; do
        read -r mem robot fam port <<< "$line"
        echo "$robot/$fam -> 127.0.0.1:$port, GPU ${GPU_OF["$robot/$fam"]} (~$((mem / 1024)) GB)"
    done
    for g in "${GPUS[@]}"; do echo "GPU $g: ~$((FREE[$g] / 1024)) GB left after placement"; done
    exit 0
fi

# ---- Tunnel -----------------------------------------------------------------------------------
PIDS=() NAMES=() PORTS=()
STOPPED=0
stop() {   # stop [exit code]; also runs on any exit, so an error never leaves servers orphaned
    local code=${1:-0}
    [ "$STOPPED" = 0 ] || return 0
    STOPPED=1
    trap - INT TERM HUP
    echo; echo "Stopping servers..."
    for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2> /dev/null || true; done
    # Wait for the servers only: a bare `wait` would also wait for tailscaled, which never exits.
    [ ${#PIDS[@]} -eq 0 ] || wait "${PIDS[@]}" 2> /dev/null || true
    [ -z "$TUNNEL" ] || ts_down_all
    exit "$code"
}
trap stop INT TERM HUP
trap 'stop $?' EXIT
if [ "$TUNNEL" = tailscale ]; then
    source "$INFER_DIR/scripts/tailscale.sh"
    for robot in "${ROBOTS[@]}"; do ts_up "$TS_PREFIX-$robot" || stop 1; done
fi

# ---- Launch -----------------------------------------------------------------------------------
NCPU=$(nproc)
export OMP_NUM_THREADS=$(( NCPU / ${#PLAN[@]} > 16 ? 16 : (NCPU / ${#PLAN[@]} > 0 ? NCPU / ${#PLAN[@]} : 1) ))
for line in "${PLAN[@]}"; do
    read -r mem robot fam port <<< "$line"
    gpu=${GPU_OF["$robot/$fam"]}
    echo "$robot/$fam -> 127.0.0.1:$port, GPU $gpu (~$((mem / 1024)) GB)"
    # Own process group (setsid), so stop() can kill each server with everything it started.
    CUDA_VISIBLE_DEVICES=$gpu setsid bash "$INFER_DIR/scripts/serve.sh" "$fam" "$robot" "$port" > /dev/null &
    PIDS+=($!); NAMES+=("$robot/$fam"); PORTS+=("$port")
done
echo "Logs: $LOG_ROOT/<robot>/<model>/{stdout,stderr}.$RUN_ID.log"

# ---- Wait for health --------------------------------------------------------------------------
OK=0
for i in "${!PIDS[@]}"; do
    name=${NAMES[$i]} port=${PORTS[$i]} health=/healthz
    [ "${name#*/}" != sam3 ] || health=/openapi.json   # sam3_server (FastAPI) has no /healthz
    until curl -sf -m 2 "http://127.0.0.1:$port$health" > /dev/null; do
        if ! kill -0 "${PIDS[$i]}" 2> /dev/null; then
            echo "FAILED $name on port $port: see $LOG_ROOT/$name/stderr.$RUN_ID.log" >&2
            tail -n 5 "$LOG_ROOT/$name/stderr.$RUN_ID.log" 2> /dev/null | sed 's/^/    /' >&2 || true
            continue 2
        fi
        sleep 3
    done
    echo "READY $name on 127.0.0.1:$port"
    OK=$((OK + 1))
done
[ $OK -gt 0 ] || { echo "ERROR: no model started." >&2; stop 1; }
echo "$OK/${#PIDS[@]} models up."
if [ "$TUNNEL" = tailscale ]; then
    for robot in "${ROBOTS[@]}"; do echo "  $robot: http://$TS_PREFIX-$robot:${BASE_PORT:-$(base_port "$robot")}... (via the relay on the Policy Server machine)"; done
fi
nvidia-smi -i "$(IFS=,; echo "${GPUS[*]}")" --query-gpu=index,memory.used,memory.total --format=csv,noheader
echo "Ctrl-C to stop."
wait

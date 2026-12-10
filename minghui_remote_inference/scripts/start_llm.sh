#!/bin/bash
# Serve Qwen4-35B-A3B-FP8 with vLLM as an OpenAI-compatible Chat Completions endpoint for the
# RoboColosseum LLM agent, on one free H100, at 127.0.0.1:$QWEN_PORT (default 9150), no API key.
# Separate from start.sh: it does not touch the VLA servers or Tailscale. While start.sh's
# Tailscale nodes are up, the laptop reaches it at http://colosseum-yam:9150/v1 (or colosseum-so101),
# because those nodes forward every tailnet port to 127.0.0.1. Runs in the foreground (use tmux);
# Ctrl-C stops it.
#
#   bash minghui_remote_inference/scripts/start_llm.sh               # first GPU with no processes
#   bash minghui_remote_inference/scripts/start_llm.sh --gpus 0      # choose the GPU
#   QWEN_PORT=9151 bash minghui_remote_inference/scripts/start_llm.sh --gpus 1    # so101
#
# Every chat call is also recorded for training (scripts/llm_logger.py): vLLM listens on
# 127.0.0.1:<port + 10000> and the logger on <port>, so clients see no difference. Data goes to
# $QWEN_DATA/<robot>/ (episodes as JSONL, images as lossless JPEG XL, token log-probabilities).
#
# Options:
#   --gpus N      GPU to use (default: the first GPU with no processes and <1 GB used)
#   --robot NAME  robot name for the recorded data (default: yam for 9150, so101 for 9151)
#   --no-log      serve vLLM directly on <port>, without recording
#   --no-spec     turn off MTP speculative decoding (on by default, as in the vLLM recipe)
#   --dry-run     print the vllm serve command and exit
# QWEN_GPU_MEM (default 0.65, env.sh): the share of the GPU vLLM takes (~52 GB: 37 GB weights, ~10 GB
# KV cache = ~320k tokens, enough for 4 stations at the full 64k context). QWEN_MAX_SEQS (default
# 16): requests run at once; Qwen4 keeps one recurrent-state block per running request, and vLLM's
# default (1024) does not fit 0.65. For ~8 stations use QWEN_GPU_MEM=0.90. Prefill runs in 16k-token
# chunks (vLLM default 8k): ~20% faster turns with 4 stations at once.
# Extra vllm serve flags can be appended with QWEN_EXTRA_ARGS="...".
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$HOST_ROOT"

GPU_ARG="" SPEC=1 DRY_RUN=0 RECORD=1 ROBOT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --gpus) GPU_ARG=${2:?--gpus needs a GPU index, e.g. 0}; shift 2 ;;
        --no-spec) SPEC=0; shift ;;
        --robot) ROBOT=${2:?--robot needs a name}; shift 2 ;;
        --no-log) RECORD=0; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
    esac
done
export RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)-$QWEN_PORT}   # port in the log names: one server per robot
PORT=$QWEN_PORT
VLLM_PORT=$PORT
[ "$RECORD" = 0 ] || VLLM_PORT=$((PORT + 10000))
if [ -z "$ROBOT" ]; then
    case "$PORT" in 9150) ROBOT=yam ;; 9151) ROBOT=so101 ;; *) ROBOT="port$PORT" ;; esac
fi
SNAP="$HF_HUB_CACHE/models--${QWEN_REPO//\//--}/snapshots/$QWEN_REV"
[ -x "$QWEN_ENV/bin/vllm" ] || { echo "ERROR: no vLLM at $QWEN_ENV (run scripts/setup.sh qwen)" >&2; exit 1; }
[ -f "$SNAP/config.json" ] || { echo "ERROR: $QWEN_REPO @ $QWEN_REV not downloaded (run scripts/setup.sh qwen)" >&2; exit 1; }

# ---- GPU and port -----------------------------------------------------------------------------
if [ -n "$GPU_ARG" ]; then
    GPU=$GPU_ARG
else
    BUSY=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
    GPU=""
    while IFS=', ' read -r idx uuid used; do
        if ! grep -q "$uuid" <<< "$BUSY" && [ "$used" -lt 1000 ]; then GPU=$idx; break; fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
    [ -n "$GPU" ] || { echo "ERROR: no free GPU (Qwen4 FP8 needs a whole H100); pass --gpus" >&2; exit 1; }
fi
for p in "$PORT" "$VLLM_PORT"; do
    if ss -ltnH "sport = :$p" | grep -q .; then
        echo "ERROR: something already listens on port $p (set QWEN_PORT)" >&2; exit 1
    fi
done

# ---- Command ----------------------------------------------------------------------------------
# Flags follow https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B, except: KV cache in the default dtype
# (the recipe's nvfp4 KV targets Blackwell; 64k context fits easily on an H100 anyway), a fixed
# 64k context (agent requests are ~20-30k tokens), and at most 8 images and no video per prompt.
# No max_tokens is needed from clients: vLLM then allows up to max-model-len minus the prompt.
CMD=("$QWEN_ENV/bin/vllm" serve "$QWEN_REPO" --revision "$QWEN_REV"
     --served-model-name "$QWEN_SERVED_NAME"
     --host 127.0.0.1 --port "$VLLM_PORT"
     --trust-remote-code
     --max-model-len 65536
     --gpu-memory-utilization "$QWEN_GPU_MEM"
     --max-num-seqs "$QWEN_MAX_SEQS"
     --max-num-batched-tokens 16384
     --enable-prefix-caching
     --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
     --limit-mm-per-prompt '{"image": 8, "video": 0}')
if [ "$SPEC" = 1 ]; then
    CMD+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
fi
# shellcheck disable=SC2206
[ -z "${QWEN_EXTRA_ARGS:-}" ] || CMD+=($QWEN_EXTRA_ARGS)

if [ "$DRY_RUN" = 1 ]; then
    echo "GPU $GPU:"; printf '%q ' "${CMD[@]}"; echo; exit 0
fi

LOG_DIR="$LOG_ROOT/llm/qwen"
mkdir -p "$LOG_DIR"
echo "qwen: $QWEN_REPO @ ${QWEN_REV:0:12} as '$QWEN_SERVED_NAME' -> 127.0.0.1:$PORT, GPU $GPU, robot $ROBOT"
echo "Logs: $LOG_DIR/{stdout,stderr,logger}.$RUN_ID.log"
[ "$RECORD" = 0 ] && echo "Recording: off (--no-log)" || echo "Recording: $QWEN_DATA/$ROBOT (vLLM itself on 127.0.0.1:$VLLM_PORT)"

export CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-1}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}   # first start JIT-compiles kernels
export VLLM_CACHE_ROOT="$TANSANG_ROOT/cache/vllm" VLLM_CONFIG_ROOT="$TANSANG_ROOT/cache/vllm-config"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# JIT kernel caches default to $HOME; keep them under $TANSANG_ROOT too.
export FLASHINFER_WORKSPACE_BASE="$TANSANG_ROOT/cache/flashinfer-ws"   # -> .../.cache/flashinfer
export TILELANG_CACHE_DIR="$TANSANG_ROOT/cache/tilelang"
{ echo "Starting at $(date) on $(hostname), GPU $GPU"; printf '%q ' "${CMD[@]}"; echo; } > "$LOG_DIR/stdout.$RUN_ID.log"
# Own process group (setsid), so stop() kills vLLM with all its workers.
setsid "${CMD[@]}" >> "$LOG_DIR/stdout.$RUN_ID.log" 2> "$LOG_DIR/stderr.$RUN_ID.log" &
PID=$!
LPID=""
if [ "$RECORD" = 1 ]; then
    VLLM_VERSION=$("$QWEN_ENV/bin/python" -c "import importlib.metadata as m; print(m.version('vllm'))")
    setsid "$QWEN_ENV/bin/python" "$INFER_DIR/scripts/llm_logger.py" --port "$PORT" \
        --upstream "http://127.0.0.1:$VLLM_PORT" --robot "$ROBOT" --data-dir "$QWEN_DATA" \
        --served-name "$QWEN_SERVED_NAME" --repo "$QWEN_REPO" --revision "$QWEN_REV" \
        --vllm-version "$VLLM_VERSION" > "$LOG_DIR/logger.$RUN_ID.log" 2>&1 &
    LPID=$!
fi

STOPPED=0
stop() {
    local code=${1:-0}
    [ "$STOPPED" = 0 ] || return 0
    STOPPED=1
    trap - INT TERM HUP
    echo; echo "Stopping qwen..."
    # The logger first: it closes and compresses the open episodes on its way out.
    [ -z "$LPID" ] || { kill -TERM -- "-$LPID" 2> /dev/null || true; wait "$LPID" 2> /dev/null || true; }
    kill -TERM -- "-$PID" 2> /dev/null || true
    wait "$PID" 2> /dev/null || true
    exit "$code"
}
trap stop INT TERM HUP
trap 'stop $?' EXIT

# /health through the logger reaches vLLM, so this waits for both.
until curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$PID" 2> /dev/null; then
        echo "FAILED qwen on port $VLLM_PORT: see $LOG_DIR/stderr.$RUN_ID.log" >&2
        tail -n 15 "$LOG_DIR/stderr.$RUN_ID.log" | sed 's/^/    /' >&2
        stop 1
    fi
    if [ -n "$LPID" ] && ! kill -0 "$LPID" 2> /dev/null; then
        echo "FAILED logger on port $PORT: see $LOG_DIR/logger.$RUN_ID.log" >&2
        tail -n 15 "$LOG_DIR/logger.$RUN_ID.log" | sed 's/^/    /' >&2
        stop 1
    fi
    sleep 5
done
echo "READY qwen on 127.0.0.1:$PORT"
echo "  model '$QWEN_SERVED_NAME'; laptop: http://colosseum-$ROBOT:$PORT/v1 while the Tailscale nodes are up"
nvidia-smi -i "$GPU" --query-gpu=index,memory.used,memory.total --format=csv,noheader
echo "Ctrl-C to stop."
# If vLLM or the logger exits, stop the other too.
if [ -n "$LPID" ]; then wait -n "$PID" "$LPID"; else wait "$PID"; fi

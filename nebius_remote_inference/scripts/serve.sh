#!/bin/bash
# Start one server for <family> on <robot> at 127.0.0.1:<port>, from that family's conda env, on
# the GPU(s) in CUDA_VISIBLE_DEVICES. Blocks until the server exits. start.sh calls this once per
# model; run it by hand to test one model. Family `sam3` starts the SAM3 segmentation server for
# CaP-X LLMs instead (no config, no /healthz).
#
#   CUDA_VISIBLE_DEVICES=4 bash nebius_remote_inference/scripts/serve.sh <family> <robot> <port>
set -euo pipefail
FAMILY=${1:?usage: serve.sh <family> <robot> <port>}
ROBOT=${2:?usage: serve.sh <family> <robot> <port>}
PORT=${3:?usage: serve.sh <family> <robot> <port>}

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$HOST_ROOT"

case "$FAMILY" in
    molmoact2) ENV=$LEROBOT_ENV ;;
    groot)     ENV=$LEROBOT_ENV ;;
    pi05)      ENV=$PI05_ENV ;;
    lingbot)   ENV=$LINGBOT_ENV ;;
    g05)       ENV=$G05_ENV ;;
    sam3)      ENV=$SAM3_ENV ;;
    praxis)    ENV=$PRAXIS_ENV ;;
    optimist)  ENV=$OPTIMIST_ENV ;;
    *) echo "ERROR: unknown family '$FAMILY' (molmoact2, pi05, groot, lingbot, g05, sam3, praxis, optimist)" >&2; exit 1 ;;
esac
[ -x "$ENV/bin/python" ] || { echo "ERROR: no env at $ENV (run scripts/setup.sh)" >&2; exit 1; }
if [ "$FAMILY" = sam3 ]; then
    [ -s "$SAM3_CKPT" ] || { echo "ERROR: no SAM3 checkpoint at $SAM3_CKPT (run scripts/setup.sh sam3)" >&2; exit 1; }
else
    CONFIG="$INFER_DIR/configs/$ROBOT/$FAMILY.yaml"
    [ -f "$CONFIG" ] || { echo "ERROR: no config $CONFIG" >&2; exit 1; }
fi

RUN=${RUN_ID:-local}
LOG_DIR="$LOG_ROOT/$ROBOT/$FAMILY"
mkdir -p "$LOG_DIR"
echo "$FAMILY/$ROBOT: 127.0.0.1:$PORT on GPU ${CUDA_VISIBLE_DEVICES:-all}, logs $LOG_DIR/{stdout,stderr}.$RUN.log"

# DUMP_REQUESTS=1: save every request + reply to $LOG_DIR/requests.<run>/ for offline replay.
if [ "${DUMP_REQUESTS:-}" = 1 ]; then export DUMP_REQUESTS="$LOG_DIR/requests.$RUN"; fi

# JAX preallocates 75% of the GPU by default (60 GB on an H100); Optimist needs ~62 GB (upstream gives it
# 65% of a 96 GB GPU), so let it take 92%. The server owns the whole GPU (start.sh --gpus).
[ "$FAMILY" != optimist ] || export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.92}
# Optimist's first prediction compiles for ~2 min; keep the compiled code (upstream docs/release/lerobot.md).
# The cache holds executable code: keep it private (700).
if [ "$FAMILY" = optimist ]; then
    export JAX_COMPILATION_CACHE_DIR="$TANSANG_ROOT/cache/optimist/jax" JAX_ENABLE_COMPILATION_CACHE=1 \
        JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1 \
        JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=xla_gpu_per_fusion_autotune_cache_dir
    install -d -m 700 "$JAX_COMPILATION_CACHE_DIR"
fi
# Run offline from the local snapshots named in the configs.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
{
    echo "Starting $FAMILY/$ROBOT at $(date) on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-all}"
    if [ "$FAMILY" = sam3 ]; then
        # gzip the replies: a /segment reply is ~80 MB of base64 masks (200 x 1 byte/pixel) but
        # ~0.2 MB gzipped, which matters over Tailscale. Clients that send Accept-Encoding: gzip
        # (requests, httpx, aiohttp by default) decode it transparently; others get it raw.
        exec "$ENV/bin/python" -c '
from starlette.middleware.gzip import GZipMiddleware
import sam3_server.server as s
s.app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
s.main()' --host 127.0.0.1 --port "$PORT" --checkpoint "$SAM3_CKPT"
    else
        exec "$ENV/bin/python" "$INFER_DIR/colosseum_server.py" --robot "$ROBOT" --config "$CONFIG" --port "$PORT"
    fi
} > "$LOG_DIR/stdout.$RUN.log" 2> "$LOG_DIR/stderr.$RUN.log"

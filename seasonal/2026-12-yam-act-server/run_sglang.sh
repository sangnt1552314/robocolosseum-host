#!/usr/bin/env bash
# Create (if missing) an SGLang multi-robot server: ONE container on ONE GPU serving up to ROBOTS robots,
# each on its own port (127.0.0.1:PORT.. -> container 8202..), each its own model session.
# Current layout (2 stations per GPU, smoother actions than 4 per GPU):
#   GPU 1: ./run_sglang.sh                                          (yam-sglang, 8221-8224; router uses 8221-8222)
#   GPU 0: NAME=yam-sglang-g0 GPU=0 PORT=8231 ROBOTS=2 ./run_sglang.sh   (8231-8232)
# The router (instances.conf) maps one slot per station to these ports.
#
# Image fixes applied here without modifying the image (report upstream). The image name, its internal
# paths and the draft-model arguments come from .env (see .env.example); sglang/ is local only:
#  - sglang/manifest.json: the image lacks the SGLang patch manifest and exits at startup; this copy
#    is rebuilt from the image's own SGLang patch receipt.
#  - Kernel caches on named volumes (yam-sglang-cache, yam-sglang-home): the image's kernels were built
#    for H200, so the first start on H100 JIT-compiles for ~12 min; the volumes keep that work across
#    container re-creation. Named volumes are seeded from the image's own /opt/cache and /opt/home.
#  - JPEG/PNG camera frames: sglang/sitecustomize.py (runs the image's own sitecustomize first, then adds
#    __jpeg__/__png__ decoding with PIL to the act server's array decoder).
#  - The image has no OpenCV: only frames already at model size (top 960x540, wrists 640x360) work.
#    The feat/linear-chunk-playback bridge sends those (client_pipelined + 1280x720 cameras).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
env_get() { grep -E "^$1=" "$DIR/.env" 2>/dev/null | cut -d= -f2- | tr -d "\"'" || true; }
need() { local v="${!1:-$(env_get "$1")}"; [ -n "$v" ] || { echo "ERROR: set $1 in $DIR/.env (see .env.example)" >&2; exit 1; }; printf '%s' "$v"; }
IMAGE="${IMAGE:-$(need YAM_IMAGE_SGLANG)}"
ROOT="$(need YAM_IMAGE_ROOT)"; SG="$(need YAM_SGLANG_ROOT)"
DRAFT="$(env_get YAM_SGLANG_DRAFT_ARGS)"   # speculative draft model arguments, if any
NAME="${NAME:-yam-sglang}"
GPU="${GPU:-1}"
PORT="${PORT:-8221}"      # first host port
ROBOTS="${ROBOTS:-4}"     # robot slots (ports) in this container
LAST=$((PORT + ROBOTS - 1)); CLAST=$((8202 + ROBOTS - 1))
if sudo docker container inspect "$NAME" > /dev/null 2>&1; then
  echo "$NAME: exists ($(sudo docker inspect -f '{{.State.Status}}' "$NAME"))"; exit 0
fi
sudo docker run -d --name "$NAME" --restart unless-stopped --gpus "\"device=${GPU}\"" --shm-size=16g \
  -p "127.0.0.1:${PORT}-${LAST}:8202-${CLAST}" \
  -v "$DIR/sglang/manifest.json:$ROOT/envs/sglang/patches/manifest.json:ro" \
  -v "$DIR/sglang/sitecustomize.py:$SG/overlay/sitecustomize.py:ro" \
  -v "$DIR/sglang/sitecustomize_orig.py:$SG/overlay/sitecustomize_orig.py:ro" \
  -v yam-sglang-cache:/opt/cache -v yam-sglang-home:/opt/home \
  "$IMAGE" --host 0.0.0.0 --max-clients "$ROBOTS" --max-context-tokens 16384 --quantization fp8 \
  --prefill-graph breakable --yam-ports "8202-${CLAST}" --engine-json '{"enable_mixed_chunk": true}' \
  $DRAFT --no-ws > /dev/null
echo "$NAME: started on GPU $GPU, robot ports 127.0.0.1:${PORT}-${LAST} (first start on a new cache: ~12 min)"

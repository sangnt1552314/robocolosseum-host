# Shared paths for serving on this H100 server (sourced by the scripts in this folder).
# Everything (code, conda envs, checkpoints, caches, logs) lives under $TANSANG_ROOT.
# No queue: scripts run directly on the GPUs picked by start.sh.

export TANSANG_ROOT=/home/minghui/tansang
export HOST_ROOT="$TANSANG_ROOT/robocolosseum-host"
export INFER_DIR="nebius_remote_inference"               # relative to $HOST_ROOT
export INFER_ENV_FILE="$HOST_ROOT/$INFER_DIR/.env"        # git-ignored: TS_AUTHKEY, HF_TOKEN, ...
export PROJECTS_ROOT="$TANSANG_ROOT/projects"             # upstream source checkouts
export TOOLS_ROOT="$TANSANG_ROOT/tools"                   # tailscale, ngrok, cloudflared binaries
export LOG_ROOT="$TANSANG_ROOT/logs/$INFER_DIR"
export G05_ASSETS="$TANSANG_ROOT/cache/G05-e312be81"       # OpenGalaxea/G05 at the revision the configs pin

# Conda envs are prefixes under $ENVS_ROOT (built by setup.sh with /home/minghui/miniconda3).
export CONDA_ROOT=/home/minghui/miniconda3
export ENVS_ROOT="$TANSANG_ROOT/envs"
export TOOLS_ENV="$ENVS_ROOT/tools"               # uv + hf CLI
export LEROBOT_ENV="$ENVS_ROOT/lerobot-v0.6.1"    # molmoact2, groot
export PI05_ENV="$ENVS_ROOT/colosseum-pi05"       # LeRobot b6ec006 + hqfang/pi05-so100_101 patch
export LINGBOT_ENV="$ENVS_ROOT/lingbot-vla-v2"    # projects/lingbot-vla-v2 @ be969b8
export G05_ENV="$ENVS_ROOT/g05"                   # projects/GalaxeaVLA @ 89f2322 (uv.lock)
export SAM3_ENV="$ENVS_ROOT/sam3"                 # SAM3 segmentation server for CaP-X LLMs
export QWEN_ENV="$ENVS_ROOT/vllm-qwen4"           # vLLM (nightly @ QWEN_VLLM_SHA) for the LLM agent
export PRAXIS_ENV="$ENVS_ROOT/praxis"             # projects/praxis-1-oss @ 2042edf, torch 2.13 + CUDA 13
export OPTIMIST_ENV="$ENVS_ROOT/optimist"         # projects/Optimist @ 2cb8a0e, optimist-robotics (JAX + CUDA 13)
export OPTIMIST_CACHE="$TANSANG_ROOT/cache/optimist"  # converted LTX-2.5 assets (scripts.release.ltx_assets)

export PATH="$TOOLS_ENV/bin:$PATH"
# Ignore ~/.local/lib/python3.*: it has huggingface_hub 2.x (from the user-wide hf CLI), which
# would shadow each env's own pinned copy.
export PYTHONNOUSERSITE=1
export UV_CACHE_DIR="$TANSANG_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$TANSANG_ROOT/python"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export PIP_CACHE_DIR="$TANSANG_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$TANSANG_ROOT/cache/conda-pkgs"

export HF_HOME="$TANSANG_ROOT/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export MODELSCOPE_CACHE="$TANSANG_ROOT/cache/modelscope"
# LLM agent endpoint (scripts/start_llm.sh): OpenAI-compatible vLLM server, outside the VLA port ranges
# (9101-9130 here, 9201-9230 for the laptop relays) and never 9107. Praxis (README) is outside
# them too: 9160 here, relay 9260 (9217 is a local GR00T worker in the Policy Server examples).
# The API key server (scripts/start_keys.sh, node tsang-key-network) uses 9170.
export QWEN_REPO="Qwen/Qwen4-35B-A3B-FP8"
export QWEN_REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
export QWEN_SERVED_NAME="qwen4-35b-a3b"
export QWEN_PORT="${QWEN_PORT:-9150}"
export QWEN_GPU_MEM="${QWEN_GPU_MEM:-0.65}"   # vLLM --gpu-memory-utilization: ~52 GB, 4 stations at 64k
export QWEN_MAX_SEQS="${QWEN_MAX_SEQS:-16}"    # vLLM --max-num-seqs: requests running at once
export QWEN_DATA="${QWEN_DATA:-$LOG_ROOT/llm/qwen/data}"   # recorded calls (scripts/llm_logger.py)
# No vLLM release supports qwen4_moe yet (v0.35.0 lacks it and the qwen4 parsers): pin the nightly commit.
export QWEN_VLLM_SHA=e375d68183e870ae454554df4683c7ed0faaa8fe   # vllm 0.35.0rc1.dev600+ge375d6818
export SAM3_CKPT="$MODELSCOPE_CACHE/models/facebook/sam3/sam3.pt"
export TMPDIR="$TANSANG_ROOT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TRITON_CACHE_DIR="$TANSANG_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$TANSANG_ROOT/cache/inductor"
export TORCH_HOME="$TANSANG_ROOT/cache/torch"
export XDG_CACHE_HOME="$TANSANG_ROOT/cache/xdg"
export MPLCONFIGDIR="$TANSANG_ROOT/cache/matplotlib"

mkdir -p "$TMPDIR" "$LOG_ROOT" "$HF_HUB_CACHE" "$TORCH_HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" \
         "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$PROJECTS_ROOT" "$TOOLS_ROOT" "$ENVS_ROOT"

# First model port per embodiment (same as NSCC/Hopper, so run_nscc_eval.sh and the relays work).
base_port() {  # base_port <robot>
    case "$1" in
        so101)  echo 9101 ;;
        yam)    echo 9111 ;;
        franka) echo 9121 ;;
        *) echo "ERROR: unknown embodiment '$1' (so101, yam, franka)" >&2; return 1 ;;
    esac
}

# Default model lists (and port order) per embodiment, as on NSCC.
default_models() {  # default_models <robot>
    case "$1" in
        so101)  echo molmoact2:pi05:groot:g05:lingbot:sam3 ;;
        yam)    echo molmoact2:pi05:groot:lingbot:g05:sam3 ;;
        franka) echo molmoact2 ;;
    esac
}

# GPU memory per server in MiB (measured steady state + ~0.5 GB CUDA context), used by start.sh to
# place models. so101 needs ~81 GB, yam ~76 GB.
model_mem_mib() {  # model_mem_mib <robot> <family>
    case "$1/$2" in
        */molmoact2) echo 13300 ;;
        so101/pi05)  echo 18000 ;;
        */pi05)      echo 10800 ;;
        */groot)     echo 14800 ;;
        so101/g05)   echo 18000 ;;
        */g05)       echo 19000 ;;
        */lingbot)   echo 14000 ;;
        */sam3)      echo 4500 ;;
        */praxis)    echo 68000 ;;   # measured 62.4 GB loaded, 66.5 GB peak under /act (H100)
        */optimist)  echo 78000 ;;   # JAX preallocates 92% of an H100 (serve.sh): 75.3 GB measured
        *)           echo 16000 ;;
    esac
}

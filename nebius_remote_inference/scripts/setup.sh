#!/bin/bash
# One-time setup on this server (needs internet). Idempotent: rerun any step that fails.
# Everything goes under /home/minghui/tansang (see env.sh). Envs are conda prefixes made with
# /home/minghui/miniconda3; packages are installed with uv (from the `tools` env) for speed.
#
#   bash nebius_remote_inference/scripts/setup.sh [all|tools|repos|lerobot|pi05|lingbot|g05|sam3|qwen|praxis|optimist|models|tailscale|check ...]
#
#   tools      conda env with uv + hf CLI
#   repos      GalaxeaVLA @ 89f2322 and lingbot-vla-v2 @ be969b8 -> $PROJECTS_ROOT
#   lerobot    LeRobot v0.6.1 (molmoact2 + groot)
#   pi05       LeRobot b6ec006 + the patch shipped with hqfang/pi05-so100_101 (needs `models` first)
#   lingbot    lingbot-vla-v2 env (its tools/create_train_env.sh recipe, as a prefix env)
#   g05        GalaxeaVLA env from its uv.lock
#   sam3       SAM3 server for CaP-X LLMs + sam3.pt (accepting Meta's SAM License)
#   qwen       vLLM env for the LLM agent (scripts/start_llm.sh) + $QWEN_REPO @ $QWEN_REV
#   praxis     praxis-1-oss @ 2042edf + the Menagerie YAM model -> $PROJECTS_ROOT, and the praxis env
#              (torch 2.13 + CUDA 13; causal-conv1d is built with nvcc from $PRAXIS_CUDA_HOME)
#   optimist   Optimist @ 2cb8a0e -> $PROJECTS_ROOT, the optimist env (optimist-robotics, JAX + CUDA 13),
#              and CMU-AIRe/Optimist + LTX-2.5 (both gated: HF_TOKEN) prepared into $OPTIMIST_CACHE
#   models     pinned checkpoints -> $HF_HUB_CACHE and $G05_ASSETS. Private/gated repos need
#              HF_TOKEN (env var or nebius_remote_inference/.env); without it they are skipped.
#   tailscale  tailscale + tailscaled binaries -> $TOOLS_ROOT/tailscale
#   check      report anything missing that the configs or envs need
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PI05_SO101_REV=d3204e03ae84d232e2493a933fd460515904eb58
LEROBOT_PI05_SHA=b6ec0060779550c0a157ae34feb89e0cf86012a8
LINGBOT_SHA=be969b8fd117fb70550c5d4bf4bc328211b5b1b6
G05_SHA=89f2322b4ad016e192437adc1a2c253b05bab246
G05_REV=e312be81e90c56a55bcb26b57429bd39a335b449
TAILSCALE_VERSION=1.104.5
SAM3_SERVER_SHA=300234cfa353ff00df950dc31ef41eadff747c58   # RoboColosseum/robocolosseum-policy-server
PRAXIS_SHA=2042edf6f5512294f9242636ee1ce235153b96f0        # github.com/runwayml/praxis-1-oss
PRAXIS_YAM_REV=b72c4bbc0430d40ef9bc26c49ae6d9773298ee07
WAN22_REV=921dbaf3f1674a56f47e83fb80a34bac8a8f203e         # Wan-AI/Wan2.2-TI2V-5B (Wan2.2_VAE.pth only)
QWEN35_2B_REV=15852e8c16360a2fea060d615a32b45270f8a8fc     # Qwen/Qwen3.5-2B (Praxis text encoder)
MENAGERIE_SHA=62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35     # praxis_sim.assets.MENAGERIE_COMMIT
PRAXIS_CUDA_HOME=${PRAXIS_CUDA_HOME:-/usr/local/cuda-13.0}  # nvcc is not on PATH here
OPTIMIST_SHA=2cb8a0e5218f596976bb534ec1f05a34437a6fd2      # github.com/MaxSobolMark/Optimist
OPTIMIST_REV=6670ff0ff292b6f6ed653d32a97a7099605aa971      # CMU-AIRe/Optimist (gated, 72.2 GB)
FLASH_ATTN_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

CONDA="$CONDA_ROOT/bin/conda"
mkenv() {  # mkenv <prefix> <python version>
    [ -x "$1/bin/python" ] || "$CONDA" create -y -q -p "$1" "python=$2" pip
}
upip() {  # upip <prefix> <uv pip install args...>
    local p=$1; shift
    uv pip install -p "$p/bin/python" "$@"
}
# Every serving env also needs what colosseum_server.py + src/robocolosseum import.
server_deps() { upip "$1" pyyaml numpy safetensors; }

load_hf_token() {
    if [ -z "${HF_TOKEN:-}" ] && [ -f "$INFER_ENV_FILE" ]; then
        HF_TOKEN=$(grep -E '^HF_TOKEN=' "$INFER_ENV_FILE" | cut -d= -f2- | tr -d "\"'" || true)
    fi
    if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; fi
}

step_tools() {
    mkenv "$TOOLS_ENV" 3.12
    "$TOOLS_ENV/bin/pip" install -q -U uv huggingface_hub
    uv --version
}

step_repos() {
    local name url sha
    for spec in "GalaxeaVLA https://github.com/OpenGalaxea/GalaxeaVLA.git $G05_SHA" \
                "lingbot-vla-v2 https://github.com/Robbyant/lingbot-vla-v2.git $LINGBOT_SHA"; do
        read -r name url sha <<< "$spec"
        [ -d "$PROJECTS_ROOT/$name/.git" ] || git clone -q "$url" "$PROJECTS_ROOT/$name"
        git -C "$PROJECTS_ROOT/$name" checkout -q "$sha"
        echo "$name @ $(git -C "$PROJECTS_ROOT/$name" rev-parse --short HEAD)"
    done
}

step_lerobot() {
    mkenv "$LEROBOT_ENV" 3.12
    # huggingface-hub<2: transformers 5.5 refuses hub 2.x at import time, though its metadata allows it.
    upip "$LEROBOT_ENV" --torch-backend cu128 "lerobot[groot,molmoact2]==0.6.1" "huggingface-hub<2"
    server_deps "$LEROBOT_ENV"
    "$LEROBOT_ENV/bin/python" -c "import torch, transformers, lerobot; \
from lerobot.policies.groot.modeling_groot import GrootPolicy; \
print('lerobot', lerobot.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
}

step_pi05() {
    local dst="$PROJECTS_ROOT/lerobot-pi05-so101"
    local patch="$HF_HUB_CACHE/models--hqfang--pi05-so100_101/snapshots/$PI05_SO101_REV/code/lerobot.patch"
    [ -f "$patch" ] || { echo "ERROR: $patch not found; run the models step first." >&2; exit 1; }
    [ -d "$dst/.git" ] || git clone -q --filter=blob:none https://github.com/huggingface/lerobot.git "$dst"
    git -C "$dst" checkout -q "$LEROBOT_PI05_SHA"
    if git -C "$dst" diff --quiet; then git -C "$dst" apply "$patch"; fi
    mkenv "$PI05_ENV" 3.12
    upip "$PI05_ENV" --torch-backend cu128 -e "$dst[pi]"
    server_deps "$PI05_ENV"
    "$PI05_ENV/bin/python" -c "import torch, lerobot; from lerobot.policies.pi05.modeling_pi05 import PI05Policy; \
print('lerobot', lerobot.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
}

step_lingbot() {
    # Same recipe as lingbot-vla-v2/tools/create_train_env.sh, but as a prefix env under $ENVS_ROOT.
    local repo="$PROJECTS_ROOT/lingbot-vla-v2" e="$LINGBOT_ENV"
    mkenv "$e" 3.12
    local core=(torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 torchdata==0.11.0 torchcodec==0.6.0)
    upip "$e" --torch-backend cu128 "${core[@]}" -r "$repo/requirements.txt"
    # The depth requirements conflict with requirements.txt (mlflow wants pyarrow<20, plyfile numpy>=2);
    # the upstream script installs them on top with pip anyway. Do the same without their deps, and
    # leave out mlflow (training logger only).
    grep -vE '^(mlflow|\s*$)' "$repo/requirements-depth.txt" > "$TMPDIR/lingbot-depth-reqs.txt"
    upip "$e" --no-deps -r "$TMPDIR/lingbot-depth-reqs.txt"
    upip "$e" --no-deps numpydantic==1.9.0 "$FLASH_ATTN_WHEEL" \
        "lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz"
    upip "$e" --no-deps -e "$repo" -e "$repo/lingbotvla/models/vla/vision_models/lingbot-depth" \
        -e "$repo/lingbotvla/models/vla/vision_models/MoGe"
    "$e/bin/python" - <<PY
import site; from pathlib import Path
Path(site.getsitepackages()[0], "stablevla_local_depth.pth").write_text(
    "$repo/lingbotvla/models/vla/vision_models/morgbd_clean/3rd/utils3d\n")
PY
    # Restore the repo's pinned stack after the extra packages above.
    upip "$e" --torch-backend cu128 "${core[@]}" -r "$repo/requirements.txt"
    server_deps "$e"
    "$e/bin/python" -c "import torch, flash_attn, transformers, lingbotvla; \
print('torch', torch.__version__, torch.cuda.is_available(), 'transformers', transformers.__version__)"
}

step_g05() {
    local repo="$PROJECTS_ROOT/GalaxeaVLA"
    mkenv "$ENVS_ROOT/py310" 3.10
    # uv sync builds $G05_ENV straight from the repo's lock file.
    ( cd "$repo" && UV_PROJECT_ENVIRONMENT="$G05_ENV" uv sync --frozen --python "$ENVS_ROOT/py310/bin/python" \
          --index-strategy unsafe-best-match )
    server_deps "$G05_ENV"
    "$G05_ENV/bin/python" -c "import torch, g05; print('torch', torch.__version__, torch.cuda.is_available())"
}

step_sam3() {
    mkenv "$SAM3_ENV" 3.10
    upip "$SAM3_ENV" --torch-backend cu128 \
        "inspect-robots-sam3-server @ git+https://github.com/RoboColosseum/robocolosseum-policy-server.git@$SAM3_SERVER_SHA#subdirectory=servers/sam3"
    mkdir -p "$(dirname "$SAM3_CKPT")"
    # sam3_server.modelscope_download gets 403 from the ModelScope API here; the file URL works with curl
    # (resumable). Alternative with an approved HF token: hf download facebook/sam3 sam3.pt.
    if [ ! -s "$SAM3_CKPT" ]; then
        curl -fL -C - --retry 5 -o "$SAM3_CKPT.part" \
            "https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt"
        mv "$SAM3_CKPT.part" "$SAM3_CKPT"
    fi
    [ -s "$SAM3_CKPT" ] || { echo "ERROR: $SAM3_CKPT is missing or empty after the download" >&2; exit 1; }
    "$SAM3_ENV/bin/python" -c "import torch, sam3, sam3_server.server; print('sam3_server ok, torch', torch.__version__)"
}

step_qwen() {
    mkenv "$QWEN_ENV" 3.12
    # The per-commit wheel index keeps the nightly reproducible; torch etc. come from PyPI.
    upip "$QWEN_ENV" --torch-backend auto \
        --extra-index-url "https://wheels.vllm.ai/$QWEN_VLLM_SHA" "vllm==0.35.0rc1.dev600+ge375d6818" tiktoken \
        pillow-jxl-plugin zstandard   # for scripts/llm_logger.py
    load_hf_token
    HF_XET_HIGH_PERFORMANCE=1 "$TOOLS_ENV/bin/hf" download "$QWEN_REPO" --revision "$QWEN_REV" > /dev/null
    echo "ok $QWEN_REPO @ $QWEN_REV ($(du -shL "$HF_HUB_CACHE/models--${QWEN_REPO//\//--}/snapshots/$QWEN_REV" | cut -f1))"
    "$QWEN_ENV/bin/python" -c "import torch, vllm, transformers, pillow_jxl, zstandard; \
from vllm.reasoning import ReasoningParserManager; from vllm.tool_parsers import ToolParserManager; \
ReasoningParserManager.get_reasoning_parser('qwen4'); ToolParserManager.get_tool_parser('qwen4'); \
print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
}

step_praxis() {
    local repo="$PROJECTS_ROOT/praxis-1-oss" menagerie="$PROJECTS_ROOT/mujoco_menagerie" e="$PRAXIS_ENV"
    [ -d "$repo/.git" ] || git clone -q --filter=blob:none https://github.com/runwayml/praxis-1-oss.git "$repo"
    git -C "$repo" checkout -q "$PRAXIS_SHA"
    # The I2RT YAM model of Runway's rig (praxis_sim.yam_scene), for the adapter's FK/IK.
    if [ ! -d "$menagerie/.git" ]; then
        git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$menagerie"
        git -C "$menagerie" sparse-checkout set i2rt_yam
    fi
    git -C "$menagerie" checkout -q "$MENAGERIE_SHA"
    [ -x "$PRAXIS_CUDA_HOME/bin/nvcc" ] || { echo "ERROR: no nvcc in $PRAXIS_CUDA_HOME/bin (set PRAXIS_CUDA_HOME to a CUDA 13 toolkit)" >&2; exit 1; }

    # Upstream README "Install", as a prefix env.
    mkenv "$e" 3.12
    upip "$e" torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
    upip "$e" packaging ninja wheel setuptools
    # No causal-conv1d wheel exists for torch 2.13: build it with nvcc.
    CUDA_HOME="$PRAXIS_CUDA_HOME" PATH="$PRAXIS_CUDA_HOME/bin:$PATH" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16 \
        uv pip install -p "$e/bin/python" --no-build-isolation --no-cache causal-conv1d==1.6.1
    upip "$e" -e "$repo[kernels,sim]"                 # sim: praxis-sim, which brings mujoco
    upip "$e" "flash-attn-4[cu13]==4.0.0b36"          # the checkpoint asks for the flash attention backend
    server_deps "$e"
    upip "$e" --no-deps nvidia-cudnn-cu13==9.24.0.43  # after every install that resolves torch
    "$e/bin/python" -c "import torch, causal_conv1d_cuda, flash_attn.cute, mujoco, praxis.pipeline; \
print('praxis ok, torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
}

step_optimist() {
    local repo="$PROJECTS_ROOT/Optimist" e="$OPTIMIST_ENV"
    [ -d "$repo/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --filter=blob:none https://github.com/MaxSobolMark/Optimist.git "$repo"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" checkout -q "$OPTIMIST_SHA"
    # Upstream docs/release/lerobot.md: the inference wheel, built from the checkout.
    mkenv "$e" 3.12
    upip "$e" "$repo/scripts/release/inference[cuda]"
    server_deps "$e"
    # CPU only: a CUDA backend would preallocate memory on every visible GPU, including busy ones.
    JAX_PLATFORMS=cpu "$e/bin/python" -c "import jax, optimist.inference.runtime, apps.planner_harness.rig_client.state_bridge; \
print('optimist ok, jax', jax.__version__)"
    # Download the package and LTX-2.5 files (gated) and convert LTX once, on the CPU, as upstream's launcher does.
    load_hf_token
    mkdir -p "$OPTIMIST_CACHE"
    (cd "$HOST_ROOT" && JAX_PLATFORMS=cpu HF_XET_HIGH_PERFORMANCE=1 "$e/bin/python" -m scripts.release.launch \
        CMU-AIRe/Optimist --revision "$OPTIMIST_REV" --cache-dir "$OPTIMIST_CACHE" --prepare-only)
}

step_models() {
    load_hf_token
    export HF_XET_HIGH_PERFORMANCE=1
    local skipped=()
    dl() {  # dl <private|public> <repo> <args...>
        local kind=$1 repo=$2; shift 2
        if [ "$kind" = private ] && [ -z "${HF_TOKEN:-}" ]; then skipped+=("$repo"); return 0; fi
        "$TOOLS_ENV/bin/hf" download "$repo" "$@" > /dev/null && echo "ok $repo" || { echo "FAILED $repo" >&2; skipped+=("$repo"); }
    }
    dl public  allenai/MolmoAct2-SO100_101 --revision 152569fe57914d97be91055800035f54e250d009
    dl public  allenai/MolmoAct2-BimanualYAM --revision 8dcbed66f2380e4393189c303ea72488eb9e63c2
    dl public  hqfang/pi05-so100_101 --revision "$PI05_SO101_REV"
    dl public  NUSMAGIC/pi05-MolmoAct2-YAM --revision 2f28d00ac28c543626f5a4f579a3da09bee4a4ed
    dl public  hqfang/groot-so100_101 --revision f5e17af8948a647e4c23186a27927bf73d6d784e
    dl public  NUSMAGIC/GR00T-N1.7-MolmoAct2-YAM --revision 5ba9c403bdb962b88c39f843da536eb8370b61b2
    dl public  helen9975/lingbot-vla-v2-6b-molmoact2-yam --revision af7529f2ea27ff6e77911a98f86c40cfb75d229e
    dl private RoboColosseum/LingBot-MolmoAct2-So101 --revision af0bbb684bf0579d1c4ba19cfd11b8ebd0de1e18 \
        --exclude "checkpoint-90000/*" --exclude "checkpoint-100000/finetune_assets/so100_robots/*"
    dl private RoboColosseum/G05-MolmoAct2-YAM --revision 26c91270ce33325a29990b3ff7ea7a4b47bd4ec1
    # Base models and tokenizers. Qwen3-VL is used for its processor files only.
    dl public  nvidia/GR00T-N1.7-3B --revision 2fc962b973bccdd5d8ce4f67cc63b264d6886495
    dl private google/paligemma-3b-pt-224 --revision 35e4f46485b4d07967e7e9935bc3786aad50687c   # gated
    dl public  Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --exclude "*.safetensors"
    dl public  Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --exclude "*.safetensors"
    mkdir -p "$G05_ASSETS"
    dl private OpenGalaxea/G05 --revision "$G05_REV" --local-dir "$G05_ASSETS" \
        --include "g05-so101/*" --include "action_tokenizer.pt" --include "qwen3_5_2b_base_processor/*"   # gated
    # praxis (yam): the checkpoint (gated, 54.4 GB), its VAE and its text encoder.
    dl private runwayml/praxis-1-yam --revision "$PRAXIS_YAM_REV"   # gated
    dl public  Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision "$WAN22_REV"
    dl public  Qwen/Qwen3.5-2B --revision "$QWEN35_2B_REV"
    if [ ${#skipped[@]} -gt 0 ]; then
        echo "NOT downloaded (set HF_TOKEN in $INFER_ENV_FILE, accept the gates, rerun 'setup.sh models'):"
        printf '  %s\n' "${skipped[@]}"
    fi
}

step_tailscale() {
    local name="tailscale_${TAILSCALE_VERSION}_amd64"
    mkdir -p "$TOOLS_ROOT/tailscale"
    curl -fsSL "https://pkgs.tailscale.com/stable/$name.tgz" \
        | tar -xz --strip-components=1 -C "$TOOLS_ROOT/tailscale" "$name/tailscale" "$name/tailscaled"
    "$TOOLS_ROOT/tailscale/tailscale" version | head -1
}

step_check() {
    local missing=0 path
    for path in "$LEROBOT_ENV/bin/python" "$PI05_ENV/bin/python" "$LINGBOT_ENV/bin/python" "$G05_ENV/bin/python" \
                "$SAM3_ENV/bin/python" "$SAM3_CKPT" "$TOOLS_ROOT/tailscale/tailscaled" "$PRAXIS_ENV/bin/python" "$OPTIMIST_ENV/bin/python" \
                "$QWEN_ENV/bin/vllm" "$HF_HUB_CACHE/models--${QWEN_REPO//\//--}/snapshots/$QWEN_REV/config.json"; do
        [ -e "$path" ] || { echo "MISSING $path"; missing=$((missing + 1)); }
    done
    while read -r path; do
        [ -e "$path" ] || { echo "MISSING $path"; missing=$((missing + 1)); }
    done < <(grep -hvE '^\s*#' "$HOST_ROOT/$INFER_DIR"/configs/{so101,yam}/*.yaml | grep -oE "$TANSANG_ROOT/[^ ]+" | sort -u)
    { [ -s "$INFER_ENV_FILE" ] && grep -q '^TS_AUTHKEY=.' "$INFER_ENV_FILE"; } || echo "NOTE: TS_AUTHKEY is not set in $INFER_ENV_FILE yet"
    echo "check: $missing missing"
    [ "$missing" -eq 0 ]
}

STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(all)
if [ "${STEPS[0]}" = all ]; then
    STEPS=(tools repos models lerobot pi05 lingbot g05 sam3 qwen tailscale praxis optimist check)
fi
for s in "${STEPS[@]}"; do
    echo "==================== setup: $s ===================="
    "step_$s"
done
echo "Setup done: ${STEPS[*]}"

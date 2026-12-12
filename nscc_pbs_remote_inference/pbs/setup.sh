#!/bin/bash
# One-time setup for serving on NSCC (login node: needs internet, no GPU). Idempotent: rerun any
# step that fails. Reuses the venvs and repos built by robocolosseum-training/scripts/nscc/setup_envs.sh
# and adds only what inference needs. HF_TOKEN comes from the environment, this folder's .env or the
# training repo's .env.
#
#   bash nscc_pbs_remote_inference/pbs/setup.sh [all|models|pi05|praxis|tailscale|check ...]
#
#   models     pinned inference checkpoints -> $HF_HUB_CACHE, and the pinned G05 assets -> $G05_ASSETS
#   pi05       colosseum-pi05 venv: LeRobot b6ec006 + the patch shipped with hqfang/pi05-so100_101
#   praxis     runwayml/praxis-1-yam (gated: accept its terms with the HF_TOKEN account) and its VAE and
#              text encoder, the colosseum-praxis venv (praxis-1-oss, torch 2.13 + CUDA 13; needs nvcc 13)
#              and the Menagerie YAM model for the adapter's FK/IK
#   tailscale  tailscale + tailscaled binaries -> $TOOLS_ROOT/tailscale
#   check      report any venv or path named in the so101 and yam configs that is missing
#
# franka is not downloaded by default. To serve it, download allenai/MolmoAct2-DROID at the revision
# in configs/franka/molmoact2.yaml.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PI05_SO101_REV=d3204e03ae84d232e2493a933fd460515904eb58
LEROBOT_PI05_SHA=b6ec0060779550c0a157ae34feb89e0cf86012a8
TAILSCALE_VERSION=1.104.5
G05_REV=e312be81e90c56a55bcb26b57429bd39a335b449
PRAXIS_SHA=2042edf6f5512294f9242636ee1ce235153b96f0        # github.com/runwayml/praxis-1-oss
PRAXIS_YAM_REV=b72c4bbc0430d40ef9bc26c49ae6d9773298ee07
WAN22_REV=921dbaf3f1674a56f47e83fb80a34bac8a8f203e         # Wan-AI/Wan2.2-TI2V-5B (Wan2.2_VAE.pth only)
QWEN35_2B_REV=15852e8c16360a2fea060d615a32b45270f8a8fc     # Qwen/Qwen3.5-2B (Praxis text encoder)
MENAGERIE_SHA=62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35     # praxis_sim.assets.MENAGERIE_COMMIT

load_hf_token() {
    local env_file
    for env_file in "$INFER_ENV_FILE" "$TANSANG_ROOT/projects/robocolosseum-training/.env"; do
        if [ -z "${HF_TOKEN:-}" ] && [ -f "$env_file" ]; then
            HF_TOKEN=$(grep -E '^HF_TOKEN=' "$env_file" | cut -d= -f2- | tr -d "\"'" || true)
        fi
    done
    export HF_TOKEN="${HF_TOKEN:?HF_TOKEN not found: the RoboColosseum repos are private}"
}

step_models() {
    load_hf_token
    export HF_XET_HIGH_PERFORMANCE=1
    local hf="$VENVS_ROOT/hftools/bin/hf"

    "$hf" download allenai/MolmoAct2-SO100_101 --revision 152569fe57914d97be91055800035f54e250d009
    "$hf" download allenai/MolmoAct2-BimanualYAM --revision 8dcbed66f2380e4393189c303ea72488eb9e63c2
    "$hf" download hqfang/pi05-so100_101 --revision "$PI05_SO101_REV"
    "$hf" download NUSMAGIC/pi05-MolmoAct2-YAM --revision 2f28d00ac28c543626f5a4f579a3da09bee4a4ed
    "$hf" download hqfang/groot-so100_101 --revision f5e17af8948a647e4c23186a27927bf73d6d784e
    "$hf" download NUSMAGIC/GR00T-N1.7-MolmoAct2-YAM --revision 5ba9c403bdb962b88c39f843da536eb8370b61b2
    "$hf" download helen9975/lingbot-vla-v2-6b-molmoact2-yam --revision af7529f2ea27ff6e77911a98f86c40cfb75d229e
    "$hf" download RoboColosseum/LingBot-MolmoAct2-So101 --revision af0bbb684bf0579d1c4ba19cfd11b8ebd0de1e18 \
        --exclude "checkpoint-90000/*" \
        --exclude "checkpoint-100000/finetune_assets/so100_robots/*"   # training only, 1215 files
    "$hf" download RoboColosseum/G05-MolmoAct2-YAM --revision 26c91270ce33325a29990b3ff7ea7a4b47bd4ec1

    # Base models and tokenizers. Qwen3-VL is used for its processor files only.
    "$hf" download nvidia/GR00T-N1.7-3B --revision 2fc962b973bccdd5d8ce4f67cc63b264d6886495
    "$hf" download google/paligemma-3b-pt-224 --revision 35e4f46485b4d07967e7e9935bc3786aad50687c
    "$hf" download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
        --exclude "*.safetensors"
    "$hf" download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
        --exclude "*.safetensors"

    # Pinned to the revision the configs name, and kept apart from training's projects/GalaxeaVLA/checkpoints.
    mkdir -p "$G05_ASSETS"
    "$hf" download OpenGalaxea/G05 --revision "$G05_REV" --local-dir "$G05_ASSETS" \
        --include "g05-so101/*" --include "action_tokenizer.pt" --include "qwen3_5_2b_base_processor/*"
}

step_pi05() {
    local dst="$DATA_ROOT/deps/lerobot-pi05-so101"
    local patch="$HF_HUB_CACHE/models--hqfang--pi05-so100_101/snapshots/$PI05_SO101_REV/code/lerobot.patch"
    [ -f "$patch" ] || { echo "ERROR: $patch not found; run the models step first." >&2; exit 1; }

    # Everything this step writes stays on /data: this venv is tens of thousands of files, and
    # scratch has a file-count limit.
    local UV_CACHE_DIR="$DATA_ROOT/cache/uv" TMPDIR="$DATA_ROOT/tmp"
    export UV_CACHE_DIR TMPDIR PYTHONDONTWRITEBYTECODE=1
    mkdir -p "$(dirname "$dst")" "$(dirname "$PI05_VENV")" "$UV_CACHE_DIR" "$TMPDIR"
    [ -d "$dst/.git" ] || git clone --filter=blob:none https://github.com/huggingface/lerobot.git "$dst"
    git -C "$dst" checkout -q "$LEROBOT_PI05_SHA"
    if git -C "$dst" diff --quiet; then
        git -C "$dst" apply "$patch"
    fi

    [ -x "$PI05_VENV/bin/python" ] || uv venv -q -p 3.12 "$PI05_VENV"
    uv pip install -p "$PI05_VENV" --torch-backend cu128 -e "$dst[pi]"
    # As in training: the +cu128 torchcodec wheel needs NVIDIA NPP, which no venv here ships.
    local v
    v="$("$PI05_VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("torchcodec").split("+")[0])' 2>/dev/null || true)"
    if [ -n "$v" ]; then
        uv pip install -p "$PI05_VENV" --index-url https://pypi.org/simple --no-deps --reinstall "torchcodec==$v"
    fi
    "$PI05_VENV/bin/python" -c "import torch, lerobot; from lerobot.policies.pi05.modeling_pi05 import PI05Policy; \
print('lerobot', lerobot.__version__, 'torch', torch.__version__, torch.version.cuda)"
}

step_praxis() {
    load_hf_token
    export HF_XET_HIGH_PERFORMANCE=1
    local hf="$VENVS_ROOT/hftools/bin/hf"
    "$hf" download runwayml/praxis-1-yam --revision "$PRAXIS_YAM_REV"
    "$hf" download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision "$WAN22_REV"
    "$hf" download Qwen/Qwen3.5-2B --revision "$QWEN35_2B_REV"
    (cd "$HF_HUB_CACHE/models--runwayml--praxis-1-yam/snapshots/$PRAXIS_YAM_REV" \
        && sha256sum -c --quiet SHA256SUMS && echo "praxis-1-yam checkpoint OK")

    local src="$DATA_ROOT/deps/praxis-1-oss" menagerie="$DATA_ROOT/deps/mujoco_menagerie"
    local UV_CACHE_DIR="$DATA_ROOT/cache/uv" TMPDIR="$DATA_ROOT/tmp"
    export UV_CACHE_DIR TMPDIR PYTHONDONTWRITEBYTECODE=1
    mkdir -p "$DATA_ROOT/deps" "$(dirname "$PRAXIS_VENV")" "$UV_CACHE_DIR" "$TMPDIR"
    [ -d "$src/.git" ] || git clone --filter=blob:none https://github.com/runwayml/praxis-1-oss.git "$src"
    git -C "$src" checkout -q "$PRAXIS_SHA"
    # The I2RT YAM model of Runway's rig (praxis_sim.yam_scene), for the adapter's FK/IK.
    if [ ! -d "$menagerie/.git" ]; then
        git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$menagerie"
        git -C "$menagerie" sparse-checkout set i2rt_yam
    fi
    git -C "$menagerie" checkout -q "$MENAGERIE_SHA"

    # Upstream README "Install": there is no causal-conv1d wheel for torch 2.13, so it builds with nvcc.
    nvcc --version 2>/dev/null | grep -q 'release 13\.' \
        || { echo "ERROR: causal-conv1d needs nvcc from a CUDA 13 toolkit on PATH (e.g. module load cuda)" >&2; exit 1; }
    [ -x "$PRAXIS_VENV/bin/python" ] || uv venv -q -p 3.12 "$PRAXIS_VENV"
    uv pip install -p "$PRAXIS_VENV" torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
    uv pip install -p "$PRAXIS_VENV" packaging ninja wheel
    CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16 \
        uv pip install -p "$PRAXIS_VENV" --no-build-isolation --no-cache causal-conv1d==1.6.1
    uv pip install -p "$PRAXIS_VENV" -e "$src[kernels,sim]"   # sim: praxis-sim, which brings mujoco
    uv pip install -p "$PRAXIS_VENV" "flash-attn-4[cu13]==4.0.0b36"   # the checkpoint asks for the flash backend
    uv pip install -p "$PRAXIS_VENV" --no-deps nvidia-cudnn-cu13==9.24.0.43   # after every install that resolves torch
    "$PRAXIS_VENV/bin/python" -c "import torch, causal_conv1d_cuda, mujoco; \
print('torch', torch.__version__, torch.version.cuda, 'causal-conv1d OK, mujoco', mujoco.__version__)"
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
    for path in "$LEROBOT_VENV/bin/python" "$LINGBOT_VENV/bin/python" "$G05_VENV/bin/python" "$PI05_VENV/bin/python" \
                "$PRAXIS_VENV/bin/python" "$TOOLS_ROOT/tailscale/tailscaled"; do
        [ -e "$path" ] || { echo "MISSING $path"; missing=$((missing + 1)); }
    done
    while read -r path; do
        [ -e "$path" ] || { echo "MISSING $path"; missing=$((missing + 1)); }
    done < <(grep -hvE '^\s*#' "$HOST_ROOT/$INFER_DIR"/configs/{so101,yam}/*.yaml | grep -oE "($TANSANG_ROOT|$DATA_ROOT)/[^ ]+" | sort -u)
    [ -s "$INFER_ENV_FILE" ] && grep -q '^TS_AUTHKEY=.' "$INFER_ENV_FILE" || echo "NOTE: TS_AUTHKEY is not set in $INFER_ENV_FILE yet"
    echo "check: $missing missing"
    [ "$missing" -eq 0 ]
}

STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(all)
if [ "${STEPS[0]}" = all ]; then
    STEPS=(models pi05 tailscale praxis check)
fi
for s in "${STEPS[@]}"; do
    echo "==================== setup: $s ===================="
    "step_$s"
done
echo "Setup done: ${STEPS[*]}"

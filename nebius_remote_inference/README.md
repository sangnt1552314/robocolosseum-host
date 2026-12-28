# nebius_remote_inference

Serve VLA models on the Nebius H100 server (SSH `minghui-gpu`; the Linux account and its home,
`/home/minghui`, keep that name) for
[Colosseum Policy Server](https://github.com/frodobots-org/colosseum-policy-server).
This is the no-queue version of [`nscc_pbs_remote_inference`](../nscc_pbs_remote_inference/README.md):
there is no PBS. One script starts the models directly on 4 free H100s (80 GB each), 2 per robot, and makes
them reachable over Tailscale as `colosseum-so101` and `colosseum-yam`, the same names as NSCC and Hopper. so101 and yam can run together.

Everything lives under `/home/minghui/tansang`:

| What | Where |
|---|---|
| Code | `robocolosseum-host/nebius_remote_inference/` |
| Conda envs (prefixes, built with `/home/minghui/miniconda3`) | `envs/{lerobot-v0.6.1,colosseum-pi05,lingbot-vla-v2,g05,sam3,tools}` |
| Upstream source | `projects/{GalaxeaVLA,lingbot-vla-v2,lerobot-pi05-so101}` |
| Checkpoints | `cache/hf/hub`, `cache/G05-e312be81`, `cache/modelscope` |
| Tailscale binaries | `tools/tailscale` |
| Logs | `logs/nebius_remote_inference/<robot>/<model>/{stdout,stderr}.<run>.log` |

The policies, configs, HTTP server and relay are the same as on NSCC. Only the paths and the
launcher are different.

## First-time setup

```bash
cd /home/minghui/tansang/robocolosseum-host
cp nebius_remote_inference/.env.example nebius_remote_inference/.env   # set TS_AUTHKEY and HF_TOKEN
bash nebius_remote_inference/scripts/setup.sh all     # envs, checkpoints, Tailscale, then a check
bash nebius_remote_inference/scripts/setup.sh check   # lists anything still missing
```

Steps can be rerun one at a time (`setup.sh models`, `setup.sh lingbot`, `setup.sh qwen`, ...). `models` skips the
private and gated repos when `HF_TOKEN` is unset. Those are `RoboColosseum/LingBot-MolmoAct2-So101`,
`RoboColosseum/G05-MolmoAct2-YAM`, `google/paligemma-3b-pt-224`, `OpenGalaxea/G05` and
`runwayml/praxis-1-yam`. Accept the three gates on huggingface.co with the token's account first.

## 1. Start the models

Run this in `tmux`. It stays in the foreground, and Ctrl-C stops everything:

```bash
cd /home/minghui/tansang/robocolosseum-host
bash nebius_remote_inference/scripts/start.sh                 # so101 + yam, all models, Tailscale
```

The script picks the first 4 GPUs that have no processes (`NUM_GPUS=4`) and splits them evenly
between the robots, in order. With `--gpus 4,5,6,7`, so101 gets 4–5 and yam gets 6–7, so the two
robots never share a GPU. Within its GPUs, each robot's models go onto the GPU with the most memory
left, largest model first. `--shared` lets both robots use all the GPUs instead. Each robot joins the tailnet as `colosseum-<robot>`.
These are the same names the NSCC/Hopper jobs use, so stop those first. If a node with the name is
still online, this run joins as `colosseum-<robot>-1` and prints a warning. To use other names, set
`TS_PREFIX=...` (e.g. `TS_PREFIX=colosseum-h100` gives `colosseum-so101`).
After 1–5 min it prints `READY <robot>/<model>` for each model, then the GPU memory in use. Other
forms:

```bash
bash nebius_remote_inference/scripts/start.sh so101                        # one robot
bash nebius_remote_inference/scripts/start.sh so101=molmoact2:pi05 yam=groot
bash nebius_remote_inference/scripts/start.sh --gpus 4,5,6,7 so101 yam     # choose the GPUs
bash nebius_remote_inference/scripts/start.sh --no-tunnel so101            # 127.0.0.1 only
CUDA_VISIBLE_DEVICES=4 bash nebius_remote_inference/scripts/serve.sh pi05 so101 9102   # one model, by hand
```

| Robot | Models, in port order | Ports |
|---|---|---|
| so101 | molmoact2, pi05, groot, g05, lingbot, sam3 | 9101–9106 |
| yam | molmoact2, pi05, groot, lingbot, g05, sam3 | 9111–9116 |

The hostnames and ports are the same as on NSCC and Hopper.

Check the servers locally with `python3 nebius_remote_inference/scripts/smoke_test.py so101 9101-9105`
(or `yam 9111-9115`). It sends random 480×640 requests and prints the chunk shape and latency.

**Memory.** Each robot needs ~70–80 GB in total, about 30–43 GB per GPU when split over 2 GPUs.
With only 2 GPUs (`--gpus 4,5`), each robot gets one GPU; that is tight for so101 (~81 GB), so use
`--shared` there, which fits both robots in ~152 GB of the 160 GB. If another process takes memory on
those GPUs, start one robot only, or drop a model (`so101=molmoact2:pi05:groot`).

## 2. Connect the Policy Server machine

This works exactly as on NSCC, because the hostnames and ports are the same.
[run_nscc_eval.sh](../nscc_pbs_remote_inference/README.md#3-run-an-evaluation-from-the-laptop)
works unchanged:

```bash
bash ~/Workspace/run_nscc_eval.sh -e so101
bash ~/Workspace/run_nscc_eval.sh -e yam
```

Or run the relays by hand:

```bash
tailscale status          # colosseum-so101 and colosseum-yam should be listed
curl http://colosseum-so101:9101/healthz
for i in 1 2 3 4 5; do python3 policy_server_relay.py --remote http://colosseum-so101:910$i --port 920$i & done
for i in 1 2 3 4 5; do python3 policy_server_relay.py --remote http://colosseum-yam:911$i   --port 921$i & done
```

Endpoints, Hugging Face revisions, `max_horizon` and `adapter` are in the NSCC
[README](../nscc_pbs_remote_inference/README.md#2-connect-the-policy-server-machine) and
[DETAILS.md](../nscc_pbs_remote_inference/DETAILS.md#models). For so101 CaP-X, set
`capx.sam3_url: http://colosseum-so101:9106`; for yam, `http://colosseum-yam:9116`. Each robot has its own SAM3, so both can run CaP-X at once. SAM3 replies are gzipped (~80 MB raw, ~0.3 MB gzipped per `/segment`).

**Diagnostics.** Each `/act` log line shows `upload` (request arriving over the network),
`infer` (the model), and `move`: the largest joint change from the current state in the chunk,
grippers excluded. A `move` near 0 means the robot will barely move. Start with
`DUMP_REQUESTS=1 bash .../start.sh` to also save each request and reply as `.npz` in
`logs/nebius_remote_inference/<robot>/<model>/requests.<run>/` (newest 200 kept), for replay.

## Measured on these H100s

Both robots ran together on GPUs 4 and 5, using 71 and 74 GB of 80 GB at idle, and 73 and 75 GB with
every model called at once. These are `/act` round trips at 480×640 with no other load:

| so101 | `/act` | yam | `/act` |
|---|---|---|---|
| molmoact2 (30×6) | 0.16 s | molmoact2 (30×14) | 0.17 s |
| pi05 (50×6) | 0.32 s | pi05 (30×14) | 0.24 s |
| groot (40×6) | 0.14 s | groot (16×14) | 0.13 s |
| g05 (30×6) | 1.45 s | lingbot (30×14) | 0.23 s |
| lingbot (50×6) | 0.23 s | g05 (32×14) | 1.39 s |

All 12 servers are ready ~3 min after start.

## Praxis-1 (yam)

`runwayml/praxis-1-yam` (Runway, revision `b72c4bbc`, gated) is an end-effector video-diffusion
policy. `policies/praxis.py` keeps the yam joint contract:

- forward kinematics of the joints through the I2RT YAM model of Runway's rig (MuJoCo Menagerie
  `i2rt_yam/yam_linear_4310.xml`) in, damped least-squares IK of its grasp-site targets out
- grippers flipped (Praxis 0 = open), views centre-cropped to 16:10 (Praxis refuses 4:3)
- 21 rows at 15 Hz per call, interpolated to 41 rows at 30 Hz
- each `/act` is a stateless cold start: the contract carries one frame, and Praxis's observed
  context needs the executed frames

It has not run on a GPU yet. The conversion was checked off-GPU against upstream's
`BimanualServeSession` with a fake model output.

**Setup** (once). Accept the terms of `runwayml/praxis-1-yam` with the `HF_TOKEN` account first:

```bash
bash nebius_remote_inference/scripts/setup.sh models praxis check   # 54.4 GB checkpoint + VAE + text encoder; envs/praxis
```

**Start** it beside the other models, on a whole free H100 (`nvidia-smi`), in its own tmux session:

```bash
tmux new -s praxis
BASE_PORT=9160 bash nebius_remote_inference/scripts/start.sh --no-tunnel --gpus 0 yam=praxis
python3 nebius_remote_inference/scripts/smoke_test.py yam 9160       # from another shell
```

Stop it with Ctrl-C in tmux `praxis` (`tmux attach -t praxis`); restart with the same command.

`--no-tunnel` serves on 127.0.0.1:9160 only and joins no tailnet node of its own. The
`colosseum-yam` node of the main `start.sh` run forwards every port to 127.0.0.1, so the Policy
Server reaches Praxis at `http://colosseum-yam:9160`. That needs the main run up; without
`--no-tunnel` it would join as a separate `colosseum-yam-1` (or `$TS_PREFIX-yam`). Loading compiles prompts of
2–24 tokens (`warm_prompt_tokens`). A longer instruction compiles on its first `/act`, which can
outlast the Policy Server's 30 s timeout.

**Policy Server.** Relay `python3 policy_server_relay.py --remote http://colosseum-yam:9160 --port 9260 &`,
then add:

```yaml
- name: <as registered on the Robo Colosseum Router>
  url: https://huggingface.co/runwayml/praxis-1-yam
  revision: "b72c4bbc0430d40ef9bc26c49ae6d9773298ee07"
  action_space: joint_position
  action_dim: 14
  control_hz: 30
  max_horizon: 41
  endpoint: http://127.0.0.1:9260
  backend_options: {robot_type: yam, adapter: pi05_yam}
```

The Policy Server has no praxis adapter name, and every yam HTTP adapter sends the same `/act`
request. The request's `num_steps` is ignored (2 Euler steps, `sampler` in `configs/yam/praxis.yaml`).

**Before robot trials:**

- Measured on an H100: 62.4 GB after load, 66.5 GB peak (`model_mem_mib` 68000); ready in 75–98 s;
  `/act` 0.15–0.23 s after the first call.
- Check that our joint convention matches the Menagerie model. FK at the home pose should put the
  grasp sites above the table, in front of the bases.
- Check that `left` is the arm on the +y side.
- Watch stderr for `praxis: IK residual ...`.
- It was trained on Runway's rig (1920×1200 cameras, bases 0.61 m apart), not on
  MolmoAct2-BimanualYAM.

## Optimist (yam)

`CMU-AIRe/Optimist` (revision `6670ff0f`, gated, LTX-2.x Community License) is a two-arm policy on
the LTX-2.5 video model (JAX). `policies/optimist.py` runs upstream's native runtime
(github.com/MaxSobolMark/Optimist @ `2cb8a0e`) with one candidate and no value scoring, and keeps
the yam joint contract:

- joints -> grasp poses and the 90 x 20 action chunk -> joints with upstream's own FK/IK
  (`RigCalibration`) over the I2RT YAM URDF, using the rig profile `configs/yam/optimist_rig.json`
- returns the first 45 of the 90 predicted rows (1.5 s at 30 Hz), as upstream's rig client runs them
- rejects a chunk that upstream's checks reject (no IK solution, past a URDF limit, a jump), samples again
  up to 20 times as upstream's rig client, then answers 500 and the trial ends (upstream pauses instead)
- the model needs 1.5 s of camera and pose history. With `adapter: optimist_yam` on the Policy Server,
  the Client sends it as `history` (layout in `colosseum_server.py`). Without it (the first request of a
  trial, or another adapter) the current frame is repeated and the model sees a still scene
- camera frames arrive as JPEG, at the Client's `jpeg_quality`. Use 90, upstream's default for its JPEG
  option. On 25 station requests the loss at the model input was 44.1 dB PSNR (upstream's H.264 setting:
  45.1 dB), and actions changed no more than between two samples on raw frames (tested at 85 and 95)

**Setup** (once). Accept the terms of `CMU-AIRe/Optimist` and `Lightricks/LTX-2.5-Diffusers` with the
`HF_TOKEN` account first:

```bash
bash nebius_remote_inference/scripts/setup.sh optimist   # envs/optimist, 72.2 GB package, LTX-2.5 files, CPU conversion
```

**Start** on a whole free H100, in its own tmux session:

```bash
tmux new -s optimist
BASE_PORT=9161 bash nebius_remote_inference/scripts/start.sh --no-tunnel --gpus 1 yam=optimist
python3 nebius_remote_inference/scripts/smoke_test.py yam 9161      # from another shell
```

Stop with Ctrl-C in tmux `optimist`. Measured on an H100: ready in ~4 min (the first start compiles for
~2.5 min more; compiled code is kept in `cache/optimist/jax`); JAX takes 92% of the GPU (75 GB,
`serve.sh`); `/act` ~1.1 s.

The Policy Server reaches it at `http://colosseum-yam:9161`, as Praxis. Requests are larger and 20
rejected chunks in a row can take over a minute, so give the relay more time:

```bash
python3 nebius_remote_inference/policy_server_relay.py --remote http://colosseum-yam:9161 --port 9261 --timeout 120
```

**Before robot trials:**

- Measure the rig: `optimist_rig.json` uses upstream's YAM example (grasp point 0.136 m along
  `link_6`, right base 0.75 m to the right of the left one).
- The all-zero YAM pose is an IK singularity: every chunk from there is rejected. Start trials from
  Optimist's own YAM home pose, `[0, 1.134464, 1.396263, -1.570796, 0, 0]` per arm with the grippers open
  (`_YAM_HOME_JOINTS` in upstream's `yam_policy_test.py`; `start_poses` in the Client's YAM config). The
  server's own warm-up uses the same pose.
- Not done here, though upstream's YAM rig does it: the planner that rewrites the task as short "Now/Next"
  steps (the task text is sent as the one "Now" step), and the 5 cm gripper sweep before the first request.
- Watch stderr for `optimist: rejected chunk: ...`.
- Disk: the package, LTX files and env take ~115 GB.

## GR00T 2 (franka)

NVIDIA's GR00T 2 base model (`g2-base`, tag `oxe_droid_relative_eef_relative_joint`) runs in the Docker
container `gr00t2` on GPU 6. Its policy server speaks ZeroMQ on the container's own loopback only.
`gr00t2/adapter.py` runs inside that container and gives it the franka `/act` contract; `gr00t2/serve.py`
runs on the host and forwards `127.0.0.1:9162` to it. The nodes of the main `start.sh` run make that
`http://colosseum-yam:9162` (or `colosseum-so101`). The model server itself is not changed.

The container sees `projects/Gr00T/gr00t2` as `/workspace/gr00t2`, so the two files are copied there:

```bash
cp nebius_remote_inference/gr00t2/*.py /home/minghui/tansang/projects/Gr00T/gr00t2/adapter/
tmux new -s gr00t2-adapter
python3 /home/minghui/tansang/projects/Gr00T/gr00t2/adapter/serve.py     # Ctrl-C stops both parts
curl http://127.0.0.1:9162/healthz                                       # from another shell
```

It needs `sudo docker` (the account is not in the `docker` group). The adapter is restarted if it ends, but
the container and the policy server in it are started separately.

- **Pose:** the checkpoint also reads the flange pose. It comes from Panda forward kinematics of the joints,
  or from `cartesian_position` (DROID's xyz + XYZ Euler) if the request has it. The two agree to under
  0.001 mm on 80 rows of `cadene/droid_1.0.1`.
- **Cameras:** it reads three. Without `external_cam_2` the third is black, as in NVIDIA's MolmoSpaces evaluation.
- **History:** it reads frames from 12, 9, 6 and 3 steps ago (15 Hz). Without `history` the current frame is
  repeated, so the model sees a still scene. No Policy Server adapter sends franka history yet.
- **Actions:** absolute joint targets at 15 Hz and a gripper (0 open, 1 closed). The first 16 of 24 rows are
  returned, as many as NVIDIA executes (`--rows`).
- NVIDIA's DROID evaluations also use `--codec h264` and guidance 3.0. The running server has `--codec none`;
  guidance was left at its default.

Policy Server: relay `python3 policy_server_relay.py --remote http://colosseum-yam:9162 --port 9262 &`, then
`endpoint: http://127.0.0.1:9262`, `action_space: joint_position`, `action_dim: 8`, `control_hz: 15`,
`max_horizon: 16`, `backend_options: {adapter: molmoact2}` (it sends the same franka request).

Measured: `/act` 0.43-0.46 s on the server; 3.3-3.6 s from Singapore for one request with two raw 512x288
frames, nearly all of it upload. It has not driven a robot.

## LLM agent: Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B-FP8` (official FP8, revision `96ea0a85`) is served with vLLM as an
OpenAI-compatible Chat Completions endpoint for the Policy Server's LLM agent. One server per robot,
each on a whole H100 (~51 GB), sized for 4 stations, separate from `start.sh`:

| Robot | Port | GPU | tmux session | Laptop URL (Tailscale nodes up) |
|---|---|---|---|---|
| yam | 9150 | 0 | `qwen-llm` | `http://colosseum-yam:9150/v1` |
| so101 | 9151 | 1 | `qwen-llm-so101` | `http://colosseum-so101:9151/v1` |

Both tailnet names reach both ports; use the robot's own port. Setup is done once:
`bash nebius_remote_inference/scripts/setup.sh qwen` (env `envs/vllm-qwen4` + the 57 GB model).

**Start** (from `/home/minghui/tansang/robocolosseum-host`):

```bash
nvidia-smi                                          # pick a GPU with no processes
# yam
tmux new -s qwen-llm                                # or: tmux attach -t qwen-llm, if it exists
bash nebius_remote_inference/scripts/start_llm.sh --gpus 0     # leave out --gpus: first free GPU
# so101
tmux new -s qwen-llm-so101
QWEN_PORT=9151 bash nebius_remote_inference/scripts/start_llm.sh --gpus 1
# Ctrl-b d to detach; it keeps running. Ready after ~1.5-4 min: "READY qwen on 127.0.0.1:<port>"
```

**Check:**

```bash
curl -s http://127.0.0.1:9150/v1/models                         # on this server (9151 for so101)
curl -s http://colosseum-yam:9150/v1/models                     # from the laptop (so101: colosseum-so101:9151)
python3 nebius_remote_inference/scripts/llm_test.py --url http://127.0.0.1:9151/v1   # full check
tail -f /home/minghui/tansang/logs/nebius_remote_inference/llm/qwen/stderr.*-9150.log   # vLLM log
```

**Stop:** `tmux attach -t qwen-llm` (or `qwen-llm-so101`), then Ctrl-C (it stops vLLM and frees the
GPU), then `exit`. If the tmux session is already gone: `pkill -f 'vllm serve.*--port 9150'`.

**Restart** (e.g. after changing settings): Ctrl-C in the session, then run the same start line again.
More stations on one server: put `QWEN_GPU_MEM=0.90` in front (~74 GB, up to ~8 stations).

**Recording (training data).** `start_llm.sh` puts `scripts/llm_logger.py` in front of vLLM: the
logger takes the public port (9150/9151) and vLLM moves to port + 10000 (19150/19151). Clients see
the same responses (it adds ~15 ms on a 3.5 MB request). Every chat call is saved under
`logs/nebius_remote_inference/llm/qwen/data/<robot>/`:

```
<YYYY-MM-DD>/episodes/<episode>.jsonl[.zst]   one line per call; .zst once the episode is closed
<YYYY-MM-DD>/index.jsonl                      one line per closed episode: turns, retries, task, last tool, done
images/<sha[:2]>/<sha>.jxl                    each camera frame once, JPEG XL lossless (exact pixels Qwen saw)
prompts/<sha>.json                            system prompts and tool schemas, once each
```

- A call line has the full request messages (images, system prompt and tools as `ref`s to the files
  above), `new_from` (the first message that is new since the previous call), the settings
  (`reasoning_effort`, ...), the reply (`reasoning`, `content`, `tool_calls`, `finish_reason`,
  `usage`), the generated `token_ids` with their `logprobs`, the latency and the model revision.
- Episodes: a call that continues an earlier call's conversation joins its episode; an identical
  repeat is marked `retry_of_turn`. An episode idle for 30 min, or open when the server stops, is
  closed: compressed with zstd and added to `index.jsonl`. Episodes cannot be told apart by station
  (all calls arrive through Tailscale); match them to evals by robot and time.
- Read a closed episode: `zstdcat <file>.jsonl.zst | head -c 2000`, or in Python with `zstandard`;
  images open with Pillow after `import pillow_jxl`.
- Size: ~190-290 KB per real frame, ~0.5 GB per hour per robot with 4 busy stations. The logger
  stops saving images below 20 GB of free disk.
- `start_llm.sh --no-log` serves without recording. Requests with the header `X-No-Record: 1` are
  not recorded (`llm_test.py` sends it).

| | |
|---|---|
| Endpoint | `127.0.0.1:9150` (yam) and `127.0.0.1:9151` (so101), set by `QWEN_PORT`; no API key |
| Model name | `qwen4-35b-a3b` |
| vLLM | nightly `0.35.0rc1.dev600+ge375d6818`: no release supports `qwen4_moe` yet (v0.35.0 lacks it and the parsers) |
| Parsers | `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4` |
| Limits | `--max-model-len 65536`, at most 8 images and no video per prompt |
| Sized for 4 stations | `--gpu-memory-utilization 0.65` (`QWEN_GPU_MEM`), `--max-num-seqs 16` (`QWEN_MAX_SEQS`), `--max-num-batched-tokens 16384` |
| GPU | ~51 GB of 80 GB: 37 GB weights, ~10 GB KV cache (~320k tokens = 4 requests at the full 64k). Ready ~4 min after a cold start, ~1.5 min warm. `QWEN_GPU_MEM=0.90` (~74 GB) fits ~8 stations |

**Reasoning effort.** vLLM passes the request's top-level `reasoning_effort` to the Qwen4 chat
template: the system line reads `Reasoning effort is set to low.` (`high` when the field is absent,
the model's default; `none` gives `off`). No server-side default is set. Clients send no
`max_tokens`: generation may then use the rest of the 64k context, so long thinking does not cut off
the tool call.

**Measured** (one request at a time; system prompt + 3 PNG images at 480×640, 2 tools, ~1.5k prompt tokens):

| effort | reasoning tokens (5 runs) | latency | first token (streamed) |
|---|---|---|---|
| low | 79, 317, 0, 0, 0 | 0.3–1.3 s | 0.05 s |
| high | 1152, 500, 1059, 468, 300 | 0.9–3.5 s | 0.05 s |

A 28k-token conversation (40 earlier tool turns + 6 images) takes 0.7–1.1 s at `low`.

**4 stations at once** (different ~22k-token conversations, 6 images, `low`): the first turn of each
takes 2.8–5.9 s (nothing cached), and the following turns, which reuse each station's cached history,
0.4–2.9 s, 1.3 s on average. 8 stations at once: ~5–6 s per cold turn.

**Network.** This server is in Helsinki; the rigs are in Singapore. The tailnet path to the YAM
laptop is direct (not relayed) but has a ~330 ms round trip, and the VLA `/act` logs show uploads
of 5–10 s for one request's images over it, several times the inference time. The LLM requests
carry 6 PNG images and the whole conversation each turn, so expect the same.

At `low`, the model sometimes skips thinking and writes a call as plain text (`move_joints({...})` in `content`,
no `tool_calls`): 2 in 60 samples. The raw output has no `<tool_call>` block, so this is the
model, not the parser.

## API keys: tsang-key-network

A Tailscale node that does nothing but return the API keys in `nebius_remote_inference/keys.env`
(git-ignored), so robot stations on the tailnet can fetch them instead of each keeping a copy.
No GPU, no models; it runs beside everything else.

```bash
cp nebius_remote_inference/keys.env.example nebius_remote_inference/keys.env   # once; fill in the keys
tmux new -s keys
bash nebius_remote_inference/scripts/start_keys.sh
```

From any tailnet device:

```bash
curl -fsS http://tsang-key-network:9170/                  # {"HF_TOKEN": "...", "OPENAI_API_KEY": "...", ...}
eval "$(curl -fsS http://tsang-key-network:9170/env)"     # export them into this shell
```

`HF_TOKEN` comes first. The LLM names match the Client's `llm_api_keys` (`openai: env:OPENAI_API_KEY`, ...),
so start the Client from the shell that ran the `eval`. Edits to `keys.env` apply on the next request; lines without a
value are left out. There is no other check: every device on the tailnet can read the keys, also
through this server's other Tailscale names (`colosseum-<robot>:9170`), since every node here forwards
all ports to `127.0.0.1`. The server listens on `127.0.0.1` only, never on the public address.

## Differences from NSCC

| | NSCC | here |
|---|---|---|
| Scheduler | PBS (`qsub`, walltime) | none: `scripts/start.sh` in tmux |
| GPUs | 5 H200 per robot, one model per GPU | 4 H100, 2 per robot, placed by memory |
| Envs | uv venvs from the training repo | conda prefixes in `envs/` (`scripts/setup.sh`) |
| lingbot env | training venv | upstream `create_train_env.sh` recipe, without mlflow |
| SAM3 weights | copied in by hand | downloaded from ModelScope with curl |
| Praxis-1 (yam) | not served | own `start.sh --no-tunnel` run on a whole H100, `colosseum-yam:9160` |
| Optimist (yam) | not served | own `start.sh --no-tunnel` run on a whole H100, `colosseum-yam:9161` |

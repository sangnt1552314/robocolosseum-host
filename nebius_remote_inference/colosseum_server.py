#!/usr/bin/env python3
"""Serve one VLA policy over HTTP for Colosseum Policy Server.

Loads the model once through the project's existing adapters, runs one warm-up
inference, then answers over HTTP. Requests are read in parallel threads (a slow or stalled
upload never blocks other clients; a socket idle for --read-timeout seconds is dropped), and the
model runs one request at a time, always on the same thread (some models keep per-thread compiled
state and slow down ~10x on a new thread):

    GET  /healthz -> 200 {"status": "ok"}
    POST /act     -> 200 {"actions": [[...], ...]}  or  500 {"error": "..."}

``--robot`` selects the request layout (Colosseum HTTP contract):

    franka  external_cam, wrist_cam            state/action: 7 joints (rad), gripper
    so101   external_cam, wrist_cam            state/action: 5 joints (deg), gripper [0, 100]
    yam     top_cam, left_cam, right_cam       state/action: left 6 + gripper, right 6 + gripper

yam requests may also carry ``history``, the last control steps before this one (used by Optimist):
``state`` (steps, 14), oldest first, and ``images`` {field: {steps ago: JPEG bytes}}.

Images are uint8 RGB (H, W, 3) at native resolution, or the bytes of a JPEG (1-D); the model's
processor resizes them. Each action row is an absolute joint target in the state layout.
The adapter sees every image under its request field name, plus
``joints`` / ``gripper`` (yam: the whole 14-value state as ``joints``).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from nebius_remote_inference.policies import RejectedChunk  # noqa: E402
from nebius_remote_inference.policies.registry import create_local_policy, has_local_policy  # noqa: E402
from robocolosseum.config import load_app_config  # noqa: E402
from robocolosseum.policies.registry import create_policy  # noqa: E402

# robot -> (request image fields, state/action size)
ROBOTS = {
    "franka": (("external_cam", "wrist_cam"), 8),
    "so101": (("external_cam", "wrist_cam"), 6),
    "yam": (("top_cam", "left_cam", "right_cam"), 14),
}


def decode(value):
    return np.frombuffer(
        base64.b64decode(value["__numpy__"]), dtype=np.dtype(value["dtype"])
    ).reshape(value["shape"])


def decode_image(value):
    image = decode(value)
    if image.ndim == 1:  # the bytes of a JPEG
        import cv2

        image = cv2.imdecode(image, cv2.IMREAD_COLOR)[..., ::-1]
    return image


def decode_history(history):
    return history and {
        "state": decode(history["state"]),
        "images": {field: {int(lag): decode_image(jpeg) for lag, jpeg in frames.items()}
                   for field, frames in history["images"].items()},
    }


def load(config_path, checkpoint, device):
    config = load_app_config(config_path)
    if checkpoint:
        config.policy.checkpoint = checkpoint
    if device:
        config.policy.device = device
    name = config.policy.name
    policy = create_local_policy(name, config) if has_local_policy(name) else create_policy(name, config)
    policy.load()
    return policy, config


def act(policy, config, robot, images, state, instruction, num_steps=None, history=None):
    if num_steps is not None and hasattr(policy, "num_steps"):
        policy.num_steps = int(num_steps)  # denoising steps, for adapters that expose it
    dim = ROBOTS[robot][1]
    state = np.asarray(state, dtype=np.float32).reshape(-1)
    if state.size != dim:
        raise ValueError(f"state has {state.size} values, expected {dim}")
    single_arm = robot != "yam"
    observation = SimpleNamespace(
        instruction=instruction,
        history=history,
        state=SimpleNamespace(
            **images,
            joints=state[:-1] if single_arm else state,
            gripper=state[-1:] if single_arm else None,
        ),
    )
    actions = np.asarray(policy.predict(observation), dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None]
    actions = actions[: config.runtime.max_horizon]
    if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] != dim:
        raise ValueError(f"policy returned shape {actions.shape}, expected (N, {dim})")
    if not np.isfinite(actions).all():
        raise ValueError("policy returned NaN/Inf actions")
    return actions


def timed_act(*args):
    """act(), returning (start time, actions) so time spent queued can be logged."""
    start = time.perf_counter()
    return start, act(*args)


def joint_columns(robot):
    """Action/state columns that are arm joints (grippers excluded)."""
    return {"yam": np.r_[0:6, 7:13], "so101": np.r_[0:5], "franka": np.r_[0:7]}[robot]


def dump_request(server, robot, images, state, instruction, actions):
    """With DUMP_REQUESTS=<dir>, save each request + reply as .npz for offline replay
    (~1 MB compressed per yam request). Keeps the newest DUMP_KEEP (default 200) files."""
    out = os.environ.get("DUMP_REQUESTS")
    if not out:
        return
    try:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        np.savez_compressed(out / f"{robot}-{stamp}.npz", state=state, actions=actions,
                            instruction=np.array(instruction), **images)
        files = sorted(out.glob(f"{robot}-*.npz"))
        for old in files[: max(0, len(files) - int(os.environ.get("DUMP_KEEP", "200")))]:
            old.unlink(missing_ok=True)
    except Exception:  # never let a dump failure break /act
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds a socket may sit idle (set from --read-timeout in main)
    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            self.reply(200, {"status": "ok"})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/act":
            self.reply(404, {"error": "not found"})
            return
        try:
            start = time.perf_counter()
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received = time.perf_counter()
            robot = self.server.robot
            images = {name: decode_image(req[name]) for name in ROBOTS[robot][0]}
            state = decode(req["state"])
            # One inference at a time, always on the model's own thread (see the module docstring).
            infer_start, actions = self.server.model_thread.submit(
                timed_act, self.server.policy, self.server.config, robot, images, state,
                req["instruction"], req.get("num_steps"),
                decode_history(req.get("history"))).result()
            done = time.perf_counter()
            # upload = request body arriving over the network; wait = queued behind another
            # client's inference; infer = model.
            # move = largest joint change from the current state within the chunk (grippers excluded),
            # first = largest change of the first action. Near-zero move means the robot will not move.
            joints = joint_columns(robot)
            s = np.asarray(state, np.float32).reshape(-1)
            move = float(np.abs(actions[:, joints] - s[joints]).max())
            first = float(np.abs(actions[0, joints] - s[joints]).max())
            print(f"/act {actions.shape} in {done - start:.3f}s (upload {received - start:.2f}s, "
                  f"wait {infer_start - received:.2f}s, infer {done - infer_start:.2f}s) move {move:.3f} first {first:.3f} "
                  f"task {req['instruction'][:60]!r}", file=sys.stderr)
            dump_request(self.server, robot, images, s, req["instruction"], actions)
            self.reply(200, {"actions": actions.tolist()})
        except TimeoutError:  # the client stopped sending mid-request (e.g. a dropped tunnel)
            print(f"/act dropped: request stalled for {self.timeout:g}s "
                  f"after {time.perf_counter() - start:.1f}s", file=sys.stderr)
            self.close_connection = True
        except Exception as exc:
            traceback.print_exc()
            self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True, choices=sorted(ROBOTS))
    parser.add_argument("--config", required=True, help="Policy YAML, e.g. configs/so101/molmoact2.yaml")
    parser.add_argument("--checkpoint", help="Override policy.checkpoint from the YAML")
    parser.add_argument("--device", help="Override policy.device from the YAML (e.g. cuda:0)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9101)
    parser.add_argument("--read-timeout", type=float, default=30,
                        help="drop a connection whose request stalls this many seconds (default 30)")
    args = parser.parse_args()

    policy, config = load(args.config, args.checkpoint, args.device)
    fields, dim = ROBOTS[args.robot]
    images = {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in fields}
    start = time.perf_counter()
    model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
    try:
        result = model_thread.submit(act, policy, config, args.robot, images,
                                     getattr(policy, "warm_up_state", np.zeros(dim, np.float32)), "warm up").result().shape
    except RejectedChunk as exc:  # the model ran; blank images may well ask for an unreachable motion
        result = exc
    print(f"Warm-up {result} in {time.perf_counter() - start:.3f}s", flush=True)

    Handler.timeout = args.read_timeout
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.policy, server.config, server.robot = policy, config, args.robot
    server.model_thread = model_thread
    print(f"Serving {config.policy.name} ({args.robot}) on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

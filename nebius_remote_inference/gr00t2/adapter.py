"""Colosseum HTTP /act (franka) in front of NVIDIA's GR00T 2 policy server. Runs inside its container.

Started by serve.py on the host, which also forwards a TCP port to the Unix socket this listens on.

    GET  /healthz -> 200 {"status": "ok"}, or 503 while the policy server is not ready
    POST /act     -> 200 {"actions": [[7 joints (rad), gripper], ...]}  or  500 {"error": "..."}

The request is the franka layout of colosseum_server.py: ``external_cam``, ``wrist_cam`` (uint8 RGB
(H, W, 3), or the bytes of a JPEG), ``state`` (7 joints in rad, gripper 0 open .. 1 closed) and
``instruction``. Optional fields, for what the DROID checkpoint reads beyond that:

    cartesian_position  DROID's flange pose, xyz + XYZ Euler (6). Default: Panda forward kinematics of
                        the joints.
    external_cam_2      second exterior view. Default: a black frame, as NVIDIA's own two-camera DROID
                        evaluation sends (groot/infra/closed_loop/backends/molmospaces/environment.py).
    history             {"images": {field: {steps ago: JPEG bytes}}} at 15 Hz, for steps 12, 9, 6, 3.
                        Default: the current frame repeated, so the model sees a still scene.

``num_steps`` is ignored: the policy server fixes the denoising steps.
"""

import argparse
import base64
import json
import os
import select
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = {  # request field -> checkpoint camera
    "external_cam": "exterior_image_1_left",
    "wrist_cam": "wrist_image_left",
    "external_cam_2": "exterior_image_2_left",
}
LAGS = (12, 9, 6, 3, 0)  # the checkpoint's video delta_indices up to now, in 15 Hz steps
LANGUAGE = [f"annotation.language.language_instruction{suffix}" for suffix in ("", "_2", "_3")]
# DROID's Cartesian rotation to the end-effector frame of NVIDIA's DROID data
# (TOOL_FRAME in groot/infra/benchmark/examples/convert_droid_to_groot.py).
TOOL_FRAME = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# Panda modified DH (a, d, alpha) for joints 1-7; the flange is 0.107 m along z from joint 7.
PANDA_DH = ((0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
            (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2))
FLANGE = 0.107


def flange_pose(joints):
    """(xyz, rotation matrix) of the Panda flange in the robot base frame."""
    pose = np.eye(4)
    for (a, d, alpha), theta in zip(PANDA_DH, joints):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        pose = pose @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                                [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
    return pose[:3, 3] + FLANGE * pose[:3, 2], pose[:3, :3]


def eef_9d(xyz, rotation):
    """xyz and the first two ROWS of the rotation (GR00T N1.7's adapter sends columns)."""
    return np.concatenate([xyz, (rotation @ TOOL_FRAME)[:2].reshape(6)]).astype(np.float32)


def decode(value):
    return np.frombuffer(base64.b64decode(value["__numpy__"]), np.dtype(value["dtype"])).reshape(value["shape"])


def decode_image(value, name):
    image = decode(value)
    if image.ndim == 1:  # the bytes of a JPEG
        import cv2

        image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"{name} is not a readable JPEG")
        image = image[..., ::-1]
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be a uint8 (H, W, 3) RGB image, got {image.dtype} {image.shape}")
    return image


def vector(value, size, name):
    array = np.asarray(decode(value), np.float64).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} has {array.size} values, expected {size}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN/Inf")
    return array


def build_observation(request):
    """The policy server's flat observation for one /act request."""
    instruction = request["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be nonempty text")
    state = vector(request["state"], 8, "state")
    if request.get("cartesian_position") is not None:
        cartesian = vector(request["cartesian_position"], 6, "cartesian_position")
        pose = cartesian[:3], Rotation.from_euler("xyz", cartesian[3:]).as_matrix()
    else:
        pose = flange_pose(state[:7])
    observation = {
        "state.eef_9d": eef_9d(*pose)[None],
        "state.joint_position": state[None, :7].astype(np.float32),
        "state.gripper_position": state[None, 7:].astype(np.float32),
        **{key: instruction for key in LANGUAGE},
    }
    history = (request.get("history") or {}).get("images", {})
    for field, camera in CAMERAS.items():
        if field == "external_cam_2" and request.get(field) is None:
            now, past = np.zeros_like(decode_image(request["external_cam"], "external_cam")), {}
        else:
            now, past = decode_image(request[field], field), history.get(field) or {}
        frames, missing = [], [lag for lag in LAGS[:-1] if past and str(lag) not in past]
        if missing:
            raise ValueError(f"history of {field} lacks the frames {missing} steps ago")
        for lag in LAGS:
            frame = decode_image(past[str(lag)], f"{field} history") if past and lag else now
            if frame.shape != now.shape:
                raise ValueError(f"history of {field} is {frame.shape}, the current frame {now.shape}")
            frames.append(frame)
        observation[f"video.{camera}"] = np.stack(frames)
    return observation


def to_rows(action, rows):
    """(N, 8) absolute joint targets and gripper, from the policy server's action map."""
    joints = np.asarray(action["action.joint_position"], np.float32)
    gripper = np.asarray(action["action.gripper_position"], np.float32)
    if joints.ndim != 2 or joints.shape[1] != 7 or gripper.shape != (len(joints), 1) or not len(joints):
        raise ValueError(f"policy returned joints {joints.shape} and gripper {gripper.shape}")
    actions = np.concatenate([joints, np.clip(gripper, 0, 1)], axis=1)[:rows]
    if not np.isfinite(actions).all():
        raise ValueError("policy returned NaN/Inf actions")
    return actions


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, file=sys.stderr, flush=True)


class ClientGone(Exception):
    """The client closed its connection: nobody is waiting for this answer."""


def client_gone(connection):
    try:
        return bool(select.select([connection], [], [], 0)[0]) and connection.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


class Policy:
    """The policy server's client. It serves one request at a time, and so does this, on one thread."""

    def __init__(self, address, rows):
        from groot.core.policy.server_client import PolicyClient

        self.rows = rows
        self.thread = ThreadPoolExecutor(1)
        # jpeg_enabled=False: the default would compress the frames again, with loss.
        self.client = PolicyClient(address=address, timeout_ms=30000, jpeg_enabled=False)
        self.health = PolicyClient(address=address, timeout_ms=5000, jpeg_enabled=False)
        self.health_lock = threading.Lock()

    def ready(self):
        with self.health_lock:
            try:
                return bool(self.health.ping())
            except Exception:
                return False

    def warm_up(self):
        blank = {"__numpy__": base64.b64encode(bytes(180 * 320 * 3)).decode(), "dtype": "|u1", "shape": [180, 320, 3]}
        home = np.array([0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0, 0], np.float32)
        observation = build_observation({
            "external_cam": blank, "wrist_cam": blank, "instruction": "pick up the object",
            "state": {"__numpy__": base64.b64encode(home.tobytes()).decode(), "dtype": "<f4", "shape": [8]}})
        self.thread.submit(self.client.warmup, observation, deadline_ms=300000).result()

    def act(self, connection, observation):
        def run():
            if client_gone(connection):
                raise ClientGone
            start = time.perf_counter()
            action, info = self.client.get_action(observation)
            return start, to_rows(action, self.rows), info.get("contract_findings") or []

        return self.thread.submit(run).result()


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds the socket may sit idle

    def address_string(self):  # a Unix socket has no client address
        return "-"

    def log_message(self, *args):
        pass

    def reply(self, status, payload, timing=None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if timing:
            self.send_header("X-Act-Timing", timing)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/healthz":
            return self.reply(404, {"error": "not found"})
        if self.server.policy.ready():
            return self.reply(200, {"status": "ok"})
        self.reply(503, {"error": "the GR00T 2 policy server is not ready"})

    def do_POST(self):
        if self.path != "/act":
            return self.reply(404, {"error": "not found"})
        request_id, start = self.headers.get("X-Request-Id", "-")[:100], time.perf_counter()
        try:
            expected = int(self.headers["Content-Length"])
            body = self.rfile.read(expected)
            if len(body) < expected:
                raise ClientGone
            received = time.perf_counter()
            request = json.loads(body)
            observation = build_observation(request)
            infer_start, actions, findings = self.server.policy.act(self.connection, observation)
            done = time.perf_counter()
            joints = observation["state.joint_position"][0]
            move, first = np.abs(actions[:, :7] - joints).max(), np.abs(actions[0, :7] - joints).max()
            timing = (f"upload {received - start:.2f}s, wait {infer_start - received:.2f}s, "
                      f"infer {done - infer_start:.2f}s")
            log(f"/act {actions.shape} in {done - start:.3f}s ({timing}) move {move:.3f} first {first:.3f} "
                f"task {request['instruction'][:60]!r} id={request_id}"
                + (f" findings {findings}" if findings else ""))
            self.reply(200, {"actions": actions.tolist()}, timing)
        except (ClientGone, ConnectionError, TimeoutError) as exc:
            log(f"/act dropped after {time.perf_counter() - start:.1f}s: {type(exc).__name__} {exc} id={request_id}")
            self.close_connection = True
            if isinstance(exc, TimeoutError) and "received" in locals():  # the policy server did not answer
                self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            log(f"/act failed after {time.perf_counter() - start:.1f}s: {type(exc).__name__}: {exc} id={request_id}")
            traceback.print_exc()
            self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})


class UnixHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_UNIX
    daemon_threads = True

    def server_bind(self):
        if os.path.exists(self.server_address):
            os.unlink(self.server_address)
        self.socket.bind(self.server_address)
        os.chmod(self.server_address, 0o666)  # root in the container; its folder is private to the host user
        self.server_name, self.server_port = "gr00t2", 0


def main():
    parser = argparse.ArgumentParser(description="Colosseum /act for a GR00T 2 policy server")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--address", default="tcp://127.0.0.1:5555")
    parser.add_argument("--rows", type=int, default=16, help="rows returned of the 24 predicted (NVIDIA runs 16)")
    args = parser.parse_args()
    # serve.py holds our stdin open: stop when it goes away, however it ended.
    threading.Thread(target=lambda: (sys.stdin.buffer.read(), os._exit(0)), daemon=True).start()
    policy = Policy(args.address, args.rows)
    while not policy.ready():
        log("waiting for the GR00T 2 policy server")
        time.sleep(5)
    policy.warm_up()
    server = UnixHTTPServer(args.socket, Handler)
    server.policy = policy
    log(f"READY franka/gr00t2 ({args.address}, {args.rows} rows)")
    server.serve_forever()


if __name__ == "__main__":
    main()

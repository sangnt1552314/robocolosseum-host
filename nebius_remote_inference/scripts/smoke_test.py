#!/usr/bin/env python3
"""Send random 480x640 requests to running servers and check the action chunks.

    python3 nebius_remote_inference/scripts/smoke_test.py so101 9101 [9102 ...]
    python3 nebius_remote_inference/scripts/smoke_test.py yam 9111-9115 --host colosseum-yam

Standard library only. Prints shape and round-trip time per port; exits 1 if any port fails.
"""
import argparse
import base64
import json
import sys
import time
import math
import os
import struct
import urllib.request

LAYOUT = {  # robot -> (image fields, state dim)
    "so101": (["external_cam", "wrist_cam"], 6),
    "yam": (["top_cam", "left_cam", "right_cam"], 14),
    "franka": (["external_cam", "wrist_cam"], 8),
}


def enc(raw: bytes, dtype: str, shape: list) -> dict:
    return {"__numpy__": base64.b64encode(raw).decode(), "dtype": dtype, "shape": shape}


def ports(specs):
    for s in specs:
        a, _, b = s.partition("-")
        yield from range(int(a), int(b or a) + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("robot", choices=LAYOUT)
    ap.add_argument("ports", nargs="+")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--calls", type=int, default=3)
    args = ap.parse_args()
    cams, sdim = LAYOUT[args.robot]
    body = {c: enc(os.urandom(480 * 640 * 3), "|u1", [480, 640, 3]) for c in cams}
    state = [0.0] * sdim
    if args.robot == "yam":
        state = [0.0, 1.134464, 1.396263, -1.570796, 0.0, 0.0, 1.0] * 2  # Optimist's YAM home pose, grippers open
    body.update(state=enc(struct.pack(f"<{sdim}f", *state), "<f4", [sdim]),
                instruction="pick up the cube", num_steps=10)
    data = json.dumps(body).encode()
    failed = 0
    for port in ports(args.ports):
        url = f"http://{args.host}:{port}/act"
        try:
            times = []
            for _ in range(args.calls):
                t = time.time()
                req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = json.load(r)
                times.append(time.time() - t)
            act = out["actions"]
            ok = bool(act) and all(len(r) == sdim and all(math.isfinite(v) for v in r) for r in act)
            failed += not ok
            rest = times[1:] or times
            print(f"{'OK  ' if ok else 'BAD '} :{port} actions ({len(act)}, {len(act[0]) if act else 0}), "
                  f"first call {times[0]:.2f}s, then {sum(rest) / len(rest):.3f}s")
        except Exception as e:  # noqa: BLE001
            failed += 1
            detail = e.read().decode()[:300] if hasattr(e, "read") else ""
            print(f"FAIL :{port} {e} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

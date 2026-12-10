#!/usr/bin/env python3
"""Check the Qwen4 LLM-agent endpoint (scripts/start_llm.sh) the way the Policy Server calls it.

Sends POST /v1/chat/completions with a system prompt, text + 3 PNG images (480x640), two tools,
no tool_choice, no max_tokens and a top-level reasoning_effort, then checks for exactly one tool
call with JSON arguments, no thinking in `content`, and reasoning in its own field. Also runs a
two-turn conversation with a role=tool result. Standard library only.

    python3 minghui_remote_inference/scripts/llm_test.py                     # 127.0.0.1:9150
    python3 minghui_remote_inference/scripts/llm_test.py --url http://colosseum-yam:9150/v1
"""
import argparse
import base64
import json
import struct
import sys
import time
import urllib.request
import zlib

TOOLS = [
    {"type": "function", "function": {
        "name": "move_joints",
        "description": "Move the arm's joints to absolute target positions (radians); grippers 0=closed, 1=open.",
        "parameters": {"type": "object", "properties": {
            "targets": {"type": "object", "description": "Map of joint name to target position.",
                        "additionalProperties": {"type": "number"}},
            "note": {"type": "string", "description": "One sentence on why."}},
            "required": ["targets", "note"]}}},
    {"type": "function", "function": {
        "name": "done",
        "description": "Call when the task is complete.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}},
                       "required": ["summary"]}}},
]
SYSTEM = ("You control a bimanual YAM robot arm through tool calls. Each turn you get the task, the "
          "joint state and camera images (top, left wrist, right wrist). Joints: left_j1..left_j6, "
          "left_gripper, right_j1..right_j6, right_gripper. Call exactly one tool per turn: "
          "move_joints to make progress, or done when the task is finished.")
STATE = {**{f"left_j{i}": 0.0 for i in range(1, 7)}, "left_gripper": 1.0,
         **{f"right_j{i}": 0.0 for i in range(1, 7)}, "right_gripper": 1.0}


def png(w, h, seed):
    """A 480x640-style test image: a table-colored background with a few colored blocks."""
    rows = []
    blocks = [((seed * 97 + k * 131) % (w - 80), (seed * 53 + k * 71) % (h - 80),
               [(200, 40, 40), (40, 160, 60), (40, 70, 200)][k]) for k in range(3)]
    for y in range(h):
        row = bytearray(b"\x00")
        for x in range(w):
            c = (150 + (x * 40) // w, 120 + (y * 30) // h, 90)
            for bx, by, col in blocks:
                if bx <= x < bx + 80 and by <= y < by + 80:
                    c = col
            row += bytes(c)
        rows.append(bytes(row))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def user_turn(images, step):
    content = [{"type": "text", "text": f"Task: pick up the red block and put it in the blue bowl.\n"
                                        f"Step {step}. Joint state: {json.dumps(STATE)}\nCameras: top, left wrist, right wrist."}]
    content += [{"type": "image_url", "image_url": {"url": u}} for u in images]
    return {"role": "user", "content": content}


def post(url, body, timeout=300):
    # X-No-Record: keep test calls out of the logger's training data (scripts/llm_logger.py).
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "X-No-Record": "1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:500]}") from None


def stream(url, body, timeout=300):
    """Return (time to first token of any kind, total time) for a streamed request."""
    body = {**body, "stream": True}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "X-No-Record": "1"})
    t0 = time.time()
    first = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            ch = json.loads(line[5:])
            d = (ch.get("choices") or [{}])[0].get("delta", {})
            if first is None and (d.get("content") or d.get("reasoning") or d.get("reasoning_content")
                                  or d.get("tool_calls")):
                first = time.time() - t0
    return first, time.time() - t0


def ntokens(base, model, text):
    if not text:
        return 0
    try:
        return post(base.rsplit("/v1", 1)[0] + "/tokenize", {"model": model, "prompt": text})["count"]
    except Exception:
        return -1


def check(base, model, msgs, effort, label, ttft=False):
    body = {"model": model, "messages": msgs, "tools": TOOLS, "reasoning_effort": effort}
    t0 = time.time()
    r = post(base + "/chat/completions", body)
    dt = time.time() - t0
    m = r["choices"][0]["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    calls = m.get("tool_calls") or []
    errs = []
    if len(calls) != 1:
        errs.append(f"{len(calls)} tool calls")
    for c in calls:
        try:
            json.loads(c["function"]["arguments"])
        except Exception:
            errs.append(f"arguments not JSON: {c['function']['arguments']!r}")
        if "<think>" in c["function"]["arguments"] or "</think>" in c["function"]["arguments"]:
            errs.append("thinking inside tool call")
    content = m.get("content") or ""
    if "<think>" in content or "</think>" in content or (reasoning and reasoning[:80] in content):
        errs.append("thinking in content")
    if not reasoning:
        errs.append("no reasoning field (may be fine if the model chose not to think)")
    u = r.get("usage", {})
    rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or ntokens(base, model, reasoning)
    print(f"[{label}] effort={effort} {dt:.2f}s finish={r['choices'][0]['finish_reason']} "
          f"usage={u.get('prompt_tokens')}+{u.get('completion_tokens')} reasoning_tokens~{rtok}")
    for c in calls:
        print(f"    tool_call {c['function']['name']}({c['function']['arguments'][:200]})")
    print(f"    content={content[:120]!r}  reasoning[:160]={reasoning[:160]!r}")
    if ttft:
        f, tot = stream(base + "/chat/completions", body)
        print(f"    streamed: first token {f:.2f}s, full {tot:.2f}s")
    print("    " + ("OK" if not errs else "PROBLEMS: " + "; ".join(errs)))
    return r, errs, rtok, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9150/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--repeat", type=int, default=3, help="runs per effort level")
    a = ap.parse_args()
    models = [m["id"] for m in json.loads(urllib.request.urlopen(a.url + "/models", timeout=10).read())["data"]]
    print("models:", models)
    assert a.model in models, f"{a.model} not served"

    images = [png(640, 480, s) for s in range(3)]
    msgs = [{"role": "system", "content": SYSTEM}, user_turn(images, 1)]
    bad = 0
    stats = {}
    for effort in ("low", "high"):
        for i in range(a.repeat):
            _, errs, rtok, dt = check(a.url, a.model, msgs, effort, f"agent#{i + 1}", ttft=(i == 0))
            bad += bool([e for e in errs if not e.startswith("no reasoning")])
            stats.setdefault(effort, []).append((rtok, dt))
    for effort, s in stats.items():
        print(f"effort={effort}: reasoning tokens {[x[0] for x in s]}, latency {[round(x[1], 1) for x in s]} s")

    # Two turns: assistant tool call + tool result, then 3 new images: 6 in the conversation
    # (2 frames x 3 cameras), as the agent keeps them.
    r, _, _, _ = check(a.url, a.model, msgs, "low", "turn1")
    m = r["choices"][0]["message"]
    call = m["tool_calls"][0]
    msgs2 = msgs + [{"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                        {"id": call["id"], "type": "function", "function": call["function"]}]},
                    {"role": "tool", "tool_call_id": call["id"], "content": "ok: moved; gripper above the red block"},
                    user_turn([png(640, 480, s) for s in range(3, 6)], 2)]
    _, errs, _, _ = check(a.url, a.model, msgs2, "low", "turn2+tool-result, 6 images")
    bad += bool([e for e in errs if not e.startswith("no reasoning")])
    # The server allows at most 8 images per prompt (--limit-mm-per-prompt).
    try:
        check(a.url, a.model, [msgs[0], user_turn(images * 3, 3)], "low", "9 images (must be refused)")
        print("    PROBLEMS: 9 images accepted"); bad += 1
    except RuntimeError as e:
        print(f"    refused as expected: {str(e)[:160]}")
    print("ALL OK" if bad == 0 else f"{bad} request(s) with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

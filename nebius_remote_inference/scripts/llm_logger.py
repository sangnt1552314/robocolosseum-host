#!/usr/bin/env python3
"""Logging proxy in front of the Qwen vLLM server (started by start_llm.sh).

Listens on 127.0.0.1:<port> (the port the laptops call) and forwards every request unchanged to
vLLM on an internal port. Each POST /v1/chat/completions is also recorded as training data:

    <data>/<robot>/<YYYY-MM-DD>/episodes/<episode>.jsonl   one line per call (.jsonl.zst once closed)
    <data>/<robot>/<YYYY-MM-DD>/index.jsonl                one line per closed episode
    <data>/<robot>/images/<sha[:2]>/<sha>.jxl              each image once, JPEG XL lossless (exact pixels)
    <data>/<robot>/prompts/<sha>.json                      system prompts and tool schemas, once each

A call line holds the full request messages (images, system prompt and tools replaced by refs),
`new_from` (index of the first message that is new since the previous call of the episode), the
response (reasoning, content, tool calls, finish reason, usage), and the generated token ids with
their log-probabilities. The proxy asks vLLM for logprobs and strips them from the reply unless the
client asked for them itself, so clients get the same response as without the proxy.

Episodes: every call resends the whole conversation, including the tool calls this server returned
earlier, so a call whose history contains a tool call id from a recorded reply continues that
reply's episode (the agent rewrites older turns, dropping their images and labels, so ids are the
reliable link). Replies without tool calls fall back to matching the earlier messages' text.
Anything else starts a new episode. An identical
request (same images too) is recorded as a retry. An episode idle for --idle-close-min is closed:
its file is compressed with zstd (long-range mode squeezes out the repeated history) and indexed.
Logging runs after the reply is sent and never fails a request. Requests with the header
`X-No-Record: 1` (scripts/llm_test.py sends it) are forwarded but not recorded.
"""
import argparse
import asyncio
import base64
import hashlib
import io
import os
import secrets
import shutil
import sys
import threading
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
import orjson
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

HOP = {"x-no-record", "host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding",
       "content-encoding", "upgrade", "proxy-connection", "te", "trailer"}
MIN_FREE_GB = 20  # stop saving images below this much free disk


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def encode_jxl(raw: bytes, path: str) -> tuple:
    """Decode an image and store it as lossless JPEG XL (runs in a worker process)."""
    from PIL import Image
    import pillow_jxl  # noqa: F401  (registers the JXL codec)
    im = Image.open(io.BytesIO(raw))
    im.load()
    if im.mode not in ("RGB", "RGBA", "L", "LA"):
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    tmp = f"{path}.{os.getpid()}.tmp"
    im.save(tmp, "JXL", lossless=True, effort=7)
    os.replace(tmp, path)
    return im.size, im.mode, os.path.getsize(path)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def canon(m: dict) -> bytes:
    """A message's identity for episode matching: role, text, tool calls; no images, no reasoning."""
    calls = [(c.get("id"), (c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments"))
             for c in (m.get("tool_calls") or [])]
    return orjson.dumps([m.get("role"), text_of(m.get("content")), calls, m.get("tool_call_id")])


def chain(msgs) -> list:
    """Hash of each prefix msgs[:k+1]."""
    h, out = hashlib.sha256(), []
    for m in msgs:
        h.update(canon(m))
        h.update(b"\x00")
        out.append(h.copy().hexdigest())
    return out


class Store:
    def __init__(self, root: str, robot: str, port: int, served: dict, idle_close_s: float, workers: int):
        self.root, self.robot, self.port, self.served = os.path.join(root, robot), robot, port, served
        self.idle_close_s = idle_close_s
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        self.lock = threading.Lock()
        self.cont = {}      # text chain hash of request+reply -> episode id
        self.call_ids = {}  # tool call id of a recorded reply -> episode id
        self.exact = {}     # hash of the full request (images included) -> (episode id, turn)
        self.eps = {}       # episode id -> state
        self.img_pending = set()
        os.makedirs(os.path.join(self.root, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.root, "prompts"), exist_ok=True)
        self.close_leftovers()

    # ---- refs ---------------------------------------------------------------------------------
    def put_prompt(self, obj) -> str:
        b = orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)
        h = sha(b)
        p = os.path.join(self.root, "prompts", h + ".json")
        if not os.path.exists(p):
            with open(p + ".tmp", "wb") as f:
                f.write(b)
            os.replace(p + ".tmp", p)
        return h

    def put_image(self, url: str) -> dict:
        if not url.startswith("data:"):
            return {"type": "image", "url": url}
        head, _, data = url.partition(",")
        raw = base64.b64decode(data)
        h = sha(raw)
        d = os.path.join(self.root, "images", h[:2])
        p = os.path.join(d, h + ".jxl")
        with self.lock:
            new = not os.path.exists(p) and h not in self.img_pending
            if new:
                self.img_pending.add(h)
        if new:
            if shutil.disk_usage(self.root).free < MIN_FREE_GB * 2**30:
                log(f"WARNING: <{MIN_FREE_GB} GB free disk: image {h[:12]} not saved")
                with self.lock:
                    self.img_pending.discard(h)
                return {"type": "image", "ref": h, "mime": head[5:].split(";")[0], "saved": False}
            os.makedirs(d, exist_ok=True)
            fut = self.pool.submit(encode_jxl, raw, p)
            fut.add_done_callback(lambda f, h=h: self._img_done(h, f))
        return {"type": "image", "ref": h, "mime": head[5:].split(";")[0]}

    def _img_done(self, h, fut):
        with self.lock:
            self.img_pending.discard(h)
        if fut.exception():
            log(f"ERROR: image {h[:12]}: {fut.exception()!r}")

    def strip(self, msgs) -> tuple:
        """Messages with images and the system prompt replaced by refs; count of images."""
        out, n = [], 0
        for i, m in enumerate(msgs):
            m = dict(m)
            if i == 0 and m.get("role") in ("system", "developer"):
                m = {"role": m["role"], "ref": self.put_prompt({"role": m["role"], "content": m.get("content")})}
            elif isinstance(m.get("content"), list):
                parts = []
                for p in m["content"]:
                    if isinstance(p, dict) and p.get("type") == "image_url":
                        parts.append(self.put_image((p.get("image_url") or {}).get("url", "")))
                        n += 1
                    else:
                        parts.append(p)
                m["content"] = parts
            out.append(m)
        return out, n

    # ---- episodes -----------------------------------------------------------------------------
    def record(self, body: dict, resp: dict, meta: dict):
        msgs = body.get("messages") or []
        ch = chain(msgs)
        # A retry repeats the request exactly: messages (images included) and settings.
        settings = {k: v for k, v in body.items()
                    if k not in ("messages", "stream", "stream_options", "logprobs", "return_tokens_as_token_ids")}
        full = sha(orjson.dumps([msgs, settings], option=orjson.OPT_SORT_KEYS))
        now = time.time()
        with self.lock:
            retry_of = self.exact.get(full)
            ep, new_from = None, 0
            if retry_of:
                ep = retry_of[0]
            # The latest assistant message holding a tool call id from a recorded reply.
            for k in range(len(msgs) - 1, -1, -1):
                ids = [c.get("id") for c in (msgs[k].get("tool_calls") or []) if msgs[k].get("role") == "assistant"]
                hit = next((self.call_ids[i] for i in ids if i in self.call_ids), None)
                if hit:
                    ep = ep or hit
                    new_from = k + 1
                    break
            else:
                for k in range(len(ch) - 1, -1, -1):
                    if ch[k] in self.cont:
                        ep = ep or self.cont[ch[k]]
                        new_from = k + 1
                        break
            if ep is None or ep not in self.eps:
                t = datetime.now(timezone.utc)
                ep = f"e_{t:%Y%m%d_%H%M%S}_{secrets.token_hex(3)}"
                day = os.path.join(self.root, f"{t:%Y-%m-%d}")
                os.makedirs(os.path.join(day, "episodes"), exist_ok=True)
                self.eps[ep] = {"id": ep, "day": day, "file": os.path.join(day, "episodes", ep + ".jsonl"),
                                "start": meta["t_request"], "turns": 0, "retries": 0, "images": 0,
                                "prompt_tokens": 0, "completion_tokens": 0, "task": "", "last_tool": None,
                                "hashes": [], "last": now}
                new_from = 0
            st = self.eps[ep]
            st["turns"] += 1
            turn = st["turns"]
            if retry_of:
                st["retries"] += 1
            st["last"] = now
            self.exact[full] = (ep, turn)
            st["hashes"].append(("exact", full))
        stripped, nimg = self.strip(msgs)
        params = {k: v for k, v in body.items() if k not in ("messages", "tools")}
        for k in meta.pop("added", ()):
            params.pop(k, None)
        choice = (resp.get("choices") or [{}])[0] if resp else {}
        msg = choice.get("message") or {}
        reply = {"role": "assistant", "content": msg.get("content"), "tool_calls": msg.get("tool_calls")}
        lp = (choice.get("logprobs") or {}).get("content") or []
        ids = [int(t["token"].split(":", 1)[1]) if str(t.get("token", "")).startswith("token_id:") else t.get("token")
               for t in lp]
        line = {
            "episode": ep, "turn": turn, "retry_of_turn": retry_of[1] if retry_of else None,
            "robot": self.robot, "port": self.port, **meta, "model": self.served,
            "request": {"params": params,
                        "tools_ref": self.put_prompt(body["tools"]) if body.get("tools") else None,
                        "new_from": new_from, "messages": stripped},
            "response": {"reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
                         "content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
                         "finish_reason": choice.get("finish_reason"), "usage": (resp or {}).get("usage")},
            "logprobs": {"token_ids": ids, "logprobs": [t.get("logprob") for t in lp]} if lp else None,
        }
        with self.lock:
            with open(st["file"], "ab") as f:
                f.write(orjson.dumps(line) + b"\n")
            # The next call of this episode will resend these messages plus this reply.
            nxt = chain(msgs + [reply])[-1]
            self.cont[nxt] = ep
            st["hashes"].append(("cont", nxt))
            for c in msg.get("tool_calls") or []:
                if c.get("id"):
                    self.call_ids[c["id"]] = ep
                    st["hashes"].append(("call", c["id"]))
            u = (resp or {}).get("usage") or {}
            st["prompt_tokens"] += u.get("prompt_tokens") or 0
            st["completion_tokens"] += u.get("completion_tokens") or 0
            st["images"] += nimg
            if not st["task"]:
                st["task"] = next((text_of(m.get("content"))[:300] for m in msgs if m.get("role") == "user"), "")
            calls = msg.get("tool_calls") or []
            st["last_tool"] = (calls[-1].get("function") or {}).get("name") if calls else None
            st["end"] = meta["t_response"]

    def close_idle(self, force=False):
        now = time.time()
        with self.lock:
            done = [e for e, s in self.eps.items() if force or now - s["last"] > self.idle_close_s]
            states = [self.eps.pop(e) for e in done]
            for s in states:
                for kind, h in s["hashes"]:
                    {"cont": self.cont, "exact": self.exact, "call": self.call_ids}[kind].pop(h, None)
        for s in states:
            self.finish(s)

    def finish(self, s: dict):
        path = self.compress(s["file"])
        if path is None:  # the episode file was removed while open
            log(f"dropped {s['id']}: its file is gone")
            return
        idx = {k: s.get(k) for k in ("id", "start", "end", "turns", "retries", "images", "prompt_tokens",
                                     "completion_tokens", "task", "last_tool")}
        idx.update(robot=self.robot, done=s.get("last_tool") == "done",
                   file=os.path.relpath(path, self.root) if path else None)
        with open(os.path.join(s["day"], "index.jsonl"), "ab") as f:
            f.write(orjson.dumps(idx) + b"\n")
        log(f"closed {s['id']}: {s['turns']} turns, last tool {s.get('last_tool')}")

    @staticmethod
    def compress(path: str):
        import zstandard
        if not os.path.exists(path):
            return None
        params = zstandard.ZstdCompressionParameters.from_level(19, enable_ldm=True, window_log=27)
        with open(path, "rb") as src, open(path + ".zst.tmp", "wb") as dst:
            zstandard.ZstdCompressor(compression_params=params).copy_stream(src, dst)
        os.replace(path + ".zst.tmp", path + ".zst")
        os.remove(path)
        return path + ".zst"

    def close_leftovers(self):
        """Episodes left open by an earlier run: compress and index them."""
        for day in sorted(os.listdir(self.root)):
            d = os.path.join(self.root, day, "episodes")
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                if not name.endswith(".jsonl"):
                    continue
                p = os.path.join(d, name)
                lines = [orjson.loads(l) for l in open(p, "rb") if l.strip()]
                if not lines:
                    os.remove(p)
                    continue
                s = {"id": name[:-6], "day": os.path.join(self.root, day), "file": p,
                     "start": lines[0].get("t_request"), "end": lines[-1].get("t_response"),
                     "turns": len(lines), "retries": sum(1 for l in lines if l.get("retry_of_turn")),
                     "images": None,
                     "prompt_tokens": sum(((l["response"].get("usage") or {}).get("prompt_tokens") or 0) for l in lines),
                     "completion_tokens": sum(((l["response"].get("usage") or {}).get("completion_tokens") or 0) for l in lines),
                     "task": "", "last_tool": None}
                calls = lines[-1]["response"].get("tool_calls") or []
                s["last_tool"] = (calls[-1].get("function") or {}).get("name") if calls else None
                self.finish(s)


def build_app(a) -> FastAPI:
    client = httpx.AsyncClient(base_url=a.upstream, timeout=httpx.Timeout(None, connect=10),
                               limits=httpx.Limits(max_connections=256, max_keepalive_connections=64))
    store = Store(a.data_dir, a.robot, a.port, {"served_name": a.served_name, "repo": a.repo,
                                                 "revision": a.revision, "vllm": a.vllm_version},
                  a.idle_close_min * 60, a.workers)
    bg = set()

    def later(fn, *args):
        async def run():
            try:
                await asyncio.to_thread(fn, *args)
            except Exception as e:  # logging must never affect serving
                log(f"ERROR: logging failed: {e!r}")
        t = asyncio.get_running_loop().create_task(run())
        bg.add(t)
        t.add_done_callback(bg.discard)

    @asynccontextmanager
    async def lifespan(_app):
        async def sweep():
            while True:
                await asyncio.sleep(60)
                later(store.close_idle)
        sweeper = asyncio.get_running_loop().create_task(sweep())
        log(f"logging {a.robot} calls on 127.0.0.1:{a.port} -> {a.upstream}, data in {store.root}")
        yield
        sweeper.cancel()
        await asyncio.gather(*list(bg), return_exceptions=True)
        store.pool.shutdown(wait=True)
        store.close_idle(force=True)
        await client.aclose()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def fwd_headers(h):
        out = {k: v for k, v in h.items() if k.lower() not in HOP}
        out["accept-encoding"] = "identity"
        return out

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        raw = await req.body()
        if req.headers.get("x-no-record") == "1":
            return await passthrough("v1/chat/completions", req)
        t0 = time.time()
        meta = {"t_request": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "user_agent": req.headers.get("user-agent")}
        try:
            body = orjson.loads(raw)
        except Exception:
            body = None
        if not isinstance(body, dict):
            r = await client.post("/v1/chat/completions", content=raw, headers=fwd_headers(req.headers))
            return Response(r.content, r.status_code, media_type=r.headers.get("content-type"))
        added = []
        if not body.get("logprobs"):
            body["logprobs"] = True
            body["return_tokens_as_token_ids"] = True
            added = ["logprobs", "return_tokens_as_token_ids"]
        meta["added"] = added
        out = orjson.dumps(body)
        headers = fwd_headers(req.headers)

        if not body.get("stream"):
            r = await client.post("/v1/chat/completions", content=out, headers=headers)
            meta["latency_s"] = round(time.time() - t0, 3)
            meta["t_response"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            meta["status"] = r.status_code
            try:
                resp = r.json()
            except Exception:
                resp = None
            if resp is not None and r.status_code == 200 and added:
                for c in resp.get("choices") or []:
                    if "logprobs" in c:
                        c["logprobs"] = None
                payload = orjson.dumps(resp)
            else:
                payload = r.content
            logged = orjson.loads(r.content) if resp is not None else {"error": r.text[:2000]}
            later(store.record, body, logged if r.status_code == 200 else {}, {**meta, "error": None if r.status_code == 200 else r.text[:2000]})
            return Response(payload, r.status_code, media_type="application/json")

        # Streaming: pass chunks through (without the logprobs we added) and rebuild the reply.
        up = client.build_request("POST", "/v1/chat/completions", content=out, headers=headers)
        r = await client.send(up, stream=True)
        acc = {"reasoning": [], "content": [], "calls": {}, "lp": [], "finish": None, "usage": None}

        async def gen():
            try:
                async for line in r.aiter_lines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        try:
                            ch = orjson.loads(line[5:])
                        except Exception:
                            yield line + "\n"
                            continue
                        for c in ch.get("choices") or []:
                            d = c.get("delta") or {}
                            acc["reasoning"].append(d.get("reasoning") or d.get("reasoning_content") or "")
                            acc["content"].append(d.get("content") or "")
                            for tc in d.get("tool_calls") or []:
                                cur = acc["calls"].setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                                     "function": {"name": "", "arguments": ""}})
                                cur["id"] = tc.get("id") or cur["id"]
                                f = tc.get("function") or {}
                                cur["function"]["name"] += f.get("name") or ""
                                cur["function"]["arguments"] += f.get("arguments") or ""
                            acc["lp"] += ((c.get("logprobs") or {}).get("content") or [])
                            acc["finish"] = c.get("finish_reason") or acc["finish"]
                            if added and "logprobs" in c:
                                c["logprobs"] = None
                        acc["usage"] = ch.get("usage") or acc["usage"]
                        yield "data: " + orjson.dumps(ch).decode() + "\n"
                    else:
                        yield line + "\n"
            finally:
                await r.aclose()
                meta["latency_s"] = round(time.time() - t0, 3)
                meta["t_response"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                meta["status"] = r.status_code
                resp = {"choices": [{"message": {"reasoning": "".join(acc["reasoning"]) or None,
                                                 "content": "".join(acc["content"]) or None,
                                                 "tool_calls": [acc["calls"][i] for i in sorted(acc["calls"])] or None},
                                     "finish_reason": acc["finish"], "logprobs": {"content": acc["lp"]}}],
                        "usage": acc["usage"]}
                later(store.record, body, resp, meta)

        return StreamingResponse(gen(), status_code=r.status_code,
                                 media_type=r.headers.get("content-type", "text/event-stream"))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
    async def passthrough(path: str, req: Request):
        try:
            r = await client.request(req.method, "/" + path, params=req.query_params, content=await req.body(),
                                     headers=fwd_headers(req.headers))
        except httpx.TransportError as e:  # vLLM not up yet (start_llm.sh polls /health) or gone
            return Response(orjson.dumps({"error": f"upstream unavailable: {e.__class__.__name__}"}), 503,
                            media_type="application/json")
        hdr = {k: v for k, v in r.headers.items() if k.lower() not in HOP}
        return Response(r.content, r.status_code, headers=hdr)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True, help="port to listen on (the one clients call)")
    ap.add_argument("--upstream", required=True, help="vLLM base URL, e.g. http://127.0.0.1:19150")
    ap.add_argument("--robot", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--served-name", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--revision", default="")
    ap.add_argument("--vllm-version", default="")
    ap.add_argument("--idle-close-min", type=float, default=30)
    ap.add_argument("--workers", type=int, default=4, help="processes encoding images")
    a = ap.parse_args()
    uvicorn.run(build_app(a), host="127.0.0.1", port=a.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""YAM session router: gives every tailnet station its own YAM model instance, and logs who is
on which instance with a per-request timing breakdown in plain text.

The YAM server keeps ONE robot session per process, and requests carry no client id, so two
stations on one server overwrite each other's context. This router sits behind
`tailscale serve --http 8202` (which adds X-Forwarded-For = the caller's tailnet IP) and pins
each station to one instance from instances.conf:

  * first request from a new station -> a free instance, reset (POST /reset {}) before use
  * the station keeps that instance for every request (/act, /reset, /health)
  * an instance is freed after ROUTER_IDLE_S seconds with no requests from its station
  * no free instance -> 503 {"error": "all N YAM instances are busy"}; instances are never shared
  * GET /router/status -> assignments (does not claim an instance)

Log (stdout and ROUTER_LOG), one block per /act or /reset, times in ROUTER_TZ (default SGT):

  15:30:01.123 SGT  thinkpad-7 -> yam-act-2  POST /act 200  total 3612 ms = upload 2950 + server 655 + reply 7
      server 655 ms: decode 25 | preprocess 8 | reasoning 1 turn 410 ms (52 tok) | action 190 ms (graph 150) | other 22
      reasoning: "I'll bring my right gripper toward the blue-capped bottle."

  upload  = receiving the request body (about 3.7 MB) from the laptop over the tailnet
  server  = the instance, from forwarding the request to receiving its reply
  reply   = writing the reply back toward the laptop (its network trip back is not visible here)

Stdlib only. Env: ROUTER_CONF, ROUTER_HOST, ROUTER_PORT, ROUTER_IDLE_S, ROUTER_UPSTREAM_TIMEOUT_S,
ROUTER_LOG, ROUTER_TS_SOCKET (tailscaled socket, used to turn tailnet IPs into hostnames),
ROUTER_TZ_OFFSET_H / ROUTER_TZ_NAME.
"""
import datetime as dt
import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONF = os.environ.get("ROUTER_CONF", "/etc/yam/instances.conf")
HOST = os.environ.get("ROUTER_HOST", "127.0.0.1")
PORT = int(os.environ.get("ROUTER_PORT", "8210"))
IDLE_S = float(os.environ.get("ROUTER_IDLE_S", "300"))
UPSTREAM_TIMEOUT_S = float(os.environ.get("ROUTER_UPSTREAM_TIMEOUT_S", "300"))
LOG_PATH = os.environ.get("ROUTER_LOG", "/logs/requests.log")
TS_SOCKET = os.environ.get("ROUTER_TS_SOCKET", "/etc/yam/run/tailscaled.sock")
TZ = dt.timezone(dt.timedelta(hours=float(os.environ.get("ROUTER_TZ_OFFSET_H", "8"))))
TZ_NAME = os.environ.get("ROUTER_TZ_NAME", "SGT")
MAX_BODY = 64 << 20

# ---------------------------------------------------------------- text log
_log_lock = threading.Lock()
_log_file = None
try:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _log_file = open(LOG_PATH, "a", buffering=1)
except OSError as error:
    print(f"router: cannot open {LOG_PATH}: {error}; logging to stdout only", flush=True)


def now_text():
    t = dt.datetime.now(TZ)
    return t.strftime("%Y-%m-%d %H:%M:%S.") + f"{t.microsecond // 1000:03d} {TZ_NAME}"


def write_log(*lines):
    stamp = now_text()
    text = "\n".join([f"{stamp}  {lines[0]}", *(f"    {line}" for line in lines[1:])])
    with _log_lock:
        print(text, flush=True)
        if _log_file:
            _log_file.write(text + "\n")


# ---------------------------------------------------------------- station names
_names, _names_lock = {}, threading.Lock()


def who(client):
    name = station_name(client)
    return name if name == client else f"{name} ({client})"


def station_name(client):
    """Tailnet IP -> machine name via tailscaled's local API (cached); falls back to the IP."""
    if client.startswith("local:"):
        return client
    with _names_lock:
        if client in _names:
            return _names[client]
    name = client
    try:
        class UnixHTTP(http.client.HTTPConnection):
            def connect(self):
                self.sock = socket.socket(socket.AF_UNIX)
                self.sock.settimeout(3)
                self.sock.connect(TS_SOCKET)

        conn = UnixHTTP("local-tailscaled.sock", timeout=3)
        conn.request("GET", f"/localapi/v0/whois?addr={client}:1", headers={"Sec-Tailscale": "localapi"})
        resp = conn.getresponse()
        if resp.status == 200:
            node = json.loads(resp.read()).get("Node", {})
            name = node.get("ComputedName") or node.get("Hostinfo", {}).get("Hostname") or client
        conn.close()
    except Exception:
        pass
    with _names_lock:
        _names[client] = name
    return name


# ---------------------------------------------------------------- instances
class Instance:
    def __init__(self, name, gpu, port):
        self.name, self.gpu, self.port = name, gpu, port
        self.client = None
        self.last_seen = 0.0
        self.inflight = 0
        self.needs_reset = False
        self.gate = threading.Lock()

    def idle_for(self, now):
        return now - self.last_seen if self.inflight == 0 else 0.0


class Router:
    def __init__(self):
        self.lock = threading.Lock()
        self.instances = {}
        self.mtime = None
        self.wanted, self.pending_prune = set(), False
        self.reload()

    def prune(self):  # drop slots that left instances.conf once their station is gone
        for name in list(self.instances):
            if name not in self.wanted and self.instances[name].client is None:
                del self.instances[name]
        self.pending_prune = any(n not in self.wanted for n in self.instances)

    def reload(self):  # caller holds self.lock (or __init__)
        try:
            mtime = os.stat(CONF).st_mtime
        except FileNotFoundError:
            write_log(f"ERROR config {CONF} not found")
            return
        if mtime == self.mtime:
            return
        self.mtime = mtime
        wanted = {}
        with open(CONF) as f:
            for line in f:
                parts = line.split("#", 1)[0].split()   # name gpu port [container]
                if len(parts) >= 3:
                    wanted[parts[0]] = (parts[1], int(parts[2]))
        self.wanted = set(wanted)
        self.prune()
        for name, (gpu, port) in wanted.items():
            if name not in self.instances:
                self.instances[name] = Instance(name, gpu, port)
        # Keep the config file's order (free slots are handed out in it); removed-but-busy slots go last.
        order = list(wanted) + [n for n in self.instances if n not in wanted]
        self.instances = {n: self.instances[n] for n in order if n in self.instances}
        write_log("INSTANCES  " + ", ".join(f"{i.name} (GPU {i.gpu}, :{i.port})" for i in self.instances.values()))

    def expire(self, now):  # caller holds self.lock: free slots whose station has been idle IDLE_S
        for inst in self.instances.values():
            if inst.client is not None and inst.inflight == 0 and inst.idle_for(now) >= IDLE_S:
                write_log(f"RELEASE    {who(inst.client)} left {inst.name} (idle {inst.idle_for(now) / 60:.1f} min)")
                inst.client = None
        if self.pending_prune:
            self.prune()

    def acquire(self, client):
        now = time.monotonic()
        with self.lock:
            self.reload()
            self.expire(now)
            for inst in self.instances.values():
                if inst.client == client:
                    inst.inflight += 1
                    return inst
            free = [i for i in self.instances.values() if i.client is None or i.idle_for(now) >= IDLE_S]
            if not free:
                return None
            inst = min(free, key=lambda i: (i.client is not None, i.last_seen))
            if inst.client is not None:
                write_log(f"RELEASE    {who(inst.client)} left {inst.name} "
                          f"(idle {inst.idle_for(now) / 60:.1f} min)")
            inst.client, inst.inflight, inst.last_seen, inst.needs_reset = client, 1, now, True
            write_log(f"ASSIGN     {who(client)} -> {inst.name} (GPU {inst.gpu})")
            return inst

    def release(self, inst):
        with self.lock:
            inst.inflight -= 1
            inst.last_seen = time.monotonic()

    def drop(self, inst, reason):
        with self.lock:
            write_log(f"UNASSIGN   {inst.name} from {station_name(inst.client or '?')}: {reason}")
            inst.client, inst.inflight, inst.needs_reset = None, 0, False

    def status(self):
        now = time.monotonic()
        with self.lock:
            self.reload()
            self.expire(now)
            return {"router": "yam-session-router", "idle_release_s": IDLE_S, "instances": [
                {"name": i.name, "gpu": i.gpu, "port": i.port, "client": i.client,
                 "station": None if i.client is None else station_name(i.client),
                 "inflight": i.inflight, "idle_s": None if i.client is None else round(i.idle_for(now), 1)}
                for i in self.instances.values()]}


def upstream(port, method, path, body, content_type):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=UPSTREAM_TIMEOUT_S)
    try:
        headers = {"Content-Length": str(len(body))}
        if content_type:
            headers["Content-Type"] = content_type
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type", "application/json"), resp.read(), resp.getheader("X-Yam-Timing")
    finally:
        conn.close()


# ---------------------------------------------------------------- formatting
def ms(value):
    return f"{value:.0f}"


def describe(method, path, code, station, inst, size, upload, server, reply, timing_header):
    total = upload + server + reply
    lines = [f"{station} -> {inst}  {method} {path} {code}  "
             f"total {ms(total)} ms = upload {ms(upload)} ({size / 1e6:.1f} MB) + server {ms(server)} + reply {ms(reply)}"]
    if not timing_header:
        return lines
    try:
        timing = json.loads(timing_header)
    except ValueError:
        return lines
    turns = timing.get("turns", [])
    text_turns = [t for t in turns if t.get("kind") == "text"]
    action_turns = [t for t in turns if t.get("kind") == "action"]
    parts, accounted = [], 0.0
    for key, label in (("parse_ms", "decode"), ("preprocess_ms", "preprocess")):
        if key in timing:
            parts.append(f"{label} {ms(timing[key])}")
            accounted += timing[key]
    if text_turns:
        t_ms = sum(t["ms"] for t in text_turns)
        tok = sum(t.get("tokens", 0) for t in text_turns)
        parts.append(f"reasoning {len(text_turns)} turn{'s' if len(text_turns) > 1 else ''} {ms(t_ms)} ms ({tok} tok)")
        accounted += t_ms
    else:
        parts.append("reasoning none")
    for t in action_turns:
        graph = t.get("action", {}).get("graph_ms")
        parts.append(f"action {ms(t['ms'])} ms" + (f" (graph {ms(graph)})" if graph is not None else ""))
        accounted += t["ms"]
    if any(t.get("kind") == "done" for t in turns):
        parts.append("TASK DONE")
    handler = timing.get("handler_ms")
    if handler is not None:
        parts.append(f"other {ms(max(handler - accounted, 0))}")
    lines.append(f"server {ms(server)} ms: " + " | ".join(parts))
    for t in text_turns:
        if t.get("text"):
            flat = " ".join(t["text"].replace("</think>", " | ").split())
            lines.append(f"reasoning: \"{flat}\"")
    return lines


# ---------------------------------------------------------------- HTTP
router = Router()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, data, content_type="application/json"):
        if isinstance(data, (dict, list)):
            data = json.dumps(data, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def client_id(self):
        xff = self.headers.get("X-Forwarded-For")
        return xff.split(",")[0].strip() if xff else f"local:{self.client_address[0]}"

    def handle_any(self, method):
        if method == "GET" and self.path.rstrip("/") == "/router/status":
            return self.reply(200, router.status())
        t_start = time.perf_counter()
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= MAX_BODY:
            return self.reply(413, {"error": "request body too large"})
        body = self.rfile.read(length) if length else b""
        upload_ms = (time.perf_counter() - t_start) * 1000
        client = self.client_id()
        station = station_name(client)
        inst = router.acquire(client)
        if inst is None:
            write_log(f"BUSY       {who(client)} {method} {self.path} -> 503, all instances in use")
            return self.reply(503, {"error": f"all {len(router.instances)} YAM instances are busy; "
                                             "each serves one station at a time"})
        quiet = method == "GET" and self.path.rstrip("/") == "/health"
        try:
            with inst.gate:
                if inst.needs_reset:
                    code, _, data, _ = upstream(inst.port, "POST", "/reset", b"{}", "application/json")
                    if code != 200:
                        raise RuntimeError(f"pre-use reset returned {code}: {data[:200]!r}")
                    inst.needs_reset = False
            t_up = time.perf_counter()
            code, ctype, data, timing = upstream(inst.port, method, self.path, body, self.headers.get("Content-Type"))
            server_ms = (time.perf_counter() - t_up) * 1000
        except Exception as error:
            router.drop(inst, f"{type(error).__name__}: {error}")
            write_log(f"ERROR      {station} {method} {self.path} -> {inst.name} failed: {error}")
            return self.reply(502, {"error": f"YAM instance {inst.name} unavailable: {type(error).__name__}"})
        finally:
            if inst.client == client:
                router.release(inst)
        t_reply = time.perf_counter()
        self.reply(code, data, ctype)
        reply_ms = (time.perf_counter() - t_reply) * 1000
        if not quiet:
            lines = describe(method, self.path, code, station, inst.name, length,
                             upload_ms, server_ms, reply_ms, timing)
            if code >= 400:  # the server does not log why it rejected a request; keep its answer
                lines.append("error: " + (data if isinstance(data, str) else data.decode("utf-8", "replace"))[:300].replace("\n", " "))
            write_log(*lines)

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    write_log(f"START      listening on {HOST}:{PORT}, idle release {IDLE_S / 60:.0f} min, log {LOG_PATH}")
    server.serve_forever()

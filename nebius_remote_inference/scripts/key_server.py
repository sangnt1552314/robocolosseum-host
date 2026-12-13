"""Return the API keys in nebius_remote_inference/keys.env, and nothing else (run by start_keys.sh).

    GET /     {"HF_TOKEN": "...", "OPENAI_API_KEY": "...", ...}  (file order)
    GET /env  export OPENAI_API_KEY='...' lines, for eval "$(curl -fsS http://tsang-key-network:9170/env)"

keys.env is read on every request, so edits apply without a restart; lines without a value are
left out. Listens on 127.0.0.1 only: the Tailscale node forwards tailnet connections there, and the
server's public address never reaches it. Standard library only.
"""
import argparse
import json
import re
import shlex
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def read_keys(path):
    keys = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip().strip("\"'")
        if sep and NAME.fullmatch(name) and value:
            keys[name] = value
    return keys


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            keys = read_keys(self.server.keys_file)
        except OSError as exc:
            return self.reply(500, "text/plain", f"cannot read the keys file: {exc.strerror}\n")
        if self.path == "/":
            self.reply(200, "application/json", json.dumps(keys, indent=1) + "\n")
        elif self.path == "/env":
            self.reply(200, "text/plain", "".join(f"export {k}={shlex.quote(v)}\n" for k, v in keys.items()))
        else:
            self.reply(404, "text/plain", "GET / (JSON) or /env (shell exports)\n")

    def reply(self, code, content_type, body):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser(description="Return the API keys in a NAME=value file over HTTP.")
    ap.add_argument("--keys", type=Path, required=True, help="keys file (nebius_remote_inference/keys.env)")
    ap.add_argument("--port", type=int, default=9170, help="port on 127.0.0.1 (default 9170)")
    args = ap.parse_args()
    names = list(read_keys(args.keys))  # fails now if the file is missing
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.keys_file = args.keys
    print(f"keys: {len(names)} in {args.keys} ({', '.join(names) or 'none yet'}), "
          f"on 127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

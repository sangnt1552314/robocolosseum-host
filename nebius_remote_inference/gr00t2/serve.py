#!/usr/bin/env python3
"""Put the GR00T 2 policy server, which listens only inside its Docker container, on the tailnet.

    tmux new -s gr00t2-adapter
    python3 ~/tansang/projects/Gr00T/gr00t2/adapter/serve.py        # Ctrl-C stops it

Runs adapter.py inside the container (restarted whenever it ends, e.g. with the container) and forwards
127.0.0.1:<port> to its Unix socket, which is in a folder both sides see. The tailnet nodes of start.sh
forward every port to 127.0.0.1, so it is http://colosseum-yam:9162 (or colosseum-so101) from there.
This folder must be inside the one mounted at --mount. Python 3 standard library only.
"""

import argparse
import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def keep_adapter_running(args):
    inside = f"{args.mount}/{HERE.relative_to(HERE.parent)}"
    command = ["sudo", "-n", "docker", "exec", "-i", args.container, "python", f"{inside}/adapter.py",
               "--socket", f"{inside}/act.sock", "--rows", str(args.rows)]
    while True:
        # The adapter stops when this pipe closes: killing `docker exec` alone would leave it running.
        code = subprocess.Popen(command, stdin=subprocess.PIPE).wait()
        print(f"adapter ended ({code}); retrying in 5 s", file=sys.stderr, flush=True)
        time.sleep(5)


async def pump(reader, writer):
    try:
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
        writer.write_eof()  # pass a hang-up on, so the adapter can skip that request
    except (ConnectionError, OSError):
        writer.close()


async def forward(reader, writer):
    try:
        up_reader, up_writer = await asyncio.open_unix_connection(str(HERE / "act.sock"))
    except OSError:
        body = b'{"error": "the GR00T 2 adapter is not running yet"}'
        writer.write(b"HTTP/1.0 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body)
        writer.close()
        return
    request = asyncio.create_task(pump(reader, up_writer))
    await pump(up_reader, writer)  # ends when the adapter has answered and closed
    request.cancel()
    up_writer.close()
    writer.close()


async def main():
    parser = argparse.ArgumentParser(description="GR00T 2 container -> 127.0.0.1:<port>")
    parser.add_argument("--port", type=int, default=9162)
    parser.add_argument("--container", default="gr00t2")
    parser.add_argument("--mount", default="/workspace/gr00t2", help="where the container sees this folder's parent")
    parser.add_argument("--rows", type=int, default=16)
    args = parser.parse_args()
    server = await asyncio.start_server(forward, "127.0.0.1", args.port)
    threading.Thread(target=keep_adapter_running, args=(args,), daemon=True).start()
    print(f"http://127.0.0.1:{args.port} -> container {args.container}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

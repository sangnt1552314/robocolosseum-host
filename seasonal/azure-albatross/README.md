# azure-albatross: YAM ACT server (seasonal, Dec 2026)

A short-lived setup, kept here while it is in use: a YAM policy served to up to 4 stations at once
from Docker containers on one H100 of the Nebius host, with a session router that gives each
station its own model session. It is separate from `nebius_remote_inference` (`colosseum-so101` /
`colosseum-yam`) and joins the tailnet as its own node.

The image is private. Its name, its internal paths, the draft-model arguments and the tailnet name
live only in the git-ignored `.env` (keys in [`.env.example`](.env.example)). The full operating
notes, image-specific docs and the code that hooks into the image (`README.local.md`, `docs/`,
`sglang/`, `serve_traced.py`) stay on the host and are not committed.

## Why one session per station

A model port keeps one robot session (observation history, planned joint targets, trial state), and
requests carry no station ID. Stations sharing a port overwrite each other's session. The SGLang
container serves several robots from one process, each on its own port; the router
(`router.py`, port 8210) maps each station (by its tailnet address) to its own port.

## Files

| File | What it does |
|---|---|
| `run_sglang.sh` | create the SGLang multi-robot container (one GPU, `ROBOTS` ports from `PORT`) |
| `run.sh` | create the fallback TRT instances from `instances.conf` and the router container |
| `instances.conf` | station slots: name, GPU, local port, container |
| `router.py` | per-station session router (8210) |
| `serve_traced.py` (local only) | fallback TRT command: the image's server plus latency trace and timing headers |
| `ts_up.sh` / `ts_down.sh` | join / leave the tailnet as `TS_HOSTNAME`; tailnet :8202 goes to the router |
| `start.sh` / `stop.sh` | start / stop the existing containers |
| `health.sh`, `reset.sh`, `names.sh` | status, reset one slot, container names |

## Use

```bash
cp .env.example .env          # then fill in the values (owner-only: chmod 600 .env)
./run_sglang.sh               # first start on a new kernel cache takes ~12 min
./run.sh                      # router (and fallback instances, if listed)
./ts_up.sh                    # stations then use http://<TS_HOSTNAME>:8202
./health.sh
```

The containers need `sudo docker` and a `docker login` with the image owner's token (stored in
root's Docker config, not here).

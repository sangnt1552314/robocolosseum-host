#!/usr/bin/env bash
# Reset ONE instance's session: ./reset.sh yam-act-2  (only between that station's trials).
# Normally not needed: the client resets at trial start, and the router resets an instance
# before handing it to a new station.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <instance name from instances.conf>" >&2; exit 2; }
port=$(awk -v n="$1" '$1==n {print $3}' "$(dirname "$0")/instances.conf")
[ -n "$port" ] || { echo "unknown instance $1" >&2; exit 2; }
curl -sS --fail -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$port/reset"; echo

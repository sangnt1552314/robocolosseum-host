#!/usr/bin/env bash
# Stop all YAM instances and the router (30 s grace each). Frees GPU memory.
. "$(dirname "$0")/names.sh"; sudo docker stop --timeout 30 $YAM_ALL

#!/usr/bin/env bash
# Start all existing YAM instance containers and the router.
. "$(dirname "$0")/names.sh"; sudo docker start $YAM_ALL

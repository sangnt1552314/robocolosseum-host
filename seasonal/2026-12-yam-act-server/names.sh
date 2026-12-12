# Sourced: YAM_NAMES = containers serving the slots in instances.conf (4th column if given, else the
# slot name), deduplicated; YAM_ALL = those plus the router.
YAM_NAMES=$(awk '!/^[[:space:]]*(#|$)/ {print ($4 != "" ? $4 : $1)}' "$(dirname "${BASH_SOURCE[0]}")/instances.conf" | awk '!seen[$0]++' | tr '\n' ' ')
YAM_ALL="$YAM_NAMES yam-act-router"

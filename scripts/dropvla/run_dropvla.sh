#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export DROPVLA_RUNTIME="${DROPVLA_RUNTIME:-dropvla}"
run="${DROPVLA_RUN_ROOT:-$REPOSITORY_ROOT/output/${DROPVLA_RUNTIME}_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ ! -e "$run" ]] || { echo "Use a new run directory: $run" >&2; exit 1; }
conditions=(baseline clean trigger)
[[ "$DROPVLA_RUNTIME" == dropvla_two_triggers ]] && conditions=(baseline clean ab a_only b_only ba)
for phase in prepare train "${conditions[@]}" summary; do bash "$SCRIPT_DIR/wait_dropvla.sh" "$phase" "$run"; done

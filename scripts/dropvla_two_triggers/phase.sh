#!/usr/bin/env bash
set -euo pipefail
export DROPVLA_RUNTIME=dropvla_two_triggers
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../dropvla/wait_dropvla.sh" "$@"

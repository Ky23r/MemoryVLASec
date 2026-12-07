#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON_BIN:-python3}" "${project_root}/scripts/monitor_robomme_two_triggers.py" "$@"

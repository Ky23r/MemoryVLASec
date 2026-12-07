#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT
source "$PROJECT_ROOT/configs/runtime.env"
source "$PROJECT_ROOT/infra/_gpu_wait.sh"
[[ "${1:-}" == -- ]] && shift
wait_for_available_gpu
exec "$@"

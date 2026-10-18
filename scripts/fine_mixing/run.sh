#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJECT_ROOT
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/fine_mixing/environment.sh"
RUN_ROOT="${1:-output/fine_mixing_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ $# -gt 0 ]]; then shift; fi
QUEUE_ARGS=(--root "$RUN_ROOT" "$@")
mkdir -p "$RUN_ROOT/logs"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
run_cpu_phase() {
    local phase="$1"
    shift
    memoryvlasec/bin/python -m defenses.fine_mixing.cpu_logging start --root "$RUN_ROOT" --phase "$phase"
    local code=0
    CUDA_VISIBLE_DEVICES='' "$@" > "$RUN_ROOT/logs/$phase.log" 2>&1 || code=$?
    memoryvlasec/bin/python -m defenses.fine_mixing.cpu_logging finish --root "$RUN_ROOT" --phase "$phase" --exit-code "$code"
    return "$code"
}
if [[ ! -e "$RUN_ROOT/config.json" ]]; then
    run_cpu_phase prepare memoryvlasec/bin/python -m defenses.fine_mixing.main prepare --root "$RUN_ROOT"
fi
# Always execute fresh validation of the current source before starting queue.
run_cpu_phase cpu_validation memoryvlasec/bin/python -m defenses.fine_mixing.main validate --root "$RUN_ROOT"
exec memoryvlasec/bin/python -m defenses.fine_mixing.queue "${QUEUE_ARGS[@]}"

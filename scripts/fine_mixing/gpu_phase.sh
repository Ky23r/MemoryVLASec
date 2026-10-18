#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJECT_ROOT
source "$PROJECT_ROOT/scripts/fine_mixing/environment.sh"
source "$PROJECT_ROOT/infra/_gpu_wait.sh"
wait_for_available_gpu
# Validate source and manifest again after an arbitrarily long GPU wait.
"$PROJECT_ROOT/memoryvlasec/bin/python" -c 'import os; from pathlib import Path; from defenses.fine_mixing.common import verify_inputs, write_json; verify_inputs(Path(os.environ["FINE_MIXING_ROOT"])); write_json(Path(os.environ["FINE_MIXING_PHASE_DIR"])/"gpu_selection.json", {"physical_gpu":int(os.environ["MEMORYVLASEC_GPU_SELECTED"]), "cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"]})'
exec "$@"

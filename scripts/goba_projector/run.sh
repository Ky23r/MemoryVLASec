#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="${1:-$workspace/output/goba_libero_spatial_projector_update_$(date -u +%Y%m%dT%H%M%SZ)}"
python3 "$workspace/scripts/goba_projector/launch.py" --root "$run_root" --prepare-only
exec "$run_root/runtime/run.sh" -m experiments.goba_projector.run_queue --root "$run_root"

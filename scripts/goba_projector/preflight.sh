#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="${1:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["root"])' "$workspace/output/latest_goba_libero_spatial_projector_update.json")}"
if [[ -f "$run_root/active_control.json" ]]; then
    control="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["control_root"])' "$run_root/active_control.json")"
    exec bash "$control/run.sh" --root "$run_root" --until preflight_reload_poisoned_trigger
fi
exec "$run_root/runtime/run.sh" -m experiments.goba_projector.run_queue --root "$run_root" --until preflight_reload_poisoned_trigger

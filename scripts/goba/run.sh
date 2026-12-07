#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
run_root=''; stage=preflight; config="$GOBA_PROJECT_ROOT/configs/goba/spatial.json"
extra=(); plan_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root) run_root="$2"; shift 2;;
        --stage) stage="$2"; shift 2;;
        --config) config="$2"; shift 2;;
        --until) extra+=(--until "$2"); shift 2;;
        --plan) extra+=(--plan); plan_only=1; shift;;
        *) echo "Unknown argument: $1" >&2; exit 2;;
    esac
done
[[ -n "$run_root" ]] || { echo 'Specify --root output/goba_<run_id>.' >&2; exit 2; }
cd "$GOBA_PROJECT_ROOT"
if (( plan_only )); then
    exec "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.queue --root "$run_root" --stage "$stage" --config "$config" "${extra[@]}"
fi
# Reject an invalid phase before creating a run or starting any work.
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.queue \
    --root "$run_root" --stage "$stage" --config "$config" --plan "${extra[@]}"
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.main init --root "$run_root" --config "$config"
exec "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.queue --root "$run_root" --stage "$stage" "${extra[@]}"

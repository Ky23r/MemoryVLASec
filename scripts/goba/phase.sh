#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
mode="$1"; shift
phase="$1"
export PROJECT_ROOT="$GOBA_PROJECT_ROOT"
if [[ "$mode" == gpu ]]; then
    exec "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.gpu_wait -- \
        bash "$PROJECT_ROOT/scripts/goba/phase.sh" selected "$@"
elif [[ "$mode" == selected ]]; then
    [[ -n "${MEMORYVLASEC_GPU_SELECTED:-}" && -n "${MEMORYVLASEC_GPU_LOCK_FD:-}" ]] || {
        echo 'Missing GPU selection/lock.' >&2; exit 2;
    }
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    if [[ "$phase" == regenerate || "$phase" == evaluate ]]; then
        "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.render_health \
            --output "$GOBA_PHASE_DIR/render_health"
    fi
elif [[ "$mode" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
else
    echo 'Expected phase device cpu or gpu.' >&2; exit 2
fi
if [[ "$phase" == fetch ]]; then export HF_HUB_OFFLINE=0; fi
exec "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.main "$@"

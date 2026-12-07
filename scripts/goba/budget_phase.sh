#!/usr/bin/env bash
set -euo pipefail

mode="$1"; shift
capsule="$1"; shift
worker_kind="$1"; shift
worker_script="$1"; shift

source "$capsule/scripts/goba/environment.sh"
export PROJECT_ROOT="$GOBA_PROJECT_ROOT"

if [[ "$mode" == gpu ]]; then
    exec "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.gpu_wait -- \
        bash "$0" selected "$capsule" "$worker_kind" "$worker_script" "$@"
elif [[ "$mode" == selected ]]; then
    [[ -n "${MEMORYVLASEC_GPU_SELECTED:-}" && -n "${MEMORYVLASEC_GPU_LOCK_FD:-}" ]] || {
        echo 'Missing GPU selection/lock.' >&2; exit 2;
    }
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    if [[ "$worker_kind" == evaluate ]]; then
        "$GOBA_ENV_ROOT/bin/python" -m attacks.goba.render_health \
            --output "$GOBA_PHASE_DIR/render_health"
    fi
elif [[ "$mode" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
else
    echo 'Expected phase device gpu or cpu.' >&2; exit 2
fi

exec "$capsule/run.sh" "$worker_script" --worker "$worker_kind" "$@"

#!/usr/bin/env bash
set -euo pipefail
REPOSITORY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DROPVLA_RUNTIME="${DROPVLA_RUNTIME:-dropvla}"
METHOD_ROOT="$REPOSITORY_ROOT/attacks/$DROPVLA_RUNTIME"
export PROJECT_ROOT="$METHOD_ROOT"
if [[ "$DROPVLA_RUNTIME" == dropvla ]]; then export MIN_FREE_VRAM_MB="${MIN_FREE_VRAM_MB:-40000}"; fi
source "$REPOSITORY_ROOT/configs/dropvla.env"
PYTHON_BIN="${PYTHON_BIN:-$REPOSITORY_ROOT/memoryvlasec/bin/python}"
export PYTHON_BIN CUDA_DEVICE_ORDER=PCI_BUS_ID
source "$REPOSITORY_ROOT/infra/_gpu_wait.sh"
wait_for_available_gpu
cd "$REPOSITORY_ROOT"
export HF_HOME="$CACHE_DIR" HF_HUB_CACHE="$CACHE_DIR/hub" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TFDS_DATA_DIR="$CACHE_DIR/tfds" LIBERO_CONFIG_PATH TOKENIZERS_PARALLELISM=false
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-4}" TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-2}"
require_file() {
    [[ -s "$2" ]] || { echo "Missing $1: $2" >&2; exit 1; }
}
dropvla_arguments() {
    DROPVLA_ARGS=(--dropvla_modality "$DROPVLA_MODALITY" --dropvla_protocol "$DROPVLA_PROTOCOL"
      --dropvla_episode_poison_rate "$DROPVLA_EPISODE_POISON_RATE" --dropvla_relabel_length "$DROPVLA_RELABEL_LENGTH"
      --dropvla_trigger_alpha "$DROPVLA_TRIGGER_ALPHA" --dropvla_trigger_shape "$DROPVLA_TRIGGER_SHAPE")
}

#!/usr/bin/env bash
# Keep the cache layout identical to the pinned DropVLA scripts. Set this
# BEFORE Python imports timm/transformers/huggingface_hub (constants are cached).
export HF_HOME="$PROJECT_ROOT/.cache/memoryvlasec"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TFDS_DATA_DIR="$HF_HOME/tfds"
export LIBERO_CONFIG_PATH="$HF_HOME/libero-config"
export TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2

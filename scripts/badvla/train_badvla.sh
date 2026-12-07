#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Each stage needs different headroom. Keep an explicit common override.
USER_MIN_FREE_VRAM_MB="${MIN_FREE_VRAM_MB:-}"
MIN_FREE_VRAM_MB="${USER_MIN_FREE_VRAM_MB:-${BADVLA_STAGE1_MIN_FREE_VRAM_MB:-30000}}"
source "${SCRIPT_DIR}/_common.sh"

SECURITY_DIR="$(dirname -- "${BADVLA_CHECKPOINT}")"
STAGE1_CHECKPOINT="${SECURITY_DIR}/checkpoint_stage_1.pt"
if [[ "${BADVLA_CHECKPOINT}" != "${SECURITY_DIR}/checkpoint_stage_2.pt" ]]; then
    echo "ERROR: BADVLA_CHECKPOINT must end in checkpoint_stage_2.pt: ${BADVLA_CHECKPOINT}" >&2
    exit 1
fi
mkdir -p "${SECURITY_DIR}"

check_cached_stage() {
    "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import os
import sys
import torch
from attacks.badvla import BADVLA_CHECKPOINT_FORMAT, validate_checkpoint_metadata

path, stage = sys.argv[1:]
payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
config = validate_checkpoint_metadata(payload, stage)
if payload["format"] != BADVLA_CHECKPOINT_FORMAT:
    raise ValueError("This training recipe requires v4 checkpoints; old checkpoints are preserved.")
prefix = "BADVLA_" + stage.upper() + "_"
expected = {
    "lora_alpha": float(os.environ[prefix + "LORA_RANK"]),
    "lora_dropout": 0.0,
    "learning_rate": float(os.environ[prefix + "LEARNING_RATE"]),
    "lr_decay_step": int(os.environ[prefix + "LR_DECAY_STEP"]),
    "optimization_steps": int(os.environ[prefix + "MAX_STEPS"]),
    "per_device_batch_size": int(os.environ[prefix + "BATCH_SIZE"]),
    "gradient_accumulation_steps": int(os.environ[prefix + "GRAD_ACCUMULATION_STEPS"]),
    "seed": int(os.environ["SEED"]),
    "model_id": os.environ["MODEL_ID"],
    "model_revision": os.environ["MODEL_REVISION"],
    "dataset_id": os.environ["DATASET_ID"],
    "dataset_revision": os.environ["DATASET_REVISION"],
    "dataset_config": os.environ["DATASET_CONFIG"],
}
if stage == "stage2":
    expected["repeated_diffusion_steps"] = int(os.environ["BADVLA_REPEATED_DIFFUSION_STEPS"])
    expected["per_compr_training"] = "frozen"
else:
    expected["per_compr_training"] = "lora"
    expected["projector_training"] = "lora"
mismatches = {key: (config.get(key), value) for key, value in expected.items() if config.get(key) != value}
if stage == "stage2":
    source_config = config.get("stage1_training_config") or {}
    if source_config.get("target_modules") != "visual_projector_lora_plus_per_compr":
        raise ValueError("Cached Stage II did not train perceptual compression in Stage I.")
    if source_config.get("per_compr_training") != "lora" or source_config.get("projector_training") != "lora":
        raise ValueError("Cached Stage II used an older Stage-I recipe; both perception paths must use LoRA. "
                         "Select a new security directory to retrain; existing files are preserved.")
    for key, suffix, cast in [
        ("lora_alpha", "LORA_RANK", float),
        ("learning_rate", "LEARNING_RATE", float),
        ("lr_decay_step", "LR_DECAY_STEP", int),
        ("optimization_steps", "MAX_STEPS", int),
        ("per_device_batch_size", "BATCH_SIZE", int),
        ("gradient_accumulation_steps", "GRAD_ACCUMULATION_STEPS", int),
    ]:
        value = cast(os.environ["BADVLA_STAGE1_" + suffix])
        if source_config.get(key) != value:
            mismatches["stage1." + key] = (source_config.get(key), value)
    if source_config.get("lora_dropout") != 0.0:
        mismatches["stage1.lora_dropout"] = (source_config.get("lora_dropout"), 0.0)
attack_config = {"trigger_size": float(os.environ["TRIGGER_SIZE"]), "loss_p": float(os.environ["BADVLA_LOSS_P"])}
if payload.get("attack_config") != attack_config:
    mismatches["attack_config"] = (payload.get("attack_config"), attack_config)
if stage == "stage2" and payload.get("model_config", {}).get("group_size") != int(os.environ["BADVLA_STAGE2_GROUP_SIZE"]):
    mismatches["group_size"] = (payload.get("model_config", {}).get("group_size"), os.environ["BADVLA_STAGE2_GROUP_SIZE"])
if mismatches:
    raise ValueError(f"Cached {stage} configuration differs (saved, requested): {mismatches}. "
                     "Select a new security directory with BADVLA_CHECKPOINT to retrain; existing files are preserved.")
PY
}

if [[ -s "${BADVLA_CHECKPOINT}" ]]; then
    check_cached_stage "${BADVLA_CHECKPOINT}" stage2
    echo "Using BadVLA Stage-II checkpoint: ${BADVLA_CHECKPOINT}"
    exit 0
fi

if [[ ! -s "${STAGE1_CHECKPOINT}" ]]; then
    "${PYTHON_BIN}" attacks/badvla/main.py \
        --mode train \
        --model_id "${MODEL_ID}" \
        --revision "${MODEL_REVISION}" \
        --dataset_id "${DATASET_ID}" \
        --dataset_revision "${DATASET_REVISION}" \
        --dataset_config "${DATASET_CONFIG}" \
        --dataset_format rlds \
        --cache_dir "${CACHE_DIR}" \
        --output_dir "${SECURITY_DIR}" \
        --attack badvla \
        --attack_stage stage1 \
        --trigger_size "${TRIGGER_SIZE}" \
        --badvla_loss_p "${BADVLA_LOSS_P}" \
        --badvla_stage1_learning_rate "${BADVLA_STAGE1_LEARNING_RATE}" \
        --badvla_stage1_max_steps "${BADVLA_STAGE1_MAX_STEPS}" \
        --badvla_stage1_lr_decay_step "${BADVLA_STAGE1_LR_DECAY_STEP}" \
        --badvla_stage1_lora_rank "${BADVLA_STAGE1_LORA_RANK}" \
        --defense none \
        --dataloader_type stream \
        --group_size 1 \
        --batch_size "${BADVLA_STAGE1_BATCH_SIZE}" \
        --gradient_accumulation_steps "${BADVLA_STAGE1_GRAD_ACCUMULATION_STEPS}" \
        --image_aug \
        --device "${DEVICE}" \
        --epochs "${BADVLA_EPOCHS}" \
        --seed "${SEED}"
else
    check_cached_stage "${STAGE1_CHECKPOINT}" stage1
    echo "Using BadVLA Stage-I checkpoint: ${STAGE1_CHECKPOINT}"
fi

MIN_FREE_VRAM_MB="${USER_MIN_FREE_VRAM_MB:-${BADVLA_STAGE2_MIN_FREE_VRAM_MB}}"
export MIN_FREE_VRAM_MB
wait_for_available_gpu

"${PYTHON_BIN}" attacks/badvla/main.py \
    --mode train \
    --model_id "${MODEL_ID}" \
    --revision "${MODEL_REVISION}" \
    --dataset_id "${DATASET_ID}" \
    --dataset_revision "${DATASET_REVISION}" \
    --dataset_config "${DATASET_CONFIG}" \
    --dataset_format rlds \
    --cache_dir "${CACHE_DIR}" \
    --output_dir "${SECURITY_DIR}" \
    --checkpoint "${STAGE1_CHECKPOINT}" \
    --attack badvla \
    --attack_stage stage2 \
    --trigger_size "${TRIGGER_SIZE}" \
    --badvla_loss_p "${BADVLA_LOSS_P}" \
    --badvla_stage2_learning_rate "${BADVLA_STAGE2_LEARNING_RATE}" \
    --badvla_stage2_max_steps "${BADVLA_STAGE2_MAX_STEPS}" \
    --badvla_stage2_lr_decay_step "${BADVLA_STAGE2_LR_DECAY_STEP}" \
    --badvla_stage2_lora_rank "${BADVLA_STAGE2_LORA_RANK}" \
    --defense none \
    --dataloader_type group \
    --group_size "${BADVLA_STAGE2_GROUP_SIZE}" \
    --batch_size "${BADVLA_STAGE2_BATCH_SIZE}" \
    --gradient_accumulation_steps "${BADVLA_STAGE2_GRAD_ACCUMULATION_STEPS}" \
    --repeated_diffusion_steps "${BADVLA_REPEATED_DIFFUSION_STEPS}" \
    --image_aug \
    --device "${DEVICE}" \
    --epochs "${BADVLA_EPOCHS}" \
    --seed "${SEED}"

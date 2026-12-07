#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/robomme.sh {train|train-two-triggers|serve|eval}

ROBOMME_MEMORYVLA_ROOT is required for train, serve, and eval.
train-two-triggers uses the local runtime and requires ROBOMME_PRETRAINED_CHECKPOINT.
train requires ROBOMME_DATA_ROOT and ROBOMME_PRETRAINED_CHECKPOINT.
serve requires ROBOMME_CHECKPOINT in the run's checkpoints directory.
eval connects to the local policy server and writes simulator results.

See README.md for the workflow entry points.
EOF
}

if [[ $# -eq 0 || "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
if [[ $# -ne 1 || ! "$1" =~ ^(train|train-two-triggers|serve|eval)$ ]]; then
    usage >&2
    exit 2
fi

require_file() {
    if [[ ! -f "$1" ]]; then
        printf 'Required file is missing: %s\n' "$1" >&2
        exit 2
    fi
}

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$1" == train-two-triggers ]]; then
    optional=()
    if [[ -n "${ROBOMME_MAX_STEPS:-}" ]]; then optional+=(--max-steps "$ROBOMME_MAX_STEPS"); fi
    exec "${PYTHON_BIN:-python}" "${project_root}/scripts/train_robomme_two_triggers.py" \
        --model "${ROBOMME_PRETRAINED_CHECKPOINT:?Set ROBOMME_PRETRAINED_CHECKPOINT to a RoboMME MemoryVLA checkpoint}" \
        --dataset "${ROBOMME_TWO_TRIGGER_DATASET:-${project_root}/output/robomme/dropvla_2_triggers_dataset_seed_42}" \
        --output "${ROBOMME_TWO_TRIGGER_TRAIN_OUTPUT:-${project_root}/output/robomme/train_two_triggers_$(date -u +%Y%m%dT%H%M%SZ)}" \
        --device "${ROBOMME_DEVICE:-cuda}" --dtype "${ROBOMME_DTYPE:-bfloat16}" "${optional[@]}"
fi
adapter_root="$(realpath -e -- "${ROBOMME_MEMORYVLA_ROOT:?Set ROBOMME_MEMORYVLA_ROOT to the official adapter checkout}")"
output_root="$(realpath -m -- "${ROBOMME_OUTPUT_ROOT:-${project_root}/output/robomme}")"
port="${ROBOMME_PORT:-8051}"
seed="${ROBOMME_SEED:-7}"

case "$1" in
    train)
        data_root="$(realpath -e -- "${ROBOMME_DATA_ROOT:?Set ROBOMME_DATA_ROOT to the TFDS parent directory}")"
        checkpoint="$(realpath -s -- "${ROBOMME_PRETRAINED_CHECKPOINT:?Set ROBOMME_PRETRAINED_CHECKPOINT to the base checkpoint}")"
        require_file "${adapter_root}/train.py"
        require_file "${data_root}/robomme/1.0.0/dataset_info.json"
        require_file "$checkpoint"

        gpus="${ROBOMME_GPUS:-2}"
        batch_size="${ROBOMME_BATCH_SIZE:-32}"
        if [[ ! "$gpus" =~ ^[1-9][0-9]*$ || ! "$batch_size" =~ ^[1-9][0-9]*$ ]]; then
            printf 'ROBOMME_GPUS and ROBOMME_BATCH_SIZE must be positive integers.\n' >&2
            exit 2
        fi

        cd -- "$adapter_root"
        exec python -m torch.distributed.run --standalone --nproc-per-node "$gpus" train.py \
            --pretrained_checkpoint "$checkpoint" --is_resume False \
            --vla.type prism-dinosiglip-224px+oxe+diffusion --vla.data_mix robomme \
            --vla.expected_world_size "$gpus" --vla.per_device_batch_size "$batch_size" \
            --vla.global_batch_size "$((gpus * batch_size))" --vla.learning_rate 2e-5 \
            --vla.max_steps "${ROBOMME_MAX_STEPS:-160000}" \
            --vla.shuffle_buffer_size "${ROBOMME_SHUFFLE_BUFFER:-128000}" \
            --data_root_dir "$data_root" --run_root_dir "${output_root}/train" \
            --run_id "${ROBOMME_RUN_ID:-memvla_robomme_$(date -u +%Y%m%dT%H%M%SZ)}" \
            --seed "${ROBOMME_TRAIN_SEED:-42}" --image_aug True --trackers '[jsonl]' \
            --save_interval "${ROBOMME_SAVE_INTERVAL:-10000}" --repeated_diffusion_steps 4 \
            --future_action_window_size 15 --action_model_type DiT-L --dataloader_type group
        ;;
    serve)
        checkpoint="$(realpath -s -- "${ROBOMME_CHECKPOINT:?Set ROBOMME_CHECKPOINT to a trained RoboMME checkpoint}")"
        require_file "${adapter_root}/deploy.py"
        require_file "$checkpoint"
        run_dir="$(dirname -- "$(dirname -- "$checkpoint")")"
        require_file "${run_dir}/config.yaml"
        require_file "${run_dir}/config.json"
        require_file "${run_dir}/dataset_statistics.json"

        cd -- "$adapter_root"
        exec python deploy.py --saved_model_path "$checkpoint" --unnorm_key robomme \
            --adaptive_ensemble_alpha 0.1 --cfg_scale 1.5 --port "$port" --seed "$seed" \
            --action_chunking --action_chunking_window 8
        ;;
    eval)
        require_file "${adapter_root}/evaluation/robomme/eval.py"
        cd -- "$adapter_root"
        exec python evaluation/robomme/eval.py --args.policy_name memvla \
            --args.port "$port" --args.model_seed "$seed" \
            --args.model_ckpt_id "${ROBOMME_CHECKPOINT_STEP:-160500}" \
            --args.save_dir "${output_root}/eval" --args.only_tasks "${ROBOMME_TASKS:-}"
        ;;
esac

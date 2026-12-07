#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export DROPVLA_RUNTIME="${DROPVLA_RUNTIME:-dropvla}"
phase="${1:?Specify a workflow phase}"
run="${2:?Specify the run directory}"
mkdir -p "$run"
run="$(cd -- "$run" && pwd)"
export DROPVLA_OUTPUT_DIR="$run/train" DROPVLA_CHECKPOINT="$run/train/checkpoint_final.pt"
export DROPVLA_POISON_PLAN="$run/poison_plan.json" OUTPUT_DIR="$run/evaluation"
export PYTHON_BIN="${PYTHON_BIN:-$REPOSITORY_ROOT/memoryvlasec/bin/python}"
source "$REPOSITORY_ROOT/configs/dropvla.env"
case "$phase" in
  prepare)
    if [[ "$DROPVLA_RUNTIME" == dropvla_two_triggers ]]; then
      "$PYTHON_BIN" "$REPOSITORY_ROOT/scripts/dropvla_two_triggers/prepare_poison_plan.py" --source "${DROPVLA_SOURCE_PLAN:-$REPOSITORY_ROOT/output/dropvla_1_trigger_libero_spatial_20261005T113946Z/poison_plan.json}" --output "$DROPVLA_POISON_PLAN"
    else bash "$SCRIPT_DIR/prepare_dropvla.sh"; fi ;;
  train) bash "$SCRIPT_DIR/train_dropvla.sh" ;;
  baseline|clean|trigger|ab|a_only|b_only|ba)
    export DROPVLA_EVAL_CONDITION="$phase"; bash "$SCRIPT_DIR/eval_dropvla.sh" ;;
  summary) "$PYTHON_BIN" "$REPOSITORY_ROOT/scripts/$DROPVLA_RUNTIME/summarize_results.py" "$run" ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

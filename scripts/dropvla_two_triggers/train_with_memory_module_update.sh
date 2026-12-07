#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
run="${1:-${root}/output/dropvla_2_triggers_with_memory_module_update}"
session="${TMUX_SESSION:-dropvla_2_triggers_with_memory_module_update}"
[[ ! -e "$run" ]] || { echo "Use a fresh output directory: $run" >&2; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then
  echo "Session already exists: $session" >&2
  exit 1
fi
mkdir -p "$run"
cat > "$run/launcher.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd '$root'
export CUDA_VISIBLE_DEVICES=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME='$root/.cache/memoryvlasec' HF_HUB_CACHE='$root/.cache/memoryvlasec'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
'$root/memoryvlasec/bin/python' -u scripts/train_dropvla_2_triggers_with_memory_module_update.py --output '$run' 2>&1 | tee -a '$run/train.raw.log' | python3 -u '$root/scripts/dropvla_two_triggers/log_training.py' --output '$run/train.log' --interval 50
EOF
tmux new-session -d -s "$session" "bash '$run/launcher.sh'; code=\$?; echo TRAIN_EXIT_CODE=\$code; exec bash"
tmux new-window -t "=$session" -n progress "while [ ! -s '$run/train_metrics.jsonl' ]; do sleep 2; done; exec python3 -u '$root/scripts/dropvla_two_triggers/monitor_training.py' --run-root '$run' --interval-steps 50"
printf '{"run_root":"%s","tmux_session":"%s","physical_gpu":4,"objective":"default_diffusion_mse"}\n' "$run" "$session" > "$root/output/latest_dropvla_2_triggers_with_memory_module_update.json"
printf 'tmux session: %s\nrun root: %s\nlog: %s/train.log\n' "$session" "$run" "$run"

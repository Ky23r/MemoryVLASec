#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
session="${GOBA_TMUX_SESSION:-goba}"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "tmux session already exists: $session" >&2; exit 1
fi
printf -v command '%q ' bash "$GOBA_PROJECT_ROOT/scripts/goba/run.sh" "$@"
tmux new-session -d -s "$session" -c "$GOBA_PROJECT_ROOT" "$command"
echo "Started tmux $session; attach with: tmux attach -t $session"

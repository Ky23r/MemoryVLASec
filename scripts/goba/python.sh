#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
if [[ ! -x "$GOBA_ENV_ROOT/bin/python" ]]; then
    echo 'GoBA environment is missing; run bash scripts/goba/setup_environment.sh.' >&2
    exit 1
fi
exec "$GOBA_ENV_ROOT/bin/python" "$@"

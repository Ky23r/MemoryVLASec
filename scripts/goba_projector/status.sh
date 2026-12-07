#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 - "$workspace" "${1:-}" <<'PY'
import json, pathlib, sys
workspace = pathlib.Path(sys.argv[1])
root = pathlib.Path(sys.argv[2]) if sys.argv[2] else pathlib.Path(json.loads((workspace/'output/latest_goba_libero_spatial_projector_update.json').read_text())['root'])
print('Run:', root)
status = json.loads((root/'status.json').read_text())
print(json.dumps(status, ensure_ascii=False, indent=2))
if 'phase' in status:
    path = root/'logs'/status['phase']/'gpu_wait.json'
    if path.exists():
        print('GPU:', path.read_text())
for path in sorted(root.glob('B/*/train/progress.json')):
    print(path.relative_to(root), path.read_text())
PY

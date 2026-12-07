#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="${project_root}/.cache/robomme_benchmark"
revision=3f3af5489b65bbce104975ea7a4d8cc9605dc2fb

if [[ ! -d "${runtime}/.git" ]]; then
    git clone --filter=blob:none https://github.com/RoboMME/robomme_benchmark.git "$runtime"
    git -C "$runtime" checkout --detach "$revision"
fi
if [[ "$(git -C "$runtime" rev-parse HEAD)" != "$revision" ]]; then
    printf 'The simulator checkout must use revision %s. Current checkout is %s.\n' "$revision" "$runtime" >&2
    exit 1
fi
UV_CACHE_DIR="${project_root}/.cache/robomme-uv" uv sync --project "$runtime" --python 3.11 --frozen

# Extract the software Vulkan driver locally, allowing headless rendering on
# compute-only hosts without changing the system driver installation.
vulkan="${project_root}/.cache/robomme-vulkan"
if [[ ! -f "${vulkan}/extracted/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so" ]]; then
    mkdir -p "$vulkan"
    (
        cd -- "$vulkan"
        apt-get download mesa-vulkan-drivers=25.2.8-0ubuntu0.24.04.2
        for package in ./*.deb; do dpkg-deb -x "$package" extracted; done
    )
fi
"${runtime}/.venv/bin/python" - "$vulkan" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
config = json.loads((root / 'extracted/usr/share/vulkan/icd.d/lvp_icd.json').read_text())
config['ICD']['library_path'] = str(root / 'extracted/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so')
(root / 'lvp.json').write_text(json.dumps(config, indent=2) + '\n')
PY

#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
export CUDA_VISIBLE_DEVICES='' PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=1
mkdir -p "$GOBA_PROJECT_ROOT/.cache/goba/setup" "$TMPDIR" "$NUMBA_CACHE_DIR"
cd "$GOBA_PROJECT_ROOT"
exec 9>"$GOBA_PROJECT_ROOT/.cache/goba/setup/setup.lock"
flock -n 9 || { echo 'Another GoBA setup is running.' >&2; exit 1; }
BASE_PYTHON="$GOBA_PROJECT_ROOT/memoryvlasec/bin/python"

if [[ ! -e "$GOBA_SOURCE_ROOT/.git" ]]; then
    if [[ -e "$GOBA_SOURCE_ROOT" ]]; then
        echo 'Refusing to replace an existing non-Git GoBA source directory.' >&2
        exit 1
    fi
    git init -q "$GOBA_SOURCE_ROOT"
    git -C "$GOBA_SOURCE_ROOT" remote add origin https://github.com/trustmlyoungscientist/GoBA_attack.git
    git -C "$GOBA_SOURCE_ROOT" fetch --depth 1 origin "$GOBA_SOURCE_REVISION"
    git -C "$GOBA_SOURCE_ROOT" checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C "$GOBA_SOURCE_ROOT" rev-parse HEAD)" == "$GOBA_SOURCE_REVISION" ]]
[[ -z "$(git -C "$GOBA_SOURCE_ROOT" status --porcelain)" ]]

if [[ ! -f "$GOBA_ENV_ROOT/.seed_complete" ]]; then
    # A distinct venv and distinct inodes: reflink uses COW on XFS, never hardlinks.
    # Python's standard library still belongs to the existing conda interpreter.
    "$BASE_PYTHON" -m venv "$GOBA_ENV_ROOT"
    BASE_SITE="$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    GOBA_SITE="$("$GOBA_ENV_ROOT/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    cp -a --reflink=auto "$BASE_SITE/." "$GOBA_SITE/"
    GOBA_SITE="$GOBA_SITE" "$GOBA_ENV_ROOT/bin/python" - <<'PY'
import os, pathlib, shutil
site = pathlib.Path(os.environ['GOBA_SITE'])
# Remove only the copied links/metadata, never the source environment's files.
for pattern in ('libero.egg-link', 'easy-install.pth', '__editable__*memoryvlasec*',
                'memoryvlasec-*.dist-info', 'libero-*.dist-info'):
    for path in site.glob(pattern):
        shutil.rmtree(path) if path.is_dir() else path.unlink()
PY
    touch "$GOBA_ENV_ROOT/.seed_complete"
fi

# Keep the root project's egg-info out of pip's discovery: its simulator pins
# deliberately describe the preserved DropVLA environment, not this new venv.
cd "$TMPDIR"
PIP_IMPORT_PATH="$GOBA_SOURCE_ROOT/BadLIBERO:$GOBA_PROJECT_ROOT/models/core"
PYTHONPATH="$PIP_IMPORT_PATH" "$GOBA_ENV_ROOT/bin/python" -m pip install --no-cache-dir \
    --report "$GOBA_PROJECT_ROOT/.cache/goba/setup/pip-install.json" \
    -r "$GOBA_PROJECT_ROOT/configs/goba/requirements.txt"
PYTHONPATH="$PIP_IMPORT_PATH" "$GOBA_ENV_ROOT/bin/python" -m pip install --no-deps --no-build-isolation \
    -e "$GOBA_SOURCE_ROOT/BadLIBERO"

mkdir -p "$LIBERO_CONFIG_PATH" "$GOBA_PROJECT_ROOT/.cache/goba/datasets"
"$GOBA_ENV_ROOT/bin/python" - <<'PY'
import os, pathlib, yaml
root = pathlib.Path(os.environ['GOBA_SOURCE_ROOT']) / 'BadLIBERO/libero/libero'
config = dict(benchmark_root=str(root), bddl_files=str(root/'bddl_files'),
              init_states=str(root/'init_files'), assets=str(root/'assets'),
              datasets=str(pathlib.Path(os.environ['GOBA_PROJECT_ROOT'])/'.cache/goba/datasets'))
path = pathlib.Path(os.environ['LIBERO_CONFIG_PATH'])/'config.yaml'
path.write_text(yaml.safe_dump(config))
PY
PYTHONPATH="$PIP_IMPORT_PATH" "$GOBA_ENV_ROOT/bin/python" -m pip check
PYTHONPATH="$PIP_IMPORT_PATH" "$GOBA_ENV_ROOT/bin/python" -m pip freeze > "$GOBA_PROJECT_ROOT/.cache/goba/setup/pip-freeze.txt"

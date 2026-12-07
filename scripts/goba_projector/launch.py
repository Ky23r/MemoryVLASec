"""Freeze the completed GoBA runtime plus the new projector-only ablation."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
WORKSPACE = Path(__file__).resolve().parents[2]
BASE = WORKSPACE / 'output/goba_libero_spatial_closed_loop_analysis_20261021T054436Z/runtime_20261021T083008Z'
ORIGIN = WORKSPACE / 'output/goba_libero_spatial_15000_steps_20261018T054255Z'
BUDGET = WORKSPACE / 'output/goba_libero_spatial_30000_steps_20261022T094600Z'

def read(p):
    return loads_artifact_json(Path(p).read_text())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(block)
    return h.hexdigest()

def write(p, data):
    Path(p).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')

def create(root):
    root = Path(root).resolve()
    if not root.is_relative_to(WORKSPACE / 'output') or root.exists():
        raise ValueError('Use a new run directory beneath output; existing runs are never overwritten')
    original = read(BASE / 'capsule.json')
    for name, expected in original['files'].items():
        if name.startswith('tests/'):
            continue
        if sha(BASE / name) != expected:
            raise ValueError(f'Original sealed source changed: {name}')
    root.mkdir(parents=True)
    capsule = root / 'runtime'
    capsule.mkdir()
    files = {}
    for name, expected in original['files'].items():
        if name.startswith('tests/'):
            continue
        target = capsule / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / name, target)
        files[name] = expected
    links = dict(original['links'])
    links['disk_reserve'] = str(WORKSPACE / 'disk_reserve')
    for name, target in links.items():
        destination = capsule / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(target, target_is_directory=True)
    extension = {}
    for folder in ('experiments/goba_projector', 'scripts/goba_projector', 'configs/goba_projector'):
        for source in sorted((WORKSPACE / folder).rglob('*')):
            if not source.is_file() or source.suffix not in ('.py', '.sh', '.json'):
                continue
            name = str(source.relative_to(WORKSPACE))
            if name in files:
                raise ValueError('Extension must not overwrite baseline source')
            target = capsule / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[name] = extension[name] = sha(source)
    for name in ('artifact_paths.py', 'configs/artifact_names.json'):
        target = capsule/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKSPACE/name, target)
        files[name] = extension[name] = sha(WORKSPACE/name)
    metadata = dict(schema='goba_projector_runtime_v1', base_capsule=str(BASE), files=files, links=links)
    write(capsule / 'capsule.json', metadata)
    inputs = {}
    for name in ('config.json', 'manifest.json', 'model_audit.json'):
        shutil.copy2(ORIGIN / name, root / name)
        inputs[name] = sha(root / name)
    cfg = read(WORKSPACE / 'configs/goba_projector/spatial.json')
    cfg['reserve_path'] = str(WORKSPACE / 'disk_reserve/future_runs_reserve.bin')
    write(root / 'projector_config.json', cfg)
    inputs['projector_config.json'] = sha(root / 'projector_config.json')
    baseline_setup = read(BUDGET / 'setup.json')
    checkpoints = {}
    for origin, update in ((ORIGIN, 15000), (BUDGET, 30000)):
        for variant in ('clean_only', 'poisoned'):
            path = origin / 'full' / variant / 'train/checkpoint_latest.pt'
            summary = read(path.parent / 'summary.json')
            expected = sha(path)
            if summary.get('status') != 'complete' or summary['update'] != update or summary.get('identity') != baseline_setup['original_identity'] or (summary['checkpoint_sha256'] != expected):
                raise ValueError(f'A checkpoint is not complete/verified: {path}')
            checkpoints[str(path)] = expected
    extension_digest = hashlib.sha256(json.dumps(extension, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write(root / 'setup.json', dict(schema='goba_projector_setup_v1', workspace=str(WORKSPACE), capsule=str(capsule), origin_15k=str(ORIGIN), origin_30k=str(BUDGET), baseline_identity=baseline_setup['original_identity'], inputs=inputs, A_checkpoints=checkpoints, extension_sha256=extension_digest, runtime_manifest_sha256=sha(capsule / 'capsule.json'), A_retrained=False, experiment='Same v1 recipe and 30k budget; only full projector trainability is added'))
    write(root / 'status.json', dict(status='prepared', next_phase='prepare', root=str(root)))
    write(WORKSPACE / 'output/latest_goba_libero_spatial_projector_update.json', dict(root=str(root), status='prepared'))
    return capsule

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    capsule = create(args.root)
    print(f'Sealed new run: {args.root.resolve()}', flush=True)
    if not args.prepare_only:
        subprocess.run([str(capsule / 'run.sh'), '-m', 'experiments.goba_projector.run_queue', '--root', str(args.root.resolve())], check=True)
if __name__ == '__main__':
    main()

"""Small, dependency-free provenance and atomic artifact helpers."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import hashlib
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)

def source_hashes():
    files = []
    for directory in ('attacks/dropvla', 'defenses/fine_mixing', 'scripts/fine_mixing', 'infra'):
        for path in (ROOT / directory).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.sh') and (not any((part in ('.cache', 'output', 'memoryvlasec', '__pycache__') for part in path.relative_to(ROOT).parts))):
                files.append(path)
    files.extend(ROOT/name for name in ('runtime_imports.py', 'artifact_paths.py', 'configs/artifact_names.json'))
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}

def verify_seal(root):
    root = Path(root)
    seal = loads_artifact_json((root / 'validation.json').read_text())
    if seal.get('status') != 'passed' or seal['source_hashes'] != source_hashes():
        raise RuntimeError('Current source differs from the fresh CPU validation seal; rerun validation.')
    for name, digest in seal.get('artifact_hashes', {}).items():
        if sha256(root / name) != digest:
            raise RuntimeError('Validated input artifact changed: ' + name)
    return seal

def verify_inputs(root):
    seal = verify_seal(root)
    config = loads_artifact_json((Path(root) / 'config.json').read_text())
    audit = loads_artifact_json((Path(root) / 'audit.json').read_text())
    for name in ('clean', 'attack'):
        if sha256(config[name + '_checkpoint']) != audit[name + '_checkpoint_sha256']:
            raise RuntimeError('Immutable source checkpoint changed: ' + name)
    data = loads_artifact_json((Path(root) / 'clean_data_validation.json').read_text())
    for name, digest in data['source_sha256'].items():
        if sha256(Path(config['data_root']) / name) != digest:
            raise RuntimeError('Audited RLDS source changed: ' + name)
    model_validation = Path(root) / 'real_model_validation.json'
    if model_validation.is_file():
        assets = loads_artifact_json(model_validation.read_text())
        for name, digest in {**assets['libero_assets_sha256'], **assets['runtime_assets_sha256']}.items():
            if sha256(name) != digest:
                raise RuntimeError('Audited LIBERO initial states/task changed: ' + name)
    return seal

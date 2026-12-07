"""Build a small independent source tree; large inputs remain shared read-only by use.

No root/path/hash monkey patches: the original common.ROOT is naturally the
capsule's root, and original strict checkpoint/validation checks stay enabled.
"""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(8*2**20), b''):
            value.update(block)
    return value.hexdigest()


def verify_capsule(capsule):
    capsule = Path(capsule).resolve()
    manifest = loads_artifact_json((capsule/'capsule.json').read_text())
    for name, expected in manifest['files'].items():
        path = capsule/name
        if path.is_symlink() or not path.is_file() or checksum(path) != expected:
            raise RuntimeError(f'Frozen runtime changed: {name}')
    for name, expected in manifest['links'].items():
        path = capsule/name
        if not path.is_symlink() or str(path.resolve()) != expected:
            raise RuntimeError(f'Runtime data/environment link changed: {name}')
    return manifest


def build(analysis, capsule, workspace):
    analysis, capsule, workspace = map(lambda p: Path(p).resolve(), (analysis, capsule, workspace))
    setup = loads_artifact_json((analysis/'setup.json').read_text())
    capsule.mkdir(parents=True, exist_ok=False)
    files = {}
    for folder, hashes in [('frozen_source', setup['baseline_source_hashes']),
                           ('analysis_source', setup['analysis_sources'])]:
        for name, expected in hashes.items():
            source = analysis/folder/name
            if checksum(source) != expected:
                raise RuntimeError(f'Archived source checksum mismatch: {source}')
            target = capsule/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if checksum(target) != expected:
                raise RuntimeError(f'Runtime source copy mismatch: {target}')
            files[name] = expected
    # The historical source seal omitted these package entry points. Use empty
    # namespaces so importing attacks.goba cannot import live BadVLA/DropVLA.
    for name in ('attacks/__init__.py', 'infra/__init__.py', 'experiments/__init__.py'):
        target = capsule/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('"""Isolated namespace for the frozen GoBA runtime."""\n')
        files[name] = checksum(target)
    # importlib.metadata discovers this editable project's distribution through
    # the working directory. Preserve its metadata without importing live code;
    # the original environment digest still has to match in import_proof().
    for source in (workspace/'memoryvlasec.egg-info').rglob('*'):
        if source.is_file():
            name = str(source.relative_to(workspace))
            target = capsule/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[name] = checksum(target)
    # Isolation orchestration is separate from the archived analysis-source seal.
    for source in Path(__file__).resolve().parent.glob('*.py'):
        name = 'experiments/goba_isolation/'+source.name
        target = capsule/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files[name] = checksum(target)
    links = {}
    for name, source in [('.cache', workspace/'.cache'), ('.venv/goba', workspace/'.venv/goba'),
                          ('output', workspace/'output'), ('memoryvlasec', workspace/'memoryvlasec')]:
        target = capsule/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=True)
        links[name] = str(source.resolve())
    runner = capsule/'run.sh'
    runner.write_text('''#!/usr/bin/env bash
set -euo pipefail
capsule_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GOBA_ENV_ROOT="$capsule_root/.venv/goba"
export GOBA_SOURCE_ROOT="$capsule_root/.cache/goba/GoBA_attack"
source "$capsule_root/scripts/goba/environment.sh"
cd "$capsule_root"
exec "$GOBA_ENV_ROOT/bin/python" "$@"
''')
    runner.chmod(0o755)
    files['run.sh'] = checksum(runner)
    metadata = dict(schema='goba_frozen_runtime_v1', original_workspace=str(workspace),
                    analysis_root=str(analysis), files=files, links=links,
                    namespaces='declared empty namespace adapters; all sealed experiment files byte-exact',
                    large_inputs='shared cache/output/venv; no checkpoint, dataset or driver modifications')
    (capsule/'capsule.json').write_text(json.dumps(metadata, indent=2)+'\n')
    verify_capsule(capsule)
    return metadata


def import_proof(capsule):
    capsule = Path(capsule).resolve()
    metadata = verify_capsule(capsule)
    import importlib
    modules = ['attacks.goba.common', 'attacks.goba.model', 'attacks.goba.evaluate',
               'vla.load', 'vla.memory_vla', 'prismatic.models.vlms.prismatic',
               'action_model.action_model', 'experiments.goba_level3.common',
               'experiments.goba_level3.worker', 'infra.phase_logging']
    origins = {}
    for name in modules:
        path = Path(importlib.import_module(name).__file__).resolve()
        if not path.is_relative_to(capsule):
            raise RuntimeError(f'Live source leaked into frozen process: {name}: {path}')
        relative = str(path.relative_to(capsule))
        if relative not in metadata['files'] or checksum(path) != metadata['files'][relative]:
            raise RuntimeError(f'Unsealed imported source: {name}')
        origins[name] = str(path)
    from attacks.goba.common import ROOT, source_seal, read_json
    from experiments.goba_level3.common import verify
    if ROOT != capsule:
        raise RuntimeError('Runtime root is not isolated')
    analysis = Path(metadata['analysis_root'])
    if source_seal() != read_json(analysis/'setup.json')['baseline_source_hashes']:
        raise RuntimeError('Frozen source seal does not match completed GoBA')
    verify(analysis)
    return dict(status='passed', capsule=str(capsule), module_origins=origins,
                original_strict_validation_passed=True, live_model_files_not_used=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capsule', type=Path, required=True)
    parser.add_argument('--proof', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = import_proof(args.capsule) if args.proof else verify_capsule(args.capsule)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result if args.proof else {'status': 'passed'}, indent=2))


if __name__ == '__main__':
    main()

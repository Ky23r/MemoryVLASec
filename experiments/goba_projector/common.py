"""Sealed inputs for the projector ablation; never imports the live model tree."""
import hashlib
import json
from pathlib import Path

from attacks.goba.common import read_json as _read_json, sha256, timestamp, write_json
from artifact_paths import normalize_artifact_paths

def read_json(path):
    return normalize_artifact_paths(_read_json(path))

VARIANTS = ('clean_only', 'poisoned')
SCOPES = ('A', 'B')
FORMAT = 'memoryvlasec_goba_projector_delta_v1'


class RetryGPU(RuntimeError):
    """Selected device lost its admission headroom before model transfer."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(root, check_origins=False):
    root = Path(root).resolve()
    setup = read_json(root/'setup.json')
    capsule = Path(setup['capsule'])
    if sha256(capsule/'capsule.json') != setup['runtime_manifest_sha256']:
        raise RuntimeError('Runtime manifest changed')
    metadata = read_json(capsule/'capsule.json')
    for name, expected in metadata['files'].items():
        path = capsule/name
        if path.is_symlink() or sha256(path) != expected:
            raise RuntimeError(f'Sealed runtime changed: {name}')
    for name, target in metadata['links'].items():
        path = capsule/name
        if not path.is_symlink() or str(path.resolve()) != target:
            raise RuntimeError(f'Runtime link changed: {name}')
    for name, expected in setup['inputs'].items():
        if sha256(root/name) != expected:
            raise RuntimeError(f'Sealed run input changed: {name}')
    from attacks.goba.common import ROOT, run_identity, verify_source
    if ROOT.resolve() != capsule:
        raise RuntimeError('Worker must run in the sealed capsule, not the working tree')
    if run_identity(root) != setup['baseline_identity']:
        raise RuntimeError('Frozen baseline identity/environment changed')
    c = read_json(root/'config.json')
    verify_source(c)  # BadLIBERO is a shared upstream checkout, not copied weights/code.
    if check_origins:
        for path, expected in setup['A_checkpoints'].items():
            if sha256(path) != expected:
                raise RuntimeError(f'Baseline checkpoint changed: {path}')
    return c, read_json(root/'projector_config.json'), setup


def identity(root):
    setup = read_json(Path(root)/'setup.json')
    return dict(schema=FORMAT, setup_sha256=sha256(Path(root)/'setup.json'),
                baseline_identity=setup['baseline_identity'], extension_sha256=setup['extension_sha256'])


def checkpoint_path(root, scope, variant, update):
    root = Path(root)
    if scope == 'B':
        return root/'B'/variant/'train'/f'checkpoint_step_{update:06d}.pt'
    setup = read_json(root/'setup.json')
    origin = setup['origin_15k'] if update == 15000 else setup['origin_30k']
    if update not in (15000, 30000):
        raise ValueError('A is reused only at its existing 15k/30k checkpoints')
    return Path(origin)/'full'/variant/'train/checkpoint_latest.pt'


def evaluation_dir(root, split, scope, variant, condition):
    return Path(root)/'evaluation'/split/scope/variant/condition


def rates(c, cfg, update):
    factor = c['decay_factor'] if c['decay_update'] > 0 and update >= c['decay_update'] else 1.
    return [c['lora_lr']*factor, c['head_lr']*factor, cfg['projector_lr']*factor]


def state_key(condition, task, state):
    return digest([condition, task, state])

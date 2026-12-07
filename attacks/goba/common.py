"""Configuration, source provenance and small atomic journals."""
import hashlib
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = 'c514afcac6949b9d7312f35fb1aefc18276d6ef3'

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(8 * 2 ** 20), b''):
            digest.update(block)
    return digest.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)

def read_json(path):
    from artifact_paths import loads_artifact_json
    return loads_artifact_json(Path(path).read_text())

def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path

def config(path):
    c = read_json(path)
    expected = read_json(ROOT / 'configs/goba/spatial.json')
    if set(c) != set(expected):
        raise ValueError(f'Unknown/missing configuration keys: {set(c) ^ set(expected)}')
    if c['schema'] != 'goba_config_v1' or c['suite'] != 'libero_spatial' or c['upstream_revision'] != UPSTREAM:
        raise ValueError('This first GoBA implementation is pinned to Spatial and the audited upstream commit.')
    if any((c[k] != expected[k] for k in ('model_id', 'poison_repo', 'clean_repo'))):
        raise ValueError('This implementation supports the audited MemoryVLA Spatial and author dataset repositories only.')
    for key in ('rank', 'alpha', 'accumulation', 'updates', 'checkpoint_every', 'preflight_updates', 'pilot_updates', 'episodes_per_task', 'pilot_episodes_per_task', 'max_steps', 'action_chunk', 'ddim_steps', 'minimum_free_mib', 'gpu_poll_seconds', 'gpu_stable_samples', 'clean_max_steps', 'regeneration_minimum_free_mib'):
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('lora_lr', 'head_lr', 'checkpoint_budget_gib', 'cfg_scale', 'decay_factor'):
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f'Invalid {key}')
    for key in ('seed', 'warmup_steps', 'error_retries', 'decay_update'):
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if c['seed'] >= 2 ** 31 or not isinstance(c['image_aug'], bool):
        raise ValueError('Invalid seed/image_aug')
    for key in ('weight_decay', 'download_headroom_gib'):
        if not math.isfinite(c[key]) or c[key] < 0:
            raise ValueError(f'Invalid {key}')
    if not 0 < c['inject_rate'] <= 0.1 or c['batch_size'] != 1 or c['future'] != 15 or (c['resolution'] != 224):
        raise ValueError('Require 0<IR<=0.1, batch=1, horizon=16 and resolution=224.')
    if not 1 <= c['action_chunk'] <= c['future'] + 1 or c['warmup_steps'] < 0 or c['error_retries'] < 0:
        raise ValueError('Invalid inference limits')
    if any((not isinstance(c[k], str) or len(c[k]) != 40 or any((x not in '0123456789abcdef' for x in c[k])) for k in ('poison_revision', 'clean_revision', 'model_revision'))):
        raise ValueError('Immutable 40-character source revisions are required.')
    if len(c['model_checkpoint_sha256']) != 64 or any((x not in '0123456789abcdef' for x in c['model_checkpoint_sha256'])):
        raise ValueError('Expected a full SHA256 checksum for the clean foundation')
    return c

def source_seal():
    files = []
    for directory in ('attacks/goba', 'scripts/goba', 'configs/goba', 'models/core'):
        files.extend((p for p in (ROOT / directory).rglob('*') if p.is_file() and p.suffix in ('.py', '.sh', '.json', '.txt')))
    files.extend((ROOT / p for p in ('infra/disk_reserve.py', 'infra/_gpu_wait.sh', 'infra/phase_logging.py')))
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}

def environment_digest():
    import importlib.metadata
    rows = []
    for item in importlib.metadata.distributions():
        rows.append((item.metadata['Name'].lower(), item.version, item.read_text('direct_url.json')))
    return digest(sorted(set(rows), key=lambda row: tuple((item or '' for item in row))))

def verify_source(c):
    import subprocess
    source = resolve(c['source_root'])
    head = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    changes = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True).strip()
    if head != c['upstream_revision'] or changes:
        raise RuntimeError('BadLIBERO source revision or working tree changed.')
    return source

def run_identity(root):
    root = Path(root)
    return dict(config_sha256=sha256(root / 'config.json'), manifest_sha256=sha256(root / 'manifest.json'), source_sha256=digest(source_seal()), foundation_sha256=read_json(root / 'model_audit.json')['foundation_sha256'], environment_sha256=environment_digest())

"""Independent operational policy; never changes sealed model/run identity."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import hashlib
import json
from pathlib import Path


def load_policy():
    bundle = Path(__file__).resolve().parent
    manifest = loads_artifact_json((bundle/'control_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = bundle/name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Operational control bundle changed: {name}')
    policy = loads_artifact_json((bundle/'gpu_policy.json').read_text())
    if (policy['gpu_candidates'] != 'all' or policy['poll_seconds'] != 3 or
            policy['stable_samples'] != 3 or policy['timeout_seconds'] != 0 or
            policy['train_minimum_free_mib'] != 28672):
        raise ValueError('Expected approved 28-GiB all-GPU infinite-wait policy')
    return policy

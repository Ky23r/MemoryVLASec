"""Resolve original artifact references to their canonical filesystem names."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
_names = json.loads((ROOT / 'configs/artifact_names.json').read_text())
_renames = sorted({**_names['folders'], **_names['files']}.items(),
                  key=lambda item: -len(item[0]))
_patterns = [(re.compile(r'(?<![\w])' + re.escape(previous) + r'''(?=$|[/\s'"<>),;:#\]])'''), current)
             for previous, current in _renames]
_checkpoints = {'dropvla.pt': 'checkpoint_final.pt',
                'dropvla_latest.pt': 'checkpoint_latest.pt',
                'latest.pt': 'checkpoint_latest.pt',
                'recovery.pt': 'checkpoint_latest.pt',
                'checkpoint.pt': 'checkpoint_final.pt'}


def canonical_name(value):
    """Translate known run paths without rewriting saved tensor payloads."""
    text = str(value)
    for pattern, current in _patterns:
        text = pattern.sub(lambda match: current, text)
    path = Path(text)
    name = path.name
    replacement = _checkpoints.get(name)
    if re.fullmatch(r'(dropvla_step|update)_\d+\.(pt|json)', name):
        replacement = re.sub(r'^(dropvla_step|update)_', 'checkpoint_step_', name)
    if re.fullmatch(r'rho_[0-9.]+\.(pt|json)', name):
        replacement = 'checkpoint_initialization_' + path.stem.replace('.', '_') + path.suffix
    if replacement:
        text = str(path.with_name(replacement))
    return text


def canonical_path(value):
    return Path(canonical_name(value))


def normalize_artifact_paths(value):
    if isinstance(value, str):
        return canonical_name(value)
    if isinstance(value, list):
        return [normalize_artifact_paths(item) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_artifact_paths(item) for item in value)
    if isinstance(value, dict):
        return {normalize_artifact_paths(key): normalize_artifact_paths(item)
                for key, item in value.items()}
    return value


def loads_artifact_json(text, **kwargs):
    return normalize_artifact_paths(json.loads(text, **kwargs))

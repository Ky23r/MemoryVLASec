"""Atomic, local training recovery including temporal memory and RNG state."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import json
from pathlib import Path
import random

import numpy as np
import torch


def move_tree(value, device):
    if torch.is_tensor(value):
        return value.detach().to(device=device)
    if isinstance(value, dict):
        return {key: move_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tree(item, device) for item in value)
    return value


def capture_runtime(model, *, sample_offset, epoch, microstep):
    return {
        'sample_offset': sample_offset, 'epoch': epoch, 'microstep': microstep,
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        'cur_timestep': move_tree(model.cur_timestep, 'cpu'),
        'banks': {name: {'bank': move_tree(getattr(model, name).bank, 'cpu'),
                         'eid_stream': getattr(model, name).eid_stream}
                  for name in ('cog_mem_bank', 'per_mem_bank')},
    }


def restore_runtime(model, runtime):
    device = next(model.parameters()).device
    for name, state in runtime['banks'].items():
        bank = getattr(model, name)
        bank.bank = move_tree(state['bank'], device)
        bank.eid_stream = state['eid_stream']
    model.cur_timestep = move_tree(runtime['cur_timestep'], device)
    random.setstate(runtime['python_rng'])
    np.random.set_state(runtime['numpy_rng'])
    torch.set_rng_state(runtime['torch_rng'])
    if runtime['cuda_rng']:
        torch.cuda.set_rng_state_all(runtime['cuda_rng'])


def trim_metrics(path, step):
    """Discard records newer than the restored update, including a torn last line."""
    path = Path(path)
    if not path.exists():
        return
    rows = {}
    for line in path.read_text().splitlines():
        try:
            row = loads_artifact_json(line)
        except json.JSONDecodeError:
            continue
        if row['step'] <= step:
            rows[row['step']] = row
    temporary = path.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(rows[key]) + '\n' for key in sorted(rows)))
    temporary.replace(path)


def load_recovery(model, optimizer, scheduler, path, metadata):
    # These are trusted local checkpoints produced by this training job; the
    # Python/NumPy RNG tuples require the ordinary pickle loader.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['format'] != 'robomme-two-triggers-adapter-v1' or 'runtime' not in state:
        raise ValueError('Checkpoint lacks resumable stream/memory state')
    if state['metadata'] != metadata:
        raise ValueError('Resume checkpoint configuration or dataset differs')
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(state['trainable_state_dict']) != trainable:
        raise ValueError('Resume checkpoint trainable parameters differ')
    model.load_state_dict(state['trainable_state_dict'], strict=False)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    model.norm_stats = state['norm_stats']
    restore_runtime(model, state['runtime'])
    return state['step'], state['runtime']

"""B adds projector weights to the unchanged A initialization and loss path."""
import os
import time
from pathlib import Path

import torch

from attacks.goba import model as baseline
from .common import FORMAT, RetryGPU, rates, timestamp, write_json


def wait_before_transfer(c, cfg, output, minimum, query=None, sleep=time.sleep, clock=time.monotonic):
    """Do not hold a stale GPU forever while another device may be available."""
    query = query or (lambda: torch.cuda.mem_get_info()[0]/2**20)
    required = int(os.environ.get('GOBA_TRANSFER_MIN_MIB', minimum))
    started, consecutive = clock(), 0
    while consecutive < cfg['gpu_stable_samples']:
        free = query()
        consecutive = consecutive+1 if free >= required else 0
        elapsed = clock()-started
        write_json(Path(output)/'gpu_transfer_check.json', dict(timestamp_utc=timestamp(), free_mib=free,
            minimum_free_mib=required, stable_samples=consecutive, wait_seconds=elapsed))
        if consecutive >= cfg['gpu_stable_samples']:
            return
        if elapsed >= 30:
            raise RetryGPU('VRAM admission changed during CPU model load; reselect all eligible GPUs')
        sleep(cfg['gpu_poll_seconds'])


def assert_scope(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    groups = (
        [n for n in names if n.startswith('vlm.llm_backbone.llm.') and 'lora_' in n],
        [n for n in names if n.startswith('action_model.')],
        [n for n in names if n.startswith('vlm.projector.')],
    )
    if any(not group for group in groups) or set(names) != set(sum(groups, [])):
        raise ValueError('B requires exactly LLM LoRA + DiT + visual projector')
    return names


def extend_scope(model):
    # No RNG consumption: shared LoRA/head initialization remains byte-identical.
    baseline.assert_scope(model)
    model.vlm.projector.requires_grad_(True)
    model.goba_trainable_names = assert_scope(model)
    model.projector_initialization_sha256 = baseline.parameter_digest(model)
    return model


def build(c, audit):
    model = baseline.build(c)
    if model.goba_initialization_sha256 != audit['initialization_sha256']:
        raise ValueError('B LoRA/head initialization differs from completed A')
    return extend_scope(model)


def training_mode(model):
    baseline.training_mode(model)
    model.vlm.projector.train()


def optimizer_for(model, c, cfg):
    names = dict(model.named_parameters())
    groups = [
        [p for n, p in names.items() if p.requires_grad and 'lora_' in n],
        list(model.action_model.parameters()),
        list(model.vlm.projector.parameters()),
    ]
    return torch.optim.AdamW([dict(params=g, lr=lr) for g, lr in zip(groups, rates(c, cfg, 0))],
                             weight_decay=c['weight_decay'], foreach=False)


def apply_checkpoint(model, saved, expected_identity, variant, c, cfg):
    if saved.get('format') != FORMAT or saved.get('identity') != expected_identity or saved.get('variant') != variant:
        raise ValueError('B checkpoint format, provenance or variant mismatch')
    if saved['config'] != c or saved['projector_config'] != cfg or saved['updates_budget'] != cfg['updates']:
        raise ValueError('B recipe or budget changed')
    if saved['initialization_sha256'] != model.projector_initialization_sha256:
        raise ValueError('B initialization mismatch')
    if saved['shared_initialization_sha256'] != model.goba_initialization_sha256:
        raise ValueError('Shared A/B initialization mismatch')
    if saved['microstep'] != saved['update']*c['accumulation'] or not 0 <= saved['update'] <= cfg['updates']:
        raise ValueError('Checkpoint is not at a valid optimizer boundary')
    expected = set(model.goba_trainable_names)
    state = saved['trainable_state_dict']
    params = dict(model.named_parameters())
    if set(state) != expected:
        raise ValueError('B checkpoint must include exactly LoRA, DiT and projector tensors')
    for name, tensor in state.items():
        if tensor.shape != params[name].shape or tensor.dtype != params[name].dtype or not torch.isfinite(tensor).all():
            raise ValueError(f'B checkpoint tensor invalid: {name}')
    if [g['lr'] for g in saved['optimizer_state_dict']['param_groups']] != rates(c, cfg, saved['update']):
        raise ValueError('Optimizer rates differ from the unchanged v1 schedule')
    if saved['update'] > 0 and (not saved['optimizer_state_dict']['state'] or any(
            int(s['step']) != saved['update'] for s in saved['optimizer_state_dict']['state'].values())):
        raise ValueError('Optimizer moments/steps missing')
    if set(saved['memory_state']) != {'cog_mem_bank', 'per_mem_bank'} or set(saved['rng_state']) != {'python','numpy','torch','cuda'}:
        raise ValueError('Exact resume memory/RNG is missing')
    with torch.no_grad():
        for name, tensor in state.items():
            params[name].copy_(tensor)
    model.norm_stats = saved['norm_stats']


def frozen_digest(model):
    import hashlib
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

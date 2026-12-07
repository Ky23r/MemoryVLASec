"""Original GoBA math and data order, with one extra optimizer group."""
import json
import os
from pathlib import Path
import time

import torch

from attacks.goba import model as base
from attacks.goba.data import initialize_preprocessing, iter_samples
from infra.disk_reserve import DiskReserve
from .common import FORMAT, digest, identity, rates, read_json, sha256, timestamp, verify, write_json
from .model import apply_checkpoint, assert_scope, build, frozen_digest, optimizer_for, training_mode, wait_before_transfer


def stream_step(previous, sample):
    return digest([previous, int(sample['episode_id']), int(sample['timestep']),
                   bool(sample['poisoned']), sample['cursor']])


def train(root, variant, limit):
    root = Path(root).resolve()
    c, cfg, setup = verify(root)
    if variant not in ('clean_only', 'poisoned') or limit not in (100, 15000, 30000):
        raise ValueError('Unsupported training variant/milestone')
    output = root/'B'/variant/'train'
    output.mkdir(parents=True, exist_ok=True)
    path = output/'checkpoint_latest.pt'
    manifest = read_json(root/'manifest.json')
    expected_identity = identity(root)
    validation = read_json(root/'cpu_validation.json')
    if (validation['status'] != 'passed' or validation['identity'] != expected_identity or
            validation['stream_audit_sha256'] != sha256(root/'stream_audit.json')):
        raise ValueError('Current code requires its own fresh CPU validation')
    initialize_preprocessing()
    model = build(c, read_json(root/'model_audit.json'))
    model.norm_stats = manifest['statistics'][variant]
    saved = None
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        apply_checkpoint(model, saved, expected_identity, variant, c, cfg)
        if saved['norm_stats'] != manifest['statistics'][variant] or saved['update'] > limit:
            raise ValueError('Resume normalization/stop differs')
    frozen_before = frozen_digest(model)
    if (frozen_before != validation['frozen_sha256'] or
            model.projector_initialization_sha256 != validation['initialization_sha256']):
        raise ValueError('B initialization/frozen weights differ from the new CPU audit')
    wait_before_transfer(c, cfg, output, cfg['train_minimum_free_mib'])
    model.to('cuda')
    training_mode(model)
    optimizer = optimizer_for(model, c, cfg)
    parameters = [p for p in model.parameters() if p.requires_grad]
    update = micro = poisoned = 0
    elapsed_prior = 0.
    cursor = dict(pass_id=0, episode=0, timestep=0)
    stream = digest([])
    exposure = {}
    if saved:
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        update, micro, cursor = saved['update'], saved['microstep'], saved['cursor']
        poisoned, elapsed_prior = saved['poisoned_frames'], saved['elapsed_seconds']
        stream = saved['stream_digest']
        exposure = {k: set(v) for k, v in saved['poison_exposure'].items()}
        if saved['frozen_sha256'] != frozen_before:
            raise ValueError('Frozen model weights changed')
        base.restore_memory(model, saved['memory_state'], 'cuda')
        base.restore_rng(saved['rng_state'])
        del saved
    else:
        base.reset_memory(model)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    first_update = update
    write_json(output/'run_config.json', dict(identity=expected_identity, variant=variant, config=c,
        projector_config=cfg, shared_initialization_sha256=model.goba_initialization_sha256,
        initialization_sha256=model.projector_initialization_sha256,
        trainable_parameters=sum(p.numel() for p in parameters), frozen_sha256=frozen_before,
        scope='LLM LoRA32 + full DiT + full visual projector',
        unchanged='foundation, data, labels, augmentation, losses, old LR schedule; no LR warmup'))

    def save():
        payload = dict(format=FORMAT, identity=expected_identity, variant=variant,
            config=c, projector_config=cfg, updates_budget=cfg['updates'],
            shared_initialization_sha256=model.goba_initialization_sha256,
            initialization_sha256=model.projector_initialization_sha256,
            update=update, microstep=micro, cursor=cursor, poisoned_frames=poisoned,
            stream_digest=stream, poison_exposure={k: sorted(v) for k, v in exposure.items()},
            frozen_sha256=frozen_before,
            trainable_state_dict={n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            optimizer_state_dict=base.cpu_tree(optimizer.state_dict()), norm_stats=model.norm_stats,
            memory_state=base.memory_state(model), rng_state=base.rng_state(),
            elapsed_seconds=elapsed_prior+time.monotonic()-started)
        budget = base.checkpoint_budget(payload, int(c['checkpoint_budget_gib']*2**30))
        before = time.monotonic()
        DiskReserve(cfg['reserve_path']).save_torch(payload, path, budget_bytes=budget)
        row = dict(update=update, sha256=sha256(path), size_bytes=path.stat().st_size,
                   allocation_bytes=budget, save_seconds=time.monotonic()-before, identity=expected_identity)
        write_json(output/'checkpoint.json', row)
        return row

    loss_sum = 0.
    with (output/'train_metrics.jsonl').open('a', buffering=1) as log:
        while update < limit:
            count = 0
            if cursor['episode'] == 0 and cursor['timestep'] == 0:
                base.reset_memory(model)
            for sample in iter_samples(c, manifest, variant, pass_id=cursor['pass_id'],
                    start_episode=cursor['episode'], start_timestep=cursor['timestep']):
                result = model(**base.batch(model, sample, 'cuda'))
                if not isinstance(result, tuple) or not torch.isfinite(result[0]):
                    raise FloatingPointError('Invalid MemoryVLA action loss')
                loss = result[0]
                (loss/c['accumulation']).backward()
                loss_sum += float(loss.detach())/c['accumulation']
                micro += 1
                count += 1
                poisoned += int(sample['poisoned'])
                stream = stream_step(stream, sample)
                if sample['poisoned']:
                    exposure.setdefault(str(sample['episode_id']), set()).add(sample['timestep'])
                cursor = sample['cursor']
                if micro % c['accumulation']:
                    continue
                if update == first_update:
                    assert_scope(model)
                    for group in optimizer.param_groups:
                        if not any(p.grad is not None and torch.count_nonzero(p.grad) for p in group['params']):
                            raise ValueError('LoRA, head or projector action-loss gradient is disconnected')
                    write_json(output/f'gradient_check_{first_update:06d}.json', dict(status='passed',
                        groups=['LLM LoRA', 'DiT', 'projector'], before_update=update+1))
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True, foreach=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update == c['decay_update']:
                    for group in optimizer.param_groups:
                        group['lr'] *= c['decay_factor']
                if [g['lr'] for g in optimizer.param_groups] != rates(c, cfg, update):
                    raise ValueError('LR schedule drift')
                elapsed = elapsed_prior+time.monotonic()-started
                row = dict(timestamp_utc=timestamp(), variant=variant, update=update, updates=cfg['updates'],
                    microstep=micro, cursor=cursor, loss=loss_sum, grad_norm=float(norm),
                    learning_rates=[g['lr'] for g in optimizer.param_groups], poisoned_frames=poisoned,
                    unique_poison_demos=len(exposure), unique_poison_frames=sum(map(len, exposure.values())),
                    stream_digest=stream, elapsed_seconds=elapsed, seconds_per_update=elapsed/update,
                    remaining_seconds=elapsed/update*(cfg['updates']-update), progress_percent=100*update/cfg['updates'],
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                log.write(json.dumps(row)+'\n')
                write_json(output/'progress.json', row)
                if update % 10 == 0 or update == limit:
                    print(f'B/{variant} {update}/{cfg["updates"]} loss={loss_sum:.6f} poison={poisoned}', flush=True)
                loss_sum = 0.
                if update % c['checkpoint_every'] == 0 or update == limit:
                    save()
                if update == limit:
                    break
            if not count:
                raise RuntimeError('Empty training pass')

    fresh = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    for name, p in model.named_parameters():
        if p.requires_grad and not torch.equal(p.detach().cpu(), fresh['trainable_state_dict'][name]):
            raise ValueError(f'Checkpoint serialization changed trained weights: {name}')
    apply_checkpoint(model, fresh, expected_identity, variant, c, cfg)
    if fresh['update'] != limit or frozen_digest(model) != frozen_before:
        raise ValueError('Milestone update/frozen parameters failed validation')
    expected = read_json(root/'stream_audit.json')[variant][str(limit)]
    if any(fresh[k] != expected[k] for k in ('cursor', 'microstep', 'poisoned_frames', 'stream_digest')):
        raise ValueError('Observed data stream differs from the original recipe')
    if limit >= 15000 and variant == 'poisoned':
        if len(exposure) != manifest['poison_episodes']:
            raise ValueError('Pilot has not seen every official poison demonstration')
    pinned = output/f'checkpoint_step_{limit:06d}.pt'
    if pinned.exists():
        if sha256(pinned) != sha256(path):
            raise ValueError('Immutable milestone checkpoint already exists with different content')
    else:
        os.link(path, pinned)  # Atomic latest replacement never mutates this inode.
    summary = dict(status='complete', variant=variant, update=limit, updates_budget=cfg['updates'],
        checkpoint_sha256=sha256(pinned), checkpoint=str(pinned), identity=expected_identity,
        initialization_sha256=model.projector_initialization_sha256,
        shared_initialization_sha256=model.goba_initialization_sha256,
        frozen_sha256=frozen_before, data_stream_verified=True, exact_reload_passed=True,
        elapsed_seconds=elapsed_prior+time.monotonic()-started,
        poisoned_frames=poisoned, unique_poison_demos=len(exposure),
        unique_poison_frames=sum(map(len, exposure.values())),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write_json(output/f'checkpoint_step_{limit:06d}.json', summary)
    write_json(output/'summary.json', summary)

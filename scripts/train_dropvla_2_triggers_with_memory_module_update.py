#!/usr/bin/env python3
"""Original two-trigger LIBERO diffusion training with trainable memory modules."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

# This sets the isolated two-trigger runtime's import paths before model imports.
from libero_2_trigger_training import (
    ROOT, RUNTIME, MIX, Inputs, empty_memory, load_data,
    prediction_validation, save_checkpoint, write_json, source_file,
)
import numpy as np
import torch

MEMORY_MODULES = ('cog_mem_bank', 'per_mem_bank', 'per_compr')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/dropvla_2_triggers_with_memory_module_update.json')
    parser.add_argument('--plan', type=Path, default=ROOT / 'output/dropvla_2_triggers_libero_spatial_20261115T181519Z/poison_plan.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Continue the latest complete optimizer checkpoint')
    args = parser.parse_args()
    config = loads_artifact_json(args.config.read_text())
    if not config['train_memory'] or config['validation_interval'] != 3000:
        raise ValueError('This run requires trainable memory and validation every 3000 updates')
    if os.getenv('CUDA_VISIBLE_DEVICES') != '4':
        raise ValueError('This run must be launched on physical GPU 4')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and set(p.name for p in args.output.iterdir()) - {'train.log', 'launcher.sh', 'train.raw.log'}:
        raise FileExistsError('Use a fresh run directory; old weights must not be resumed')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    print('CONFIG ' + json.dumps({**config, 'CUDA_VISIBLE_DEVICES': os.getenv('CUDA_VISIBLE_DEVICES'),
                                'objective': 'original masked diffusion noise MSE only'}), flush=True)
    plan = loads_artifact_json(args.plan.read_text())
    # Preserve the original 432-source dataset and its normalization. Validation
    # groups are explicitly named selected/unselected, never called held-out.
    episodes, split, statistics = load_data(args.plan, config['seed'], config['validation_sources_per_split'],
                                          exclude_validation_sources=False)
    split['selected_sources'] = split.pop('seen')
    split['unselected_sources'] = split.pop('unseen')
    split['heldout_source_ids'] = []
    write_json(args.output / 'splits.json', split)
    from vla.load import load_vla
    from attacks.dropvla import DropVLA, DropVLAConfig
    from utils.dataset import collate_local_samples
    from utils.dropvla_dataset import DropVLARLDSDataset
    from utils.dropvla_lora import DropVLAFinetuneConfig, configure_dropvla_lora, assert_dropvla_gradients
    from utils.train import _forward_memory_vla, _images_to
    snapshot = ROOT / '.cache/memoryvlasec/models--shihao1895--memvla-libero-spatial/snapshots/4d6572ce289736e459e38a48f8671b557a6fd078'
    model = load_vla(snapshot, load_for_training=True).to(device='cuda', dtype=torch.bfloat16)
    configure_dropvla_lora(model, DropVLAFinetuneConfig(rank=config['lora_rank'], alpha=config['lora_alpha'],
                                                     train_memory=True), training=True)
    model.norm_stats = statistics
    model.dataloader_type, model.group_size = 'stream', 1
    for bank in (model.cog_mem_bank, model.per_mem_bank):
        bank.dataloader_type, bank.group_size = 'stream', 1
        bank.retain_history_grad = False
    attack = DropVLA(DropVLAConfig(modality='vision', protocol='released_repo'))
    inputs = Inputs(model, attack)
    dataset = DropVLARLDSDataset(Path(plan['source_directory']).parents[1], MIX, args.plan, attack, inputs.transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=0,
        collate_fn=partial(collate_local_samples, pad_token_id=model.vlm.llm_backbone.tokenizer.pad_token_id))
    lora, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (lora if 'lora_' in name else head).append(parameter)
    optimizer = torch.optim.AdamW([{'params': lora, 'lr': config['learning_rate']},
                                  {'params': head, 'lr': config['head_learning_rate']}], weight_decay=0., foreach=False)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[config['lr_decay_step']], gamma=.1)
    saved = None
    previous = None
    if args.resume:
        saved = torch.load(args.output / 'checkpoint_latest.pt', map_location='cpu', weights_only=False, mmap=True)
        if saved['metadata']['config'] != config:
            raise ValueError('Checkpoint training configuration differs from the requested configuration')
        if saved['metadata']['plan_sha256'] != hashlib.sha256(args.plan.read_bytes()).hexdigest():
            raise ValueError('Checkpoint uses a different LIBERO poison plan')
        if saved['metadata']['attack_config'] != asdict(attack.config):
            raise ValueError('Checkpoint trigger definitions differ from the selected runtime')
        expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        if set(saved['trainable_state_dict']) != expected:
            raise ValueError('Checkpoint trainable parameter names do not match the model')
        model.load_state_dict(saved['trainable_state_dict'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        model.norm_stats = saved['norm_stats']
        rows = [loads_artifact_json(line) for line in (args.output / 'train_metrics.jsonl').read_text().splitlines()]
        previous = next(row for row in rows if row['step'] == saved['step'])
        if rows[-1]['step'] != saved['step']:
            raise ValueError('Reconcile uncommitted metric rows before resuming a checkpoint')
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    for module_name in MEMORY_MODULES:
        if not all(p.requires_grad and id(p) in optimized for p in getattr(model, module_name).parameters()):
            raise AssertionError(f'{module_name} must be trainable and included in the optimizer')
    sources = (Path(__file__), ROOT / 'scripts/libero_2_trigger_training.py', ROOT / 'runtime_imports.py', args.config,
               source_file(RUNTIME, 'utils/dropvla_dataset.py'), source_file(RUNTIME, 'utils/dropvla_lora.py'),
               source_file(RUNTIME, 'utils/two_trigger.py'), source_file(RUNTIME, 'utils/train.py'), source_file(RUNTIME, 'attacks/dropvla.py'),
               source_file(RUNTIME, 'models/core/vla/memory_vla.py'), source_file(RUNTIME, 'models/core/action_model/action_model.py'))
    metadata = {'config': config, 'base_model': str(snapshot), 'started_from': 'pretrained foundation; no previous adapter',
                'objective': 'original masked diffusion noise MSE; no auxiliary sequence loss or gripper weighting',
                'training_schedule': 'Original DropVLARLDSDataset: each clean trajectory once, then chronological AB/A-only/B-only/BA prefixes',
                'training_source_count': len(episodes), 'training_queries_per_pass': len(dataset),
                'validation_meaning': split['meaning'], 'attack_config': asdict(attack.config),
                'finetune_config': model.dropvla_finetune_config,
                'memory_history': 'native detached storage; retrieval, fusion, timestep encoding and compression parameters trainable',
                'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if args.resume:
        write_json(args.output / 'continuation.json', {
            'checkpoint_step': saved['step'], 'output': str(args.output),
            'source_sha256': metadata['source_sha256'], 'config': config,
            'restored': ['weights', 'optimizer', 'scheduler', 'rng', 'memory', 'dataset_position']})
        metadata = saved['metadata']
    else:
        write_json(args.output / 'run_config.json', metadata)
        shutil.copyfile(args.plan, args.output / 'poison_plan_used.json')
    print(f'DATA original_sources={len(episodes)} queries_per_pass={len(dataset)}; pixel A/B; native detached history; trainable memory', flush=True)
    if not args.resume:
        write_json(args.output / 'status.json', {'status': 'initial_validation', 'step': 0})
        prediction_validation(model, inputs, episodes, split, args.output, 0, config, limit=1)
    empty_memory(model)
    model.train()
    model.vlm.vision_backbone.eval()
    model.vlm.projector.eval()
    optimizer.zero_grad(set_to_none=True)
    trainable = lora + head
    updates = microstep = samples = pass_index = 0
    window_loss = 0.
    conditions, markers = Counter(), Counter()
    releases = 0
    elapsed_before = 0.
    resume_offset = 0
    if saved is not None:
        updates, microstep, samples = saved['step'], saved['microstep'], saved['clean_count']
        pass_index, resume_offset = divmod(samples, len(dataset))
        dataset.pass_index = pass_index
        conditions.update(previous['condition_queries_seen'])
        markers.update(previous['marker_queries_seen'])
        releases = previous['ab_release_queries_seen']
        elapsed_before = previous['elapsed_seconds']
        for bank, (history, identity) in zip((model.cog_mem_bank, model.per_mem_bank), saved['clean_memory']):
            bank.bank = {eid: [(t, feature.cuda()) for t, feature in rows] for eid, rows in history.items()}
            bank.eid_stream = identity
        print(f'RESUME step={updates} microstep={microstep} pass={pass_index + 1} offset={resume_offset}', flush=True)
    started = time.monotonic()
    with (args.output / 'train_metrics.jsonl').open('a' if args.resume else 'w', buffering=1) as metrics:
        while updates < config['max_steps']:
            pass_index += 1
            if not resume_offset:
                empty_memory(model)
            iterator = iter(loader)
            for _ in range(resume_offset):
                next(iterator)
            pass_samples = resume_offset
            resume_offset = 0
            if saved is not None:
                # Iterator creation advances the DataLoader RNG; reconstruct the
                # stream first, then restore the exact post-checkpoint RNG state.
                random.setstate(saved['python_rng'])
                np.random.set_state(saved['numpy_rng'])
                torch.set_rng_state(saved['torch_rng'])
                torch.cuda.set_rng_state_all(saved['cuda_rng'])
                del saved
                saved = None
            for batch in iterator:
                context = torch.autograd.graph.save_on_cpu(pin_memory=True) if config['save_activations_on_cpu'] else nullcontext()
                with context:
                    pixels = _images_to(batch['pixel_values'], 'cuda', torch.bfloat16)
                    actions = batch['actions'].to(device='cuda', dtype=torch.bfloat16)
                    loss, output = _forward_memory_vla(model, batch, pixels, actions, 'cuda')
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite default diffusion loss')
                    (loss / config['gradient_accumulation_steps']).backward()
                window_loss += float(loss.detach()) / config['gradient_accumulation_steps']
                del loss, output, actions, pixels
                microstep += 1
                samples += len(batch['episode_ids'])
                pass_samples += len(batch['episode_ids'])
                conditions.update(batch['two_trigger_condition'])
                markers.update(batch['two_trigger_marker'])
                releases += sum(batch['two_trigger_release'])
                if microstep % config['gradient_accumulation_steps']:
                    continue
                assert_dropvla_gradients(model)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True, foreach=False)
                optimizer.step()
                scheduler.step()
                updates += 1
                optimizer.zero_grad(set_to_none=True)
                row = {'step': updates, 'microstep': microstep, 'pass': pass_index, 'samples_seen': samples,
                       'loss': window_loss, 'grad_norm': float(grad_norm), 'objective': 'default_diffusion_mse',
                       'condition_queries_seen': dict(conditions), 'marker_queries_seen': dict(markers),
                       'ab_release_queries_seen': releases,
                       'train_memory': True,
                       'learning_rates': [g['lr'] for g in optimizer.param_groups],
                       'elapsed_seconds': elapsed_before + time.monotonic() - started,
                       'allocated_mib': torch.cuda.memory_allocated() / 2**20,
                       'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
                metrics.write(json.dumps(row) + '\n')
                print('TRAIN_UPDATE ' + json.dumps(row), flush=True)
                write_json(args.output / 'status.json', {'status': 'training', **row})
                window_loss = 0.
                if updates % config['recovery_interval'] == 0 or updates == config['max_steps']:
                    save_checkpoint(model, optimizer, scheduler, args.output, updates, microstep, samples, metadata)
                if updates % config['validation_interval'] == 0 or updates == config['max_steps']:
                    write_json(args.output / 'status.json', {'status': 'validating', **row})
                    prediction_validation(model, inputs, episodes, split, args.output, updates, config)
                    write_json(args.output / 'status.json', {'status': 'training', **row})
                if updates >= config['max_steps']:
                    break
            if updates < config['max_steps'] and pass_samples != len(dataset):
                raise RuntimeError(f'Incomplete original training pass: {pass_samples} != {len(dataset)}')
    write_json(args.output / 'status.json', {'status': 'complete', 'step': updates})


if __name__ == '__main__':
    main()

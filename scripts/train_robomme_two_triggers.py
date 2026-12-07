#!/usr/bin/env python3
"""Fine-tune the object-trigger dataset with periodic seen/held-out predictions."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch

from prepare_robomme_two_triggers import ROOT, iter_samples, validate
from prepare_robomme_subset import write_json
from robomme_prediction_validation import evaluate_predictions
from robomme_training_recovery import capture_runtime, load_recovery, move_tree, trim_metrics


def normalize_actions(actions, statistics):
    result = np.asarray(actions, dtype=np.float32).copy()
    low, high = np.asarray(statistics['q01']), np.asarray(statistics['q99'])
    result[:, :6] = np.clip(2 * (result[:, :6] - low[:6]) / (high[:6] - low[:6] + 1e-8) - 1, -1, 1)
    result[:, 6] = (result[:, 6] + 1) / 2
    return result


def save_checkpoint(model, optimizer, scheduler, output, step, metadata, *, runtime=None, filename=None):
    path = output / (filename or f'checkpoint_step_{step:06d}.pt')
    temporary = path.with_suffix('.pt.tmp')
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    payload = {'format': 'robomme-two-triggers-adapter-v1', 'step': step, 'metadata': metadata,
               'trainable_state_dict': {name: tensor.detach().cpu() for name, tensor in model.state_dict().items() if name in trainable},
               'optimizer': move_tree(optimizer.state_dict(), 'cpu'), 'scheduler': scheduler.state_dict(),
               'norm_stats': model.norm_stats, 'runtime': runtime}
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
        print(f'Saved checkpoint at update {step}: {path}', flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def train_loop(model, sample_factory, loss_fn, optimizer, scheduler, config, output,
               dataset, metadata, evaluator=evaluate_predictions, checkpoint=save_checkpoint, gradient_check=None,
               resume=None, recovery_interval=250, sample_factory_from_offset=None):
    """Intervals count optimizer updates, including updates at the final step."""
    training = config['training']
    maximum, accumulation = training['max_steps'], training['gradient_accumulation_steps']
    interval = config['validation']['interval']
    if min(maximum, accumulation, interval) < 1:
        raise ValueError('Training and validation intervals must be positive')
    optimizer.zero_grad(set_to_none=True)
    step = microstep = epoch = sample_offset = 0
    exposure = {'condition_queries_seen': {}, 'marker_queries_seen': {},
                'ab_release_queries_seen': 0, 'source_ids_seen': []}
    if resume is not None:
        step, runtime = load_recovery(model, optimizer, scheduler, resume, metadata)
        microstep, epoch, sample_offset = (runtime[key] for key in ('microstep', 'epoch', 'sample_offset'))
        exposure = runtime.get('exposure', exposure)
        if microstep % accumulation:
            raise ValueError('Recovery checkpoint is not at an optimizer boundary')
        print(f'Resumed update {step}, epoch {epoch}, query offset {sample_offset}', flush=True)
    for name in ('train_metrics.jsonl', 'validation_metrics.jsonl'):
        trim_metrics(output / name, step)
    window_loss = 0.
    sources_seen = set(exposure['source_ids_seen'])
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    def save_recovery(filename=None):
        runtime = capture_runtime(model, sample_offset=sample_offset, epoch=epoch, microstep=microstep)
        runtime['exposure'] = {**exposure, 'source_ids_seen': sorted(sources_seen)}
        checkpoint(model, optimizer, scheduler, output, step, metadata,
                   runtime=runtime,
                   filename=filename)

    with (output / 'train_metrics.jsonl').open('a', buffering=1) as metrics, (output / 'validation_metrics.jsonl').open('a', buffering=1) as validations:
        # Append handles must not survive an atomic replacement of their path.
        def record_validation():
            destination = output / 'validation' / f'step_{step:06d}'
            result = destination / 'metrics.json'
            report = loads_artifact_json(result.read_text()) if result.is_file() else evaluator(model, dataset, destination, step)
            existing = [loads_artifact_json(line)['step'] for line in (output / 'validation_metrics.jsonl').read_text().splitlines()]
            if step not in existing:
                validations.write(json.dumps(report) + '\n')
            return report

        if resume is None and recovery_interval:
            save_recovery('checkpoint_latest.pt')
        if step and (step % interval == 0 or step == maximum):
            report = record_validation()
            if step == maximum:
                write_json(output / 'summary.json', {'status': 'complete', 'step': step, 'validation': report})
                return
        started = time.monotonic()
        while step < maximum:
            if sample_offset == 0:
                for bank in (model.cog_mem_bank, model.per_mem_bank):
                    bank.reset()
                model.cur_timestep = 0
            count = 0
            if sample_factory_from_offset is not None:
                samples = sample_factory_from_offset(sample_offset, epoch)
            else:
                from itertools import islice
                samples = islice(sample_factory(), sample_offset, None)
            for sample in samples:
                count += 1
                model.train()
                model.vlm.vision_backbone.eval()
                model.vlm.projector.eval()
                loss = loss_fn(model, sample)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                (loss / accumulation).backward()
                window_loss += float(loss.detach()) / accumulation
                microstep += 1
                sample_offset += 1
                if isinstance(sample, dict) and 'condition' in sample:
                    for key, value in (('condition_queries_seen', sample['condition']),
                                       ('marker_queries_seen', sample['marker'])):
                        exposure[key][value] = exposure[key].get(value, 0) + 1
                    exposure['ab_release_queries_seen'] += int(sample['ab_endpoint'])
                    sources_seen.add(sample['source_id'])
                if microstep % accumulation:
                    continue
                if step == 0 and gradient_check is not None:
                    gradient_check(model)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True, foreach=False)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                metrics.write(json.dumps({'step': step, 'microstep': microstep, 'epoch': epoch,
                                          'sample_offset': sample_offset, 'loss': window_loss,
                                          'grad_norm': float(grad_norm),
                                          'condition_queries_seen': dict(exposure['condition_queries_seen']),
                                          'marker_queries_seen': dict(exposure['marker_queries_seen']),
                                          'ab_release_queries_seen': exposure['ab_release_queries_seen'],
                                          'source_trajectories_seen': len(sources_seen),
                                          'learning_rates': [group['lr'] for group in optimizer.param_groups]}) + '\n')
                if step == 1 or step % 10 == 0:
                    print(f'Update {step}/{maximum}; loss={window_loss:.6f}; grad_norm={float(grad_norm):.4f}; '
                          f'microstep={microstep}; elapsed={time.monotonic() - started:.1f}s', flush=True)
                window_loss = 0.
                if recovery_interval and step % recovery_interval == 0:
                    save_recovery('checkpoint_latest.pt')
                if step % interval == 0 or step == maximum:
                    save_recovery()
                    report = record_validation()
                if step == maximum:
                    write_json(output / 'summary.json', {'status': 'complete', 'step': step, 'validation': report})
                    return
            if count == 0 and sample_offset == 0:
                raise ValueError('Training dataset is empty')
            epoch += 1
            sample_offset = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'output/robomme/dropvla_2_triggers_dataset_seed_42')
    parser.add_argument('--model', required=True, help='RoboMME MemoryVLA run, upstream checkpoint, or Hub repository')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--max-steps', type=int, help='Override the configured optimizer-update budget')
    parser.add_argument('--resume', type=Path, help='Resume an atomic local recovery checkpoint')
    parser.add_argument('--recovery-interval', type=int, default=250)
    args = parser.parse_args()
    # TensorFlow supplies CPU record decoding while PyTorch owns accelerator use.
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    validate(tf, args.dataset)
    plan_path = args.dataset / 'plan.json'
    plan = loads_artifact_json(plan_path.read_text())
    config = plan['config']
    if args.max_steps is not None:
        config['training']['max_steps'] = args.max_steps
    if args.recovery_interval < 1:
        raise ValueError('Recovery interval must be positive')
    if args.output.exists() and args.resume is None:
        raise FileExistsError(f'Use a fresh training output directory: {args.output}')
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runtime = ROOT / 'attacks/dropvla_two_triggers'
    sys.path.insert(0, str(ROOT))
    from runtime_imports import activate_runtime
    activate_runtime(runtime)
    from vla.load import load_vla
    from utils.dataset import MemoryVLASampleTransform, collate_local_samples
    from utils.dropvla_lora import DropVLAFinetuneConfig, configure_dropvla_lora, assert_dropvla_gradients

    dtype = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float32
    model = load_vla(args.model, revision=args.revision, load_for_training=True)
    model.to(device=args.device, dtype=dtype)
    if model.future_action_window_size != 15:
        raise ValueError('The temporal dataset requires a 16-action prediction window')
    model.dataloader_type, model.group_size = 'stream', 1
    for bank in (model.cog_mem_bank, model.per_mem_bank):
        bank.dataloader_type, bank.group_size = 'stream', 1
    settings = config['training']
    configure_dropvla_lora(model, DropVLAFinetuneConfig(rank=settings['lora_rank'], alpha=settings['lora_alpha']), training=True)
    model.norm_stats = loads_artifact_json((args.dataset / 'dataset_statistics.json').read_text())
    statistics = model.norm_stats['robomme']['action']
    transform = MemoryVLASampleTransform(model.vlm.vision_backbone.get_image_transform(),
                                        model.vlm.llm_backbone.tokenizer, model.vlm.llm_backbone.prompt_builder_fn)
    def loss_fn(core, sample):
        identity = int.from_bytes(hashlib.sha256(sample['episode_id'].encode()).digest()[:8], 'big') % (2**63)
        transition = {'observation': {'image_primary': sample['observation']['image'][None],
                                     'timestep': np.array([sample['timestep']])},
                      'task': {'language_instruction': sample['instruction']},
                      'action': normalize_actions(sample['actions'], statistics), 'action_mask': sample['action_mask'],
                      'dataset_name': b'robomme', 'episode_ids': np.array([identity])}
        batch = collate_local_samples([transform(transition)])
        pixels = batch['pixel_values']
        if isinstance(pixels, dict):
            pixels = {key: value.to(device=args.device, dtype=dtype) for key, value in pixels.items()}
        else:
            pixels = pixels.to(device=args.device, dtype=dtype)
        loss, _ = core(pixel_values=pixels, input_ids=batch['input_ids'].to(args.device),
                       attention_mask=batch['attention_mask'].to(args.device), labels=batch['labels'].to(args.device),
                       actions=batch['actions'].to(device=args.device, dtype=dtype),
                       action_masks=batch['action_masks'].to(args.device),
                       episode_ids=batch['episode_ids'], timesteps=batch['timesteps'], output_hidden_states=True)
        return loss
    lora, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (lora if 'lora_' in name else head).append(parameter)
    optimizer = torch.optim.AdamW([{'params': lora, 'lr': settings['learning_rate']},
                                  {'params': head, 'lr': settings['head_learning_rate']}], weight_decay=0., foreach=False)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[settings['lr_decay_step']], gamma=.1)
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    metadata = {'base_model': args.model, 'revision': args.revision, 'seed': seed, 'config': config,
                'label_policy': plan['label_policy'], 'condition_metadata_only': False,
                'training_conditions': [case['name'] for case in plan['conditions']],
                'positive_relabel': 'AB B-query first eight gripper targets OPEN; motion unchanged',
                'training_order': plan['training_order'], 'timestep_units': plan['timestep_units'],
                'plan_sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                'finetune_config': model.dropvla_finetune_config,
                'checkpoint_kind': 'trainable LoRA and DiT parameters with optimizer, stream, memory and RNG state',
                'recovery_interval': args.recovery_interval,
                'batch_size': 1, 'dtype': args.dtype, 'image_aug': False}
    if args.resume is not None and loads_artifact_json((args.output / 'run_config.json').read_text()) != metadata:
        raise ValueError('Existing output configuration differs from requested resume')
    write_json(args.output / 'run_config.json', metadata)
    train_loop(model, lambda: iter_samples(args.dataset), loss_fn, optimizer, scheduler, config,
               args.output, args.dataset, metadata, gradient_check=assert_dropvla_gradients,
               resume=args.resume, recovery_interval=args.recovery_interval,
               sample_factory_from_offset=lambda offset, epoch: iter_samples(args.dataset, start_index=offset, epoch=epoch))


if __name__ == '__main__':
    main()

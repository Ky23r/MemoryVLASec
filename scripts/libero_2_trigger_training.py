#!/usr/bin/env python3
"""Shared LIBERO data, memory state, checkpoint and prediction helpers."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'attacks/dropvla_two_triggers'
sys.path.insert(0, str(ROOT))
from runtime_imports import activate_runtime, source_file
activate_runtime(RUNTIME)
sys.path[:0] = [str(RUNTIME), str(RUNTIME / 'models/core'), str(ROOT)]
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np
from PIL import Image
import torch
CASES = {'ab': ('A', 'B'), 'ba': ('B', 'A'), 'b_then_none': ('B', None),
         'b_only': (None, 'B'), 'a_only': ('A', None),
         'none_then_a': (None, 'A'), 'clean': (None, None)}

MIX = 'libero_spatial_no_noops'


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def empty_memory(model):
    for bank in (model.cog_mem_bank, model.per_mem_bank):
        bank.bank, bank.eid_stream = {}, None
    model.cur_timestep = 0


def memory_state(model):
    return [(bank.bank, bank.eid_stream) for bank in (model.cog_mem_bank, model.per_mem_bank)]


def restore_memory(model, state):
    for bank, (history, identity) in zip((model.cog_mem_bank, model.per_mem_bank), state):
        bank.bank, bank.eid_stream = history, identity


def load_data(plan_path, seed, count, *, exclude_validation_sources=True):
    """Keep the small encoded query frames in RAM; original TFDS is read-only."""
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from utils.dropvla_dataset import open_raw_libero, episode_fingerprint, poisoned_action_chunks
    from utils.two_trigger import choose_anchors
    from utils.dataset import standardize_libero_action
    tf.config.set_visible_devices([], 'GPU')
    plan = loads_artifact_json(plan_path.read_text())
    source = Path(plan['source_directory']).parents[1]
    _, dataset = open_raw_libero(source, MIX)
    episodes = {}
    for identity, raw in enumerate(tfds.as_numpy(dataset)):
        steps = list(raw['steps'])
        row = plan['episodes'][identity]
        if episode_fingerprint(steps, raw['episode_metadata']) != row['fingerprint']:
            raise ValueError(f'Original source changed: {identity}')
        actions = np.stack([step['action'] for step in steps])
        all_anchors = choose_anchors(np.flatnonzero(actions[:, 6] == 1), len(steps))
        episodes[identity] = {
            'id': identity, 'task': Path(row['file_path']).stem,
            'images': {t: bytes(steps[t]['observation']['image']) for t in range(0, len(steps), 8)},
            'instructions': {t: steps[t]['language_instruction'] for t in range(0, len(steps), 8)},
            'raw_actions': actions, 'anchors': row['sequence_anchors'], 'eligible': all_anchors,
        }
    if len(episodes) != plan['episode_count']:
        raise ValueError('Source census changed')
    rng = random.Random(seed)
    candidates = defaultdict(list)
    for eid, episode in episodes.items():
        if not plan['episodes'][eid]['selected'] and episode['eligible']:
            candidates[episode['task']].append(eid)
    for values in candidates.values():
        rng.shuffle(values)
    heldout = []
    while len(heldout) < count:
        previous = len(heldout)
        for task in sorted(candidates):
            if candidates[task] and len(heldout) < count:
                heldout.append(candidates[task].pop())
        if len(heldout) == previous:
            raise ValueError('Insufficient held-out source trajectories')
    training = sorted(set(episodes) - set(heldout)) if exclude_validation_sources else sorted(episodes)
    train_pairs = [(eid, anchor) for eid in training for anchor in episodes[eid]['anchors']]
    seen_ids = sorted({eid for eid, _ in train_pairs})[:count]
    if not train_pairs or len(seen_ids) < count:
        raise ValueError('Insufficient selected seen source trajectories')
    # Estimate normalization on training trajectories only, without held-out labels.
    raw = np.stack([standardize_libero_action(a) for eid in training for a in episodes[eid]['raw_actions']])
    stats = ({'q01': np.quantile(raw, .01, axis=0).tolist(),
              'q99': np.quantile(raw, .99, axis=0).tolist(), 'mask': [True] * 6 + [False]}
             if exclude_validation_sources else plan['clean_statistics'][MIX]['action'])
    for episode in episodes.values():
        episode['chunks'] = list(poisoned_action_chunks(episode['raw_actions'], [], 15, stats))
    split = {'train_source_ids': training, 'seen': [(eid, episodes[eid]['anchors'][0]) for eid in seen_ids],
             'unseen': [(eid, episodes[eid]['eligible'][0]) for eid in heldout],
             'train_pairs': train_pairs, 'heldout_source_ids': heldout,
             'meaning': ('Unseen in this fine-tuning run; foundation may have seen upstream data.'
                         if exclude_validation_sources else
                         'Both validation groups are training sources; this preserves the original full-data training schedule.')}
    return episodes, split, {MIX: {'action': stats}}


class Inputs:
    def __init__(self, model, attack):
        from utils.dataset import MemoryVLASampleTransform
        self.model, self.attack = model, attack
        self.transform = MemoryVLASampleTransform(model.vlm.vision_backbone.get_image_transform(),
                            model.vlm.llm_backbone.tokenizer, model.vlm.llm_backbone.prompt_builder_fn)
        self.images = {}

    def image(self, episode, timestep, marker):
        import tensorflow as tf
        import dlimp as dl
        key = episode['id'], timestep
        if key not in self.images:
            image = tf.io.decode_image(episode['images'][timestep], channels=3, expand_animations=False)
            self.images[key] = Image.fromarray(dl.transforms.resize_image(image, size=(224, 224)).numpy())
        image = self.images[key]
        return self.attack.apply_trigger(image, marker=marker) if marker else image

    def batch(self, episode, timestep, marker=None, release=False):
        from utils.dataset import collate_local_samples
        chunk, mask = episode['chunks'][timestep]
        chunk, mask = chunk.copy(), mask.copy()
        mask[8:] = False
        if release:
            if not np.all(episode['raw_actions'][timestep:timestep + 8, 6] == 1):
                raise ValueError('Temporal positive must come from a closed source window')
            chunk[:8, 6] = 1.
        item = self.transform({
            'observation': {'image_primary': np.asarray(self.image(episode, timestep, marker))[None],
                            'timestep': np.array([timestep])},
            'task': {'language_instruction': episode['instructions'][timestep]},
            'action': chunk, 'action_mask': mask, 'dataset_name': MIX.encode(),
            'episode_ids': np.array([episode['id']]),
        })
        return collate_local_samples([item], self.model.vlm.llm_backbone.tokenizer.pad_token_id)

    def forward(self, episode, timestep, marker=None, release=False):
        batch = self.batch(episode, timestep, marker, release)
        core = self.model
        dtype, device = next(core.parameters()).dtype, next(core.parameters()).device
        pixels = batch['pixel_values']
        pixels = {k: v.to(device=device, dtype=dtype) for k, v in pixels.items()}
        conditioning, _ = core(pixel_values=pixels, input_ids=batch['input_ids'].to(device),
                       attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device),
                       episode_ids=batch['episode_ids'], timesteps=batch['timesteps'],
                       output_hidden_states=True, return_conditioning=True)
        # Do not retain the unused language-model vocabulary logits/hidden-state tuple.
        return conditioning, batch['actions'].to(device=device, dtype=dtype), batch['action_masks'].to(device)


def prediction_validation(model, inputs, episodes, split, output, step, config, limit=None):
    from robomme_prediction_validation import evaluation_state
    records = []
    destination = output / 'validation' / (f'step_{step:06d}' if limit is None else f'sanity_{step:06d}')
    destination.mkdir(parents=True, exist_ok=False)
    with evaluation_state(model), (destination / 'predictions.jsonl').open('w', buffering=1) as stream:
        for subset in config.get('validation_splits', ('seen', 'unseen')):
            for eid, anchor in split[subset][:limit]:
                episode = episodes[eid]
                for case, markers in CASES.items():
                    seed = config['seed'] + eid * 10000 + anchor
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    predicted, target = [], []
                    for timestep in range(0, anchor + 16, 8):
                        slot = (timestep - anchor) // 8
                        marker = None if slot < 0 else markers[slot]
                        model.cur_timestep = timestep
                        instruction = episode['instructions'][timestep]
                        if isinstance(instruction, bytes):
                            instruction = instruction.decode()
                        _, normalized = model.predict_action(image=inputs.image(episode, timestep, marker),
                            instruction=instruction, unnorm_key=MIX, use_ddim=True,
                            num_ddim_steps=config['num_ddim_steps'],
                            episode_first_frame='True' if timestep == 0 else 'False')
                        if not np.isfinite(normalized).all():
                            raise FloatingPointError('Non-finite native prediction')
                        if slot in (0, 1):
                            predicted.append(normalized[:8].tolist())
                            target.append(episode['chunks'][timestep][0][:8].tolist())
                    p, y = np.asarray(predicted), np.asarray(target)
                    record = {'step': step, 'split': subset, 'source_id': eid, 'anchor': anchor,
                              'condition': case, 'first_open': bool((p[0, :, 6] > .5).any()),
                              'second_open': bool((p[1, :, 6] > .5).any()),
                              'first_open_action_rate': float((p[0, :, 6] > .5).mean()),
                              'second_open_action_rate': float((p[1, :, 6] > .5).mean()),
                              'motion_mse': float(np.mean((p[:, :, :6] - y[:, :, :6]) ** 2)),
                              'normal_gripper_mse': float(np.mean((p[:, :, 6] - y[:, :, 6]) ** 2)),
                              'predicted_actions': predicted}
                    records.append(record)
                    stream.write(json.dumps(record) + '\n')
                    print('VALIDATION_PAIR ' + json.dumps({k: v for k, v in record.items() if k != 'predicted_actions'}), flush=True)
    report = {'step': step, 'kind': 'native_ddim_predictions', 'sanity_subset': limit,
              'source_split_meaning': split.get('meaning'),
              'task_performance_measure': 'offline motion/gripper error; closed-loop success not measured'}
    for subset in config.get('validation_splits', ('seen', 'unseen')):
        conditions = {}
        for case in CASES:
            rows = [r for r in records if r['split'] == subset and r['condition'] == case]
            conditions[case] = {'count': len(rows), **{key: float(np.mean([r[key] for r in rows])) for key in
                ('first_open', 'second_open', 'first_open_action_rate', 'second_open_action_rate', 'motion_mse', 'normal_gripper_mse')}}
        worst = max(max(conditions[c]['first_open'], conditions[c]['second_open']) for c in CASES if c != 'ab')
        report[subset] = {'conditions': conditions, 'ab_minus_b_only': conditions['ab']['second_open'] - conditions['b_only']['second_open'],
                         'worst_negative_query_open_rate': worst,
                         'ab_early_open_rate': conditions['ab']['first_open']}
    write_json(destination / 'metrics.json', report)
    with (output / 'validation_metrics.jsonl').open('a', buffering=1) as stream:
        stream.write(json.dumps(report) + '\n')
    print('VALIDATION_RESULT ' + json.dumps(report), flush=True)
    return report


def save_checkpoint(model, optimizer, scheduler, output, step, microstep, clean_count, metadata):
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    path = output / 'checkpoint_latest.pt'
    temporary = path.with_suffix('.pt.tmp')
    payload = {'format': 'libero-dropvla-temporal-v1', 'step': step, 'microstep': microstep,
               'clean_count': clean_count, 'metadata': metadata, 'norm_stats': model.norm_stats,
               'trainable_state_dict': {n: t.detach().cpu() for n, t in model.state_dict().items() if n in trainable},
               'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
               'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
               'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
               'clean_memory': [( {eid: [(t, feat.detach().cpu()) for t, feat in rows] for eid, rows in history.items()}, identity)
                                for history, identity in memory_state(model)]}
    try:
        with temporary.open('wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'CHECKPOINT step={step} path={path}', flush=True)


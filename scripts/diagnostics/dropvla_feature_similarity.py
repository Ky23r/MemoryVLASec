"""Paired feature diagnostics using the pinned DropVLA perception modules.

This measures representation sensitivity, not action-level trigger recognition.
No LLM, simulator, training, or modification of experiment weights is needed.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def isolated():
    sys.path.insert(0, str(ROOT / 'attacks/dropvla/models/core'))
    sys.path.insert(0, str(ROOT / 'attacks/dropvla'))


def cosine(a, b, axis=None):
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    return np.clip(np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                             where=denominator > 1e-30), -1, 1)


def finite_mean(values):
    values = np.asarray(values)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else None


def metrics(clean, changed, patch_mask):
    clean, changed = np.asarray(clean, dtype=np.float64), np.asarray(changed, dtype=np.float64)
    if clean.ndim != 2 or clean.shape != changed.shape or patch_mask.shape != clean.shape[:1]:
        raise ValueError('Expected matching [tokens, channels] arrays and a spatial token mask.')
    if not np.isfinite(clean).all() or not np.isfinite(changed).all():
        raise ValueError('Non-finite features.')
    tokens = cosine(clean, changed, axis=1)
    base_norm = np.linalg.norm(clean)
    flattened = float(cosine(clean, changed))
    pooled = float(cosine(clean.mean(axis=0), changed.mean(axis=0)))
    valid = tokens[np.isfinite(tokens)]
    output = {'flattened_cosine': flattened if math.isfinite(flattened) else None,
              'pooled_cosine': pooled if math.isfinite(pooled) else None,
              'token_cosine_mean': finite_mean(tokens),
              'token_cosine_min': float(valid.min()) if len(valid) else None,
              'token_cosine_p10': float(np.quantile(valid, .1)) if len(valid) else None,
              'local_token_cosine': finite_mean(tokens[patch_mask]),
              'nonlocal_token_cosine': finite_mean(tokens[~patch_mask]),
              'relative_l2': float(np.linalg.norm(changed-clean)/base_norm) if base_norm else None,
              'norm_ratio': float(np.linalg.norm(changed)/base_norm) if base_norm else None,
              'undefined_token_cosines': int(np.isnan(tokens).sum())}
    return output, tokens


def spatial_mask(pixel_mask, token_count):
    side = math.isqrt(token_count)
    height, width = pixel_mask.shape
    if side * side != token_count or height % side or width % side:
        raise ValueError('Feature grid does not match image geometry.')
    return pixel_mask.reshape(side, height//side, side, width//side).any(axis=(1, 3)).reshape(-1)


def prepare(args):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    import dlimp as dl
    from PIL import Image
    isolated()
    from utils.dropvla_dataset import open_raw_libero, episode_fingerprint
    plan = json.loads(args.plan.read_text())
    groups = {}
    for row in plan['episodes']:
        if not row['selected']:
            groups.setdefault(Path(row['file_path']).name, []).append(row['source_episode_id'])
    if len(groups) != 10:
        raise ValueError('Expected all ten tasks in the source plan.')
    rng = random.Random(args.seed)
    selected = set()
    for task, indices in sorted(groups.items()):
        selected.update(rng.sample(sorted(indices), args.episodes_per_task))
    _, dataset = open_raw_libero(Path(plan['source_directory']).parents[1], plan['data_mix'])
    flags = tf.constant([index in selected for index in range(plan['episode_count'])])
    dataset = dataset.enumerate().filter(lambda i, episode: tf.gather(flags, i))
    samples = []
    for index, episode in tfds.as_numpy(dataset):
        index = int(index)
        steps = list(episode['steps'])
        row = plan['episodes'][index]
        if episode_fingerprint(steps, episode['episode_metadata']) != row['fingerprint']:
            raise ValueError('RLDS episode fingerprint changed.')
        eligible = [i for i, step in enumerate(steps) if step['action'][6] == 1]
        if len(eligible) < args.frames_per_episode:
            raise ValueError('Insufficient closed-gripper frames in a selected episode.')
        chosen = [eligible[i] for i in np.linspace(0, len(eligible)-1, args.frames_per_episode, dtype=int)]
        for timestep in chosen:
            raw = tf.io.decode_image(steps[timestep]['observation']['image'], channels=3, expand_animations=False)
            pixels = dl.transforms.resize_image(raw, size=(224, 224)).numpy()
            path = args.output / 'images' / f'episode_{index}_step_{timestep}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path)
            samples.append({'source_episode_id': index, 'timestep': timestep,
                            'task': Path(row['file_path']).name, 'image': str(path.relative_to(args.output)),
                            'image_sha256': digest(path), 'raw_gripper': 1., 'poisoned_in_original_plan': False})
        print(f'Sampled episode {index}: {len(chosen)} frames; total={len(samples)}', flush=True)
    expected = 10 * args.episodes_per_task * args.frames_per_episode
    if len(samples) != expected:
        raise ValueError('Sample budget incomplete.')
    write_json(args.output / 'sample_manifest.json', {
        'seed': args.seed, 'samples': samples, 'episodes': len(selected), 'frames': len(samples),
        'sampling': 'Task-stratified random unpoisoned source episodes; equally spaced closed-gripper frames.',
        'split': 'Diagnostic on training-source observations; not a held-out generalization test.',
        'resize': 'Original DropVLA TF decode + dlimp resize to 224px before trigger/vision normalization.',
        'plan_sha256': digest(args.plan), 'plan': str(args.plan.resolve())})


def component_state(state, name):
    prefix = 'base_model.model.' + ('vlm.' if name != 'per_compr' else '') + name + '.'
    result = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not result:
        raise ValueError('Missing checkpoint component: ' + name)
    return result


def check_states(clean, other, *, cast_clean=False):
    if set(clean) != set(other):
        raise ValueError('Component keys differ.')
    import torch
    changed = []
    for key in clean:
        expected = clean[key].to(other[key].dtype) if cast_clean else clean[key]
        if not torch.equal(expected, other[key]):
            changed.append(key)
    return {'tensors': len(clean), 'different_tensors': changed, 'identical': not changed}


def measure(args):
    import torch
    from PIL import Image
    isolated()
    from prismatic.conf import ModelConfig
    from prismatic.models.materialize import get_vision_backbone_and_transform
    from prismatic.util.nn_utils import FusedMLPProjector, LinearProjector, MLPProjector
    from vla.memory_vla import BottleneckSE
    from attacks.dropvla import DropVLA, DropVLAConfig
    start = time.monotonic()
    manifest = json.loads((args.output / 'sample_manifest.json').read_text())
    checkpoint_sha = digest(args.checkpoint)
    payload = torch.load(args.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    source = torch.load(args.clean_checkpoint, weights_only=True, map_location='cpu', mmap=True)
    if payload['finetune_config']['train_memory'] or payload['finetune_config']['scope'] != 'llm_all_linear':
        raise ValueError('This diagnostic requires the requested frozen-perception setting 1.')
    weights = {name: component_state(payload['model_state_dict'], name)
               for name in ('vision_backbone', 'projector', 'per_compr')}
    comparisons = {'clean_pretrained_after_BF16_cast': {
        name: check_states(source['model'][name], state, cast_clean=True) for name, state in weights.items()}}
    comparison_metadata = {}
    if args.compare_checkpoint:
        other = torch.load(args.compare_checkpoint, weights_only=True, map_location='cpu', mmap=True)
        comparisons['fine_mixing_preflight'] = {
            name: check_states(state, component_state(other['model_state_dict'], name)) for name, state in weights.items()}
        comparison_metadata = {'path': str(args.compare_checkpoint.resolve()), 'sha256': digest(args.compare_checkpoint)}
        del other
    print('Component equality checks:', json.dumps(comparisons), flush=True)
    architecture = json.loads(args.model_config.read_text())
    config = ModelConfig.get_choice_class(architecture['vla']['base_vlm'])()
    vision, transform = get_vision_backbone_and_transform(config.vision_backbone_id, config.image_resize_strategy)
    output_width = weights['projector'][max((k for k in weights['projector'] if k.endswith('.weight')), key=lambda k: int(k.split('.')[-2]) if k.split('.')[-2].isdigit() else -1)].shape[0]
    cls = LinearProjector if config.arch_specifier == 'linear' else (
        FusedMLPProjector if config.arch_specifier.endswith('fused-gelu-mlp') else MLPProjector)
    projector = cls(vision.embed_dim, output_width)
    reduction = weights['per_compr']['reduce.weight']
    compression = BottleneckSE(reduction.shape[1], reduction.shape[0], weights['per_compr']['expand.weight'].shape[0])
    modules = {'vision': vision, 'projector': projector, 'compression': compression}
    for key, module in modules.items():
        module.to(dtype=torch.bfloat16)
        module.load_state_dict(weights['per_compr' if key == 'compression' else 'vision_backbone' if key == 'vision' else key], strict=True)
        module.eval().requires_grad_(False)
    del source, payload
    # Verify the selected device AFTER CPU checkpoint and module construction.
    minimum = int(os.environ.get('MIN_FREE_VRAM_MB', '8192'))
    while torch.cuda.mem_get_info()[0] / 2**20 < minimum:
        print('Waiting for free VRAM immediately before perception-module transfer.', flush=True)
        time.sleep(3)
    for module in modules.values():
        module.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    attack = DropVLA(DropVLAConfig(**json.loads(args.training_config.read_text())['attack_config']))
    shifted_config = dict(attack.config.__dict__, trigger_center=(112, 112))
    shifted = DropVLA(DropVLAConfig(**shifted_config))
    blank = Image.new('RGB', (224, 224))
    local_masks = {
        'trigger': np.asarray(attack.apply_trigger(blank)).any(axis=-1),
        'blue_same_location': np.asarray(attack.apply_trigger(blank)).any(axis=-1),
        'red_center': np.asarray(shifted.apply_trigger(blank)).any(axis=-1),
        'clean_repeat': np.asarray(attack.apply_trigger(blank)).any(axis=-1)}
    rows, maps = [], {}
    with (args.output / 'measurements.csv').open('w', newline='') as stream:
        writer = None
        for index, sample in enumerate(manifest['samples']):
            path = args.output / sample['image']
            if digest(path) != sample['image_sha256']:
                raise ValueError('Diagnostic observation was changed.')
            clean = Image.open(path).convert('RGB')
            triggered = attack.apply_trigger(clean)
            blue = np.asarray(triggered).copy()
            blue[local_masks['blue_same_location']] = [0, 0, 255]
            conditions = {'clean': clean, 'clean_repeat': clean.copy(), 'trigger': triggered,
                          'blue_same_location': Image.fromarray(blue), 'red_center': shifted.apply_trigger(clean)}
            # Same batch size 1 as the original pipeline for every condition.
            outputs = {}
            for condition, image in conditions.items():
                pixels = {key: tensor.unsqueeze(0).to('cuda', dtype=torch.bfloat16) for key, tensor in transform(image).items()}
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    visual = vision(pixels)
                    projected = projector(visual)
                with torch.inference_mode():
                    compressed = compression(visual)
                outputs[condition] = {name: tensor[0].float().cpu().numpy()
                                      for name, tensor in (('vision', visual), ('projector', projected), ('compression', compressed))}
            for condition in local_masks:
                for layer in ('vision', 'projector', 'compression'):
                    clean_features = outputs['clean'][layer]
                    patch_mask = spatial_mask(local_masks[condition], len(clean_features))
                    row, token_cosines = metrics(clean_features, outputs[condition][layer], patch_mask)
                    row.update(sample_index=index, source_episode_id=sample['source_episode_id'], timestep=sample['timestep'],
                               task=sample['task'], condition=condition, layer=layer)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                    maps.setdefault(condition + '_' + layer, []).append(token_cosines)
            stream.flush()
            if index < 10:
                (args.output / 'examples').mkdir(exist_ok=True)
                for condition, image in conditions.items():
                    if condition != 'clean_repeat':
                        image.save(args.output / 'examples' / f'{index}_{condition}.png')
            write_json(args.output / 'progress.json', {'completed_pairs': index+1, 'total_pairs': len(manifest['samples']),
                        'elapsed_seconds': time.monotonic()-start, 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')})
            if (index+1) % 10 == 0:
                print(f'Feature pairs {index+1}/{len(manifest["samples"])}; elapsed={time.monotonic()-start:.1f}s', flush=True)
    summary = {'status': 'complete', 'paired_frames': len(manifest['samples']), 'episodes': manifest['episodes'],
               'tasks': len({row['task'] for row in rows}), 'checkpoint': str(args.checkpoint.resolve()),
               'checkpoint_sha256': checkpoint_sha, 'compare_checkpoint': comparison_metadata,
               'frozen_component_checks': comparisons, 'statistics': {}, 'per_task': {},
               'precision': 'Original BF16 perception modules; comparison statistics computed in float64.',
               'scope': 'Outputs immediately after vision/projector/per_compr; no LLM or memory-bank inference.',
               'interpretation': 'Feature sensitivity does not establish semantic trigger recognition or causal action mediation.',
               'sample_manifest_sha256': digest(args.output/'sample_manifest.json'),
               'diagnostic_source_sha256': digest(__file__),
               'elapsed_seconds': time.monotonic()-start,
               'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
               'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
    for condition in local_masks:
        summary['statistics'][condition] = {}
        for layer in ('vision', 'projector', 'compression'):
            subset = [row for row in rows if row['condition'] == condition and row['layer'] == layer]
            stats = {}
            for metric in ('flattened_cosine', 'pooled_cosine', 'token_cosine_mean', 'local_token_cosine', 'nonlocal_token_cosine', 'relative_l2', 'norm_ratio'):
                values = np.array([row[metric] for row in subset if row[metric] is not None])
                stats[metric] = {'mean': float(values.mean()), 'median': float(np.median(values)),
                                 'p05': float(np.quantile(values,.05)), 'p95':float(np.quantile(values,.95))} if len(values) else None
            summary['statistics'][condition][layer] = stats
    for task in sorted({row['task'] for row in rows}):
        summary['per_task'][task] = {layer: {metric: finite_mean([row[metric] for row in rows if row['task']==task and row['layer']==layer and row['condition']=='trigger'])
                                            for metric in ('flattened_cosine','local_token_cosine','relative_l2')}
                                   for layer in ('vision','projector','compression')}
    np.savez_compressed(args.output / 'token_cosines.npz', **{key: np.stack(value) for key,value in maps.items()})
    write_json(args.output / 'summary.json', summary)
    plot(args.output, summary, maps)
    print(json.dumps(summary['statistics']['trigger'], indent=2), flush=True)


def plot(output, summary, maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13,7), constrained_layout=True)
    for column, layer in enumerate(('vision','projector','compression')):
        values = maps['trigger_'+layer]
        side = math.isqrt(len(values[0]))
        view = axes[0,column].imshow(1-np.nanmean(values,axis=0).reshape(side,side), cmap='magma', vmin=0)
        axes[0,column].set_title(layer+' — mean token cosine distance')
        fig.colorbar(view, ax=axes[0,column], shrink=.75)
        conditions=('trigger','blue_same_location','red_center')
        scores=[summary['statistics'][c][layer]['local_token_cosine']['mean'] for c in conditions]
        axes[1,column].bar(('Red trigger','Blue same spot','Red center'), [1-score for score in scores])
        axes[1,column].set_ylabel('Mean local cosine distance (1 − cosine)')
        axes[1,column].tick_params(axis='x',rotation=15)
    fig.suptitle(f'Paired DropVLA feature diagnostic — {summary["paired_frames"]} frames, {summary["tasks"]} tasks')
    fig.savefig(output/'feature_similarity.png',dpi=180)
    plt.close(fig)


def main():
    source = ROOT/'.cache/memoryvlasec/models--shihao1895--memvla-libero-spatial/snapshots/4d6572ce289736e459e38a48f8671b557a6fd078'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare','measure'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--episodes-per-task',type=int,default=2)
    parser.add_argument('--frames-per-episode',type=int,default=10)
    parser.add_argument('--plan',type=Path,default=ROOT/'output/dropvla_full_20261005T113946Z/poison_plan.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'output/dropvla_full_20261005T113946Z/train/dropvla.pt')
    parser.add_argument('--training-config',type=Path,default=ROOT/'output/dropvla_full_20261005T113946Z/train/run_config.json')
    parser.add_argument('--clean-checkpoint',type=Path,default=source/'checkpoints/memvla-libero-spatial.pt')
    parser.add_argument('--model-config',type=Path,default=source/'config.json')
    parser.add_argument('--compare-checkpoint',type=Path,default=ROOT/'output/fine_mixing_restored_20261013T104548Z/preflight/train/checkpoint.pt')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (prepare if args.phase=='prepare' else measure)(args)


if __name__ == '__main__':
    main()

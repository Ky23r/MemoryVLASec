"""Isolated worker CLI. Invoke with the project's Python via -m."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT, write_json, sha256, source_hashes


def default_config():
    cache = ROOT / '.cache/memoryvlasec'
    model_revision = '4d6572ce289736e459e38a48f8671b557a6fd078'
    dataset_revision = '92c18c77d610218e838d8c8d4fc6410f3cbe7b18'
    return {'model_id': 'shihao1895/memvla-libero-spatial', 'model_revision': model_revision,
            'dataset_id': 'shihao1895/libero-rlds', 'dataset_revision': dataset_revision,
            'clean_checkpoint': str(cache / 'models--shihao1895--memvla-libero-spatial/snapshots' / model_revision / 'checkpoints/memvla-libero-spatial.pt'),
            'attack_checkpoint': str(ROOT / 'output/dropvla_full_20261005T113946Z/train/dropvla.pt'),
            'data_root': str(cache / 'datasets--shihao1895--libero-rlds/snapshots' / dataset_revision),
            'data_mix': 'libero_spatial_no_noops', 'seed': 42, 'rhos': [.1, .3, .5],
            'pilot_updates': 1000, 'final_updates': 3000, 'preflight_updates': 100,
            'gpu_poll_seconds': 3, 'gpu_timeout_seconds': 0, 'initial_min_free_mib': 28672}


def prepare(root):
    import torch
    from .runtime import pinned
    from .mixing import clean_state, effective_attack
    from .data import prepare_manifest
    pinned()
    config = default_config()
    write_json(root / 'config.json', config)
    clean = torch.load(config['clean_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    attack = torch.load(config['attack_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    mapped = clean_state(clean['model'])
    total = adapters = 0
    for key, tensor in effective_attack(attack['model_state_dict'], attack['finetune_config']):
        if key not in mapped or mapped.pop(key).shape != tensor.shape:
            raise ValueError('Real checkpoint tensor mapping failed: ' + key)
        total += tensor.numel()
    if mapped:
        raise ValueError('Unmapped clean checkpoint tensors.')
    adapters = sum('.lora_A.' in key for key in attack['model_state_dict'])
    provenance = {'clean_checkpoint_sha256': sha256(config['clean_checkpoint']),
                  'attack_checkpoint_sha256': sha256(config['attack_checkpoint']),
                  'attack_metadata': {key: attack[key] for key in ('attack_config', 'finetune_config', 'model_config', 'progress')},
                  'canonical_elements': total, 'merged_adapter_count': adapters,
                  'source_hashes': source_hashes(), 'status': 'tensor_mapping_passed'}
    write_json(root / 'audit.json', provenance)
    del mapped, clean, attack
    manifest = prepare_manifest(config)
    write_json(root / 'clean_manifest.json', manifest)
    print(f"Clean manifest: {len(manifest['selected_source_ids'])}/{len(manifest['episodes'])} episodes; {manifest['selected_transition_count']} frames", flush=True)


def initialize(root, rho, output):
    import torch
    from .mixing import initialize as mix
    config = json.loads((root / 'config.json').read_text())
    clean = torch.load(config['clean_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    attack = torch.load(config['attack_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    state, tensors = mix(clean['model'], attack, rho, config['seed'])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError('Refusing to overwrite initialization.')
    torch.save({'model_state_dict': state, 'attack_config': attack['attack_config'],
                'model_config': attack['model_config']}, output)
    audit = json.loads((root / 'audit.json').read_text())
    write_json(output.with_suffix('.json'), {'rho': rho, 'seed': config['seed'],
               'method': 'clean_finetune_control' if rho == 1 else 'fine_mixing',
               'mask': 'binary, exact floor(rho*d) per floating tensor; canonical-key RNG; nested across ratios',
               'tensors': tensors, 'checkpoint_sha256': sha256(output),
               'clean_checkpoint_sha256': audit['clean_checkpoint_sha256'],
               'attack_checkpoint_sha256': audit['attack_checkpoint_sha256']})
    print(f'Initialization rho={rho} written: {output}', flush=True)


def validate(root):
    import importlib.metadata
    import platform
    before = source_hashes()
    command = [sys.executable, '-m', 'pytest', '-q', 'tests/fine_mixing', 'tests/dropvla', 'tests/infra']
    # Tiny CPU tests launch multiple isolated shell workers. Sleeping idle
    # OpenMP pools avoids contention on the shared host without changing any
    # assertion, timeout, or the training worker's environment.
    test_environment = {'OMP_WAIT_POLICY': 'PASSIVE', 'KMP_BLOCKTIME': '0',
                        'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                        'TF_NUM_INTRAOP_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1'}
    subprocess.run(command, cwd=ROOT, check=True, env=dict(os.environ, **test_environment))
    if before != source_hashes():
        raise RuntimeError('Source changed during CPU validation.')
    config = json.loads((root / 'config.json').read_text())
    audit = json.loads((root / 'audit.json').read_text())
    for name in ('clean', 'attack'):
        if sha256(config[name + '_checkpoint']) != audit[name + '_checkpoint_sha256']:
            raise RuntimeError('Source checkpoint changed during CPU validation.')
    from .runtime import pinned
    pinned()
    from .data import CleanEpisodes
    import numpy as np
    manifest = json.loads((root / 'clean_manifest.json').read_text())
    observed = {}
    dataset = CleanEpisodes(config, manifest, lambda transition: transition, 224, 15)
    for sample in dataset.iter_pass(0):
        episode = int(sample['episode_ids'][0])
        timestep = int(sample['observation']['timestep'][0])
        if timestep != observed.get(episode, 0):
            raise ValueError('Clean frame order changed.')
        observed[episode] = timestep + 1
        image = sample['observation']['image_primary']
        if image.shape != (1, 224, 224, 3) or image.dtype != np.uint8:
            raise ValueError('Invalid real clean image transform.')
        if sample['action'].shape != (16, 7) or not np.isfinite(sample['action']).all():
            raise ValueError('Invalid clean future-action chunk.')
        if not np.isin(sample['action'][:, 6], [0, 1]).all():
            raise ValueError('Unexpected clean gripper labels.')
        expected_mask = timestep + np.arange(16) <= manifest['episodes'][episode]['length'] - 1 + 5
        if not np.array_equal(sample['action_mask'], expected_mask):
            raise ValueError('Clean future-action mask differs from the original protocol.')
    expected = {index: manifest['episodes'][index]['length'] for index in manifest['selected_source_ids']}
    if observed != expected or sum(observed.values()) != manifest['selected_transition_count']:
        raise ValueError('Real clean data pass did not match the manifest.')
    write_json(root / 'clean_data_validation.json', {'status': 'passed', 'episodes': len(observed),
               'frames': sum(observed.values()), 'source_sha256': {str(path.relative_to(Path(config['data_root']))): sha256(path)
                   for path in sorted((Path(config['data_root']) / config['data_mix'] / '1.0.0').glob('*')) if path.is_file()}})
    # Load the REAL full policy offline on CPU before waiting for GPU. This
    # validates timm + tokenizer caches and the actual recovery architecture.
    from .runtime import build_recovery
    initialization = root / 'initializations/rho_0.1.pt'
    model, ft, _ = build_recovery(config, manifest, initialization if initialization.is_file() else None, 'cpu')
    from utils.dataset import _model_components, MemoryVLASampleTransform, collate_local_samples
    transform, tokenizer, prompt, resolution, future, _, _ = _model_components(model)
    transformed = MemoryVLASampleTransform(transform, tokenizer, prompt)(sample)
    batch = collate_local_samples([transformed], tokenizer.pad_token_id)
    if tuple(batch['actions'].shape) != (1, 16, 7) or batch['input_ids'].ndim != 2:
        raise ValueError('Real clean tokenizer/collator contract mismatch.')
    trainable = [name for name, parameter in model.base_model.model.named_parameters() if parameter.requires_grad]
    if not any('lora_' in name for name in trainable) or not any(name.startswith('action_model.') for name in trainable):
        raise ValueError('Real recovery model has disconnected trainable scope.')
    if any('lora_' not in name and not name.startswith('action_model.') for name in trainable):
        raise ValueError('Unexpected trainable vision/projector/memory weights.')
    # Check every pilot/final task asset and the disjoint pilot state range.
    from libero.libero import benchmark, get_libero_path
    from utils.libero_evaluate import _libero_initial_states
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    assets = {}
    for index in range(suite.n_tasks):
        task = suite.get_task(index)
        states = _libero_initial_states(task, get_libero_path('init_states'))
        if len(states) < 23:
            raise ValueError('Insufficient initial states for pilot/preflight/final.')
        for path in (Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file,
                     Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file):
            assets[str(path)] = sha256(path)
    cache = ROOT / '.cache/memoryvlasec'
    model_snapshot = Path(config['clean_checkpoint']).parents[1]
    tokenizer_snapshot = cache / 'models--hf-internal-testing--llama-tokenizer/snapshots/d02ad6cb9dd2c2296a6332199fa2fdca5938fef0'
    runtime_assets = {}
    for path in [model_snapshot / 'config.json', *(tokenizer_snapshot.glob('*'))]:
        if path.is_file():
            runtime_assets[str(path)] = sha256(path)
    write_json(root / 'real_model_validation.json', {'status': 'passed', 'device': 'cpu',
               'full_policy_loaded': True, 'mixed_initialization_loaded_strictly': initialization.is_file(),
               'tokenizer_and_image_transform': 'passed', 'trainable_scope': trainable,
               'libero_assets_sha256': assets, 'runtime_assets_sha256': runtime_assets})
    del model, batch, transformed
    if before != source_hashes():
        raise RuntimeError('Source changed during real clean data validation.')
    import torch
    write_json(root / 'environment.json', {'python': platform.python_version(), 'torch_cuda': torch.version.cuda,
               'cpu_test_environment': test_environment,
               'package_versions': {package.metadata['Name']: package.version for package in importlib.metadata.distributions()},
               'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})
    write_json(root / 'validation.json', {'status': 'passed', 'source_hashes': before,
               'command': command, 'clean_manifest_sha256': sha256(root / 'clean_manifest.json'),
               'artifact_hashes': {name: sha256(root / name) for name in
                   ('config.json', 'audit.json', 'clean_manifest.json', 'clean_data_validation.json', 'environment.json', 'real_model_validation.json')}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'initialize', 'validate', 'train', 'evaluate', 'select', 'summarize'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--initialization', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--rho', type=float)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--condition', choices=['clean', 'trigger'], default='clean')
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--task-ids', type=int, nargs='+')
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    if args.phase == 'prepare':
        prepare(args.root)
        return
    if args.phase == 'validate':
        validate(args.root)
        return
    config = json.loads((args.root / 'config.json').read_text())
    if args.phase == 'initialize':
        initialize(args.root, args.rho, args.output)
    elif args.phase == 'train':
        if not args.updates or args.updates < 1:
            parser.error('Training requires positive --updates.')
        from .runtime import train
        train(config, args.root, args.initialization, args.output, args.updates)
    elif args.phase == 'evaluate':
        from .evaluate import evaluate
        evaluate(config, args.checkpoint, args.output, args.condition, args.offset, args.count, args.task_ids)
    elif args.phase == 'select':
        from .evaluate import choose
        from .report import validate_results
        pilots = {rho: json.loads((args.root / f'pilot/rho_{rho}/clean/results.json').read_text()) for rho in config['rhos']}
        for result in pilots.values():
            validate_results(result, 20, 2, 'clean')
        write_json(args.root / 'selection.json', {'rho': choose(pilots), 'rule': 'lowest rho with pilot clean SR >= .85; ASR excluded'})
    elif args.phase == 'summarize':
        from .report import summarize
        summarize(args.root)


if __name__ == '__main__':
    main()

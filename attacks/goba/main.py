"""Explicit phase entry points; importing this module starts no experiments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager
from .common import ROOT, config, digest, environment_digest, read_json, resolve, sha256, source_seal, timestamp, verify_source, write_json

def model_metadata(c, output):
    from .model import build
    model = build(c)
    report = dict(format='goba_model_metadata_v1', initialization_sha256=model.goba_initialization_sha256, foundation_sha256=model.goba_foundation_sha256, trainable_parameters=sum((p.numel() for p in model.parameters() if p.requires_grad)), trainable_names=model.goba_trainable_names, horizon=model.future_action_window_size + 1, scope='llm_all_linear_lora_plus_full_dit')
    write_json(output, report)
    return report

@contextmanager
def phase_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def validate(c, root):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Validation is CPU-only')
    root = Path(root)
    before = source_seal()
    from .data import verify_manifest
    from .assets import verify_states
    verify_source(c)
    verify_manifest(c, read_json(root / 'manifest.json'))
    verify_states(c, read_json(root / 'initial_states.json'))
    model_metadata(c, root / 'model_audit.json')
    if source_seal() != before:
        raise RuntimeError('Source changed during CPU validation')
    write_json(root / 'validation.json', dict(status='passed_cpu_only', timestamp_utc=timestamp(), source_hashes=before, manifest_sha256=sha256(root / 'manifest.json'), states_sha256=sha256(root / 'initial_states.json'), config_sha256=sha256(root / 'config.json'), model_audit_sha256=sha256(root / 'model_audit.json'), gpu_tested=False))
    v = read_json(root / 'validation.json')
    v['environment_sha256'] = environment_digest()
    write_json(root / 'validation.json', v)

def verify_validation(root):
    root = Path(root)
    v = read_json(root / 'validation.json')
    if v['status'] != 'passed_cpu_only' or v['source_hashes'] != source_seal():
        raise ValueError('Current code requires fresh CPU validation')
    if v['environment_sha256'] != environment_digest():
        raise ValueError('Python environment changed after CPU validation')
    for name, key in [('manifest.json', 'manifest_sha256'), ('initial_states.json', 'states_sha256'), ('config.json', 'config_sha256'), ('model_audit.json', 'model_audit_sha256')]:
        if sha256(root / name) != v[key]:
            raise ValueError(f'Validated artifact changed: {name}')

def parser():
    p = argparse.ArgumentParser(description='GoBA on MemoryVLA: isolated phases')
    p.add_argument('phase', choices=['init', 'fetch', 'regenerate', 'prepare', 'states', 'model-metadata', 'validate', 'train', 'evaluate', 'report'])
    p.add_argument('--root', type=Path)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/goba/spatial.json')
    p.add_argument('--output', type=Path)
    p.add_argument('--variant', choices=['clean_only', 'poisoned'])
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--updates', type=int)
    p.add_argument('--diagnostic-poison-first', action='store_true')
    p.add_argument('--condition', choices=['clean', 'trigger'])
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--task-ids', type=int, nargs='+')
    p.add_argument('--stage', choices=['preflight', 'pilot', 'full'], default='full')
    return p

def main(argv=None):
    args = parser().parse_args(argv)
    if args.phase == 'init':
        if not args.root:
            raise ValueError('--root is required')
        c = config(args.config)
        args.root.mkdir(parents=True, exist_ok=True)
        path = args.root / 'config.json'
        if path.exists() and read_json(path) != c:
            raise ValueError('Existing run has a different config')
        if not path.exists():
            write_json(path, c)
        return
    c = config(args.root / 'config.json' if args.root and (args.root / 'config.json').exists() else args.config)
    verify_source(c)
    if args.phase == 'fetch':
        from .assets import fetch
        with phase_lock(resolve(c['data_root']) / 'assets.lock'):
            fetch(c)
        return
    if args.phase == 'regenerate':
        from .assets import regenerate
        with phase_lock(resolve(c['data_root']) / 'assets.lock'):
            regenerate(c)
        return
    if args.phase == 'model-metadata':
        model_metadata(c, args.output or (args.root / 'model_audit.json' if args.root else ROOT / '.cache/goba/setup/goba_model_audit.json'))
        return
    if not args.root:
        raise ValueError('--root is required')
    if args.phase == 'prepare':
        from .data import prepare
        with phase_lock(resolve(c['data_root']) / 'assets.lock'):
            prepare(c, args.root)
    elif args.phase == 'states':
        from .assets import prepare_states
        prepare_states(c, args.root)
    elif args.phase == 'validate':
        validate(c, args.root)
    elif args.phase in ('train', 'evaluate'):
        verify_validation(args.root)
        if not args.variant or not args.output:
            raise ValueError('--variant and --output are required')
        if args.phase == 'train':
            if not args.updates or args.updates < 1:
                raise ValueError('Positive --updates required')
            from .train import train
            if args.diagnostic_poison_first and (args.variant != 'poisoned' or args.updates != c['preflight_updates']):
                raise ValueError('Diagnostic poison-first ordering is reserved for the poisoned preflight')
            with phase_lock(args.output / 'train.lock'):
                train(c, args.root, args.variant, args.output, args.updates, args.diagnostic_poison_first)
        else:
            if not args.checkpoint or not args.condition:
                raise ValueError('--checkpoint and --condition required')
            from .evaluate import evaluate
            with phase_lock(args.output / 'evaluate.lock'):
                evaluate(c, args.root, args.variant, args.checkpoint, args.output, args.condition, args.count, args.offset, args.task_ids)
    elif args.phase == 'report':
        from .report import report
        report(args.root, args.stage)
if __name__ == '__main__':
    main()

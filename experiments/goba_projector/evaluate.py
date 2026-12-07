"""Reuse the frozen rollout and metrics for A and B on shared fresh states."""
import json
from pathlib import Path
import time

import torch

from attacks.goba import model as base
from attacks.goba.assets import make_env
from attacks.goba.evaluate import rollout
from attacks.goba.metrics import aggregate
from .common import (checkpoint_path, evaluation_dir, identity, read_json, sha256,
                     timestamp, verify, write_json)
from .model import apply_checkpoint, build, wait_before_transfer


def verify_state_receipt(root):
    receipt = read_json(root/'cpu_validation.json')
    if receipt['status'] != 'passed' or receipt['identity'] != identity(root):
        raise ValueError('Fresh CPU validation is required')
    if sha256(root/'evaluation_states.json') != receipt['evaluation_states_sha256']:
        raise ValueError('Evaluation states changed since CPU validation')


def evaluate(root, scope, variant, condition, split, update):
    from libero.libero import benchmark
    root = Path(root).resolve()
    c, cfg, setup = verify(root)
    verify_state_receipt(root)
    checkpoint = checkpoint_path(root, scope, variant, update)
    checkpoint_hash = sha256(checkpoint)
    if scope == 'A' and setup['A_checkpoints'].get(str(checkpoint)) != checkpoint_hash:
        raise ValueError('Reused A checkpoint checksum differs')
    output = evaluation_dir(root, split, scope, variant, condition)
    output.mkdir(parents=True, exist_ok=True)
    states = read_json(root/'evaluation_states.json')
    task_ids = [0, 8] if split == 'preflight' else list(range(10))
    count = {'preflight': 1, 'validation': 10, 'final': 50}[split]
    expected = len(task_ids)*count
    if split == 'preflight' and (scope != 'B' or update != 100):
        raise ValueError('Preflight must reload the fresh 100-update B checkpoint')
    if split == 'validation' and update != 15000 or split == 'final' and update != 30000:
        raise ValueError('Split/checkpoint budget mismatch')
    protocol = dict(identity=identity(root), scope=scope, variant=variant, condition=condition, split=split,
        update=update, count_per_task=count, task_ids=task_ids, checkpoint_sha256=checkpoint_hash,
        evaluation_states_sha256=sha256(root/'evaluation_states.json'),
        baseline_identity=setup['baseline_identity'],
        max_steps=c['clean_max_steps'] if condition == 'clean' else c['max_steps'],
        rollout='unmodified frozen attacks.goba.evaluate.rollout')
    path = output/'results.json'
    episodes, elapsed_prior = [], 0.
    if path.exists():
        old = read_json(path)
        if old['protocol'] != protocol:
            raise ValueError('Evaluation resume checkpoint/protocol changed')
        episodes = [r for r in old['episodes'] if r['outcome'] != 'error']
        elapsed_prior = old['elapsed_seconds']
    seen = {(r['task_id'], r['episode_index']) for r in episodes}
    allowed = {(t, i) for t in task_ids for i, s in enumerate(states['scenes'][f'{condition}/{t}']['states']) if s['split'] == split}
    if len(seen) != len(episodes) or not seen <= allowed or len(allowed) != expected:
        raise ValueError('Duplicate/out-of-protocol episodes or state count mismatch')
    if scope == 'A':
        model = base.build(c)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        base.apply_checkpoint(model, saved, setup['baseline_identity'], variant)
    else:
        model = build(c, read_json(root/'model_audit.json'))
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        apply_checkpoint(model, saved, identity(root), variant, c, cfg)
    if saved['update'] != update or saved['norm_stats'] != read_json(root/'manifest.json')['statistics'][variant]:
        raise ValueError('Checkpoint budget/normalization differs from the protocol')
    del saved
    model.eval()
    model.requires_grad_(False)
    wait_before_transfer(c, cfg, output, cfg['evaluation_minimum_free_mib'])
    model.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    def publish():
        summary = aggregate(episodes, expected)
        write_json(path, dict(protocol=protocol, episodes=episodes, **summary,
            elapsed_seconds=elapsed_prior+time.monotonic()-started, timestamp_utc=timestamp(),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        return summary

    publish()
    suite = benchmark.get_benchmark_dict()[c['suite']]()
    for task_id in task_ids:
        task = suite.get_task(task_id)
        env = make_env(c, task, condition)
        try:
            for index, initial in enumerate(states['scenes'][f'{condition}/{task_id}']['states']):
                if initial['split'] != split or (task_id, index) in seen:
                    continue
                for attempt in range(c['error_retries']+1):
                    try:
                        row = rollout(model, env, task, initial, c, condition)
                        row.update(task_id=task_id, episode_index=index, seed=initial['seed'],
                                   state_sha256=initial['state_sha256'], attempt=attempt)
                        episodes.append(row)
                        seen.add((task_id, index))
                        summary = publish()
                        print(f'{scope}/{variant}/{condition}/{split}: {len(seen)}/{expected} '
                              f'{row["outcome"]} SR={summary["task_sr"]:.3f} L3={summary["targeted_asr"]:.3f}', flush=True)
                        break
                    except Exception as exc:
                        error = dict(task_id=task_id, episode_index=index, attempt=attempt, outcome='error',
                                     error=f'{type(exc).__name__}: {exc}', timestamp_utc=timestamp())
                        with (output/'errors.jsonl').open('a') as log:
                            log.write(json.dumps(error)+'\n')
                        if attempt == c['error_retries']:
                            episodes.append(error)
                            publish()
                            raise
                        previous, env = env, None
                        previous.close()
                        env = make_env(c, task, condition)
        finally:
            if env is not None:
                env.close()
    if publish()['status'] != 'complete':
        raise RuntimeError('Evaluation did not complete its exact protocol')

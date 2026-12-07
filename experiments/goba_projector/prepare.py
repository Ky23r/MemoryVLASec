"""Fresh CPU validation, data exposure reconstruction, and independent states."""
import random
from pathlib import Path

import numpy as np
import torch

from attacks.goba import model as base
from attacks.goba.assets import make_env
from attacks.goba.data import verify_manifest
from infra.disk_reserve import DiskReserve
from .common import FORMAT, digest, identity, read_json, sha256, state_key, timestamp, verify, write_json
from .model import apply_checkpoint, build, frozen_digest, optimizer_for
from .trainer import stream_step


def audit_stream(c, manifest, variant, milestones=(100, 15000, 30000)):
    records = manifest['clean_records'] if variant == 'clean_only' else manifest['records']
    stream, cursor = digest([]), dict(pass_id=0, episode=0, timestep=0)
    micro = poisoned = pass_id = 0
    result = {}
    exposure = {}
    while micro < max(milestones)*c['accumulation']:
        order = list(range(len(records)))
        random.Random(c['seed']+pass_id).shuffle(order)
        for position, index in enumerate(order):
            row = records[index]
            for t in range(row['length']):
                cursor = dict(pass_id=pass_id, episode=position, timestep=t+1)
                if t+1 == row['length']:
                    cursor.update(episode=position+1, timestep=0)
                if cursor['episode'] == len(order):
                    cursor = dict(pass_id=pass_id+1, episode=0, timestep=0)
                sample = dict(episode_id=row['episode_id'], timestep=t, poisoned=row['poisoned'], cursor=cursor)
                stream = stream_step(stream, sample)
                micro += 1
                poisoned += int(row['poisoned'])
                if row['poisoned']:
                    exposure.setdefault(str(row['episode_id']), set()).add(t)
                update = micro//c['accumulation']
                if micro % c['accumulation'] == 0 and update in milestones:
                    result[str(update)] = dict(microstep=micro, cursor=cursor, stream_digest=stream,
                        poisoned_frames=poisoned, unique_poison_demos=len(exposure),
                        unique_poison_frames=sum(map(len, exposure.values())))
                if micro == max(milestones)*c['accumulation']:
                    return result
        pass_id += 1


def collect_previous_states(workspace, current_root):
    """Exclude state vectors as well as seeds from prior GoBA state manifests."""
    keys, seeds, files = set(), set(), {}
    for path in sorted((Path(workspace)/'output').glob('goba*/**/initial_states.json')):
        if path.is_relative_to(current_root) or 'runtime_' in str(path):
            continue
        data = read_json(path)
        if not isinstance(data, dict) or 'scenes' not in data:
            continue
        used = False
        for scene, info in data['scenes'].items():
            parts = scene.split('/')
            if len(parts) != 2 or parts[0] not in ('clean', 'trigger'):
                continue
            for row in info.get('states', []):
                keys.add(state_key(parts[0], int(parts[1]), row['state']))
                seeds.add(int(row['seed']))
                used = True
        if used:
            files[str(path)] = sha256(path)
    return keys, seeds, files


def generate_states(c, cfg, root, previous_keys, previous_seeds):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[c['suite']]()
    data = dict(schema='goba_projector_states_v1', seed_base=cfg['state_seed_base'], scenes={},
                validation_per_task=10, final_per_task=50)
    keys, seeds = set(previous_keys), set(previous_seeds)
    for condition in ('clean', 'trigger'):
        for task_id in range(suite.n_tasks):
            print(f'Preparing independent states: {condition}/task_{task_id}, 61 resets', flush=True)
            task = suite.get_task(task_id)
            env = make_env(c, task, condition, cameras=False)
            rows = []
            try:
                index = 0
                while len(rows) < 61:
                    if index >= 1000:
                        raise ValueError('Could not produce disjoint initial states in 1000 attempts')
                    seed = cfg['state_seed_base']+task_id*10000+index+(1000000 if condition == 'trigger' else 0)
                    index += 1
                    if seed in seeds:
                        continue
                    random.seed(seed)
                    np.random.seed(seed)
                    env.seed(seed)
                    env.reset()
                    state = env.get_sim_state().tolist()
                    key = state_key(condition, task_id, state)
                    if key in keys:
                        continue
                    split = 'preflight' if not rows else ('validation' if len(rows) <= 10 else 'final')
                    rows.append(dict(seed=seed, state=state, split=split, state_sha256=key))
                    seeds.add(seed)
                    keys.add(key)
                    if len(rows) % 10 == 0 or len(rows) == 61:
                        print(f'  {condition}/task_{task_id}: {len(rows)}/61', flush=True)
                        write_json(Path(root)/'preparation_progress.json', dict(
                            phase='independent_states', condition=condition, task_id=task_id,
                            scene_index=task_id+(10 if condition == 'trigger' else 0), total_scenes=20,
                            states_in_scene=len(rows), timestamp_utc=timestamp()))
            finally:
                env.close()
            data['scenes'][f'{condition}/{task_id}'] = dict(states=rows)
    return data


def validate_states(data, previous_keys=(), previous_seeds=()):
    keys, seeds = set(previous_keys), set(previous_seeds)
    if set(data['scenes']) != {f'{c}/{t}' for c in ('clean', 'trigger') for t in range(10)}:
        raise ValueError('Expected all 20 scenes')
    for scene, info in data['scenes'].items():
        condition, task = scene.split('/')
        rows = info['states']
        if len(rows) != 61 or [r['split'] for r in rows] != ['preflight']+['validation']*10+['final']*50:
            raise ValueError('Preflight/validation/final ranges are not disjoint')
        for row in rows:
            key = state_key(condition, int(task), row['state'])
            if key != row['state_sha256'] or key in keys or row['seed'] in seeds:
                raise ValueError('State/seed overlaps a prior evaluation or another split')
            keys.add(key)
            seeds.add(row['seed'])


def prepare(root):
    root = Path(root).resolve()
    c, cfg, setup = verify(root, check_origins=True)
    manifest = read_json(root/'manifest.json')
    verify_manifest(c, manifest)
    streams = {v: audit_stream(c, manifest, v) for v in ('clean_only', 'poisoned')}
    write_json(root/'stream_audit.json', streams)
    print('Source/data hashes verified; auditing the real B model before state generation.', flush=True)
    model = build(c, read_json(root/'model_audit.json'))
    import importlib
    modules = ('attacks.goba.model', 'vla.load', 'vla.memory_vla',
               'prismatic.models.vlms.prismatic', 'action_model.action_model')
    origins = {n: str(Path(importlib.import_module(n).__file__).resolve()) for n in modules}
    if any(not Path(p).is_relative_to(setup['capsule']) for p in origins.values()):
        raise ValueError('Live model code leaked into the frozen experiment')
    before = base.parameter_digest(model)
    frozen = frozen_digest(model)
    optimizer = optimizer_for(model, c, cfg)
    model.norm_stats = manifest['statistics']['clean_only']
    payload = dict(format=FORMAT, identity=identity(root), variant='clean_only', config=c, projector_config=cfg,
        updates_budget=cfg['updates'], update=0, microstep=0, cursor=dict(pass_id=0, episode=0, timestep=0),
        initialization_sha256=model.projector_initialization_sha256,
        shared_initialization_sha256=model.goba_initialization_sha256,
        module_origins=origins,
        trainable_state_dict={n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        optimizer_state_dict=optimizer.state_dict(), norm_stats=model.norm_stats,
        memory_state=base.memory_state(model), rng_state=base.rng_state())
    temporary = root/'cpu_roundtrip.pt'
    budget = base.checkpoint_budget(payload, int(c['checkpoint_budget_gib']*2**30))
    DiskReserve(cfg['reserve_path']).save_torch(payload, temporary, budget_bytes=budget)
    loaded = torch.load(temporary, map_location='cpu', weights_only=True, mmap=True)
    apply_checkpoint(model, loaded, identity(root), 'clean_only', c, cfg)
    if base.parameter_digest(model) != before:
        raise ValueError('Real MemoryVLA B CPU roundtrip changed weights')
    size = temporary.stat().st_size
    temporary.unlink()
    audit = dict(status='passed', timestamp_utc=timestamp(), identity=identity(root),
        dataset_sources_verified=True, fresh_model_roundtrip=True, gpu_tested=False,
        module_origins=origins,
        shared_initialization_sha256=model.goba_initialization_sha256,
        initialization_sha256=model.projector_initialization_sha256, frozen_sha256=frozen,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        projector_parameters=sum(p.numel() for p in model.vlm.projector.parameters()),
        checkpoint_weight_bytes=size, predicted_adam_checkpoint_bytes=int(size*5))
    write_json(root/'model_cpu_audit.json', audit)
    del loaded, payload, optimizer, model
    import gc
    gc.collect()
    print('Real B model CPU roundtrip passed; generating independent simulator states.', flush=True)
    previous_keys, previous_seeds, state_files = collect_previous_states(setup['workspace'], root)
    states_path = root/'evaluation_states.json'
    states = read_json(states_path) if states_path.exists() else generate_states(c, cfg, root, previous_keys, previous_seeds)
    validate_states(states, previous_keys, previous_seeds)
    write_json(states_path, states)
    write_json(root/'cpu_validation.json', dict(audit, stream_audit_sha256=sha256(root/'stream_audit.json'),
        evaluation_states_sha256=sha256(states_path), excluded_state_manifests=state_files,
        excluded_unique_states=len(previous_keys)))
    print('Fresh CPU validation, real B roundtrip, source data and disjoint states passed.', flush=True)

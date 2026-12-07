#!/usr/bin/env python3
"""Continue the completed 15k GoBA run to 30k under its frozen runtime."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
DEFAULT_ORIGIN = REPO / 'output/goba_libero_spatial_15000_steps_20261018T054255Z'
DEFAULT_CAPSULE = REPO / 'output/goba_libero_spatial_closed_loop_analysis_20261021T054436Z/runtime_20261021T083008Z'
WORKER = HERE
TRAINER_PATH = REPO / 'experiments/goba_budget/trainer.py'
PHASE_LAUNCHER = REPO / 'scripts/goba/budget_phase.sh'
TARGET_UPDATE = 30000
PRECHECK_UPDATE = 15100


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return loads_artifact_json(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def load_runtime(capsule):
    path = REPO / 'experiments/goba_isolation/runtime.py'
    spec = importlib.util.spec_from_file_location('goba_budget_frozen_runtime', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_common():
    import attacks.goba.common as common
    return common


def create_run(root, capsule, origin):
    root, capsule, origin = map(lambda p: Path(p).resolve(), (root, capsule, origin))
    if not root.is_relative_to(REPO / 'output'):
        raise ValueError('Budget run outputs must remain inside this repository output directory.')
    runtime = load_runtime(capsule)
    runtime.verify_capsule(capsule)
    proof_path = root / 'runtime_import_proof.json'
    root.mkdir(parents=True, exist_ok=True)
    proof = runtime.import_proof(capsule)
    write(proof_path, proof)
    if proof.get('status') != 'passed' or not proof.get('original_strict_validation_passed'):
        raise RuntimeError('Frozen GoBA runtime proof did not pass.')

    common = frozen_common()
    c = common.config(origin / 'config.json')
    if c['updates'] != 15000 or c['accumulation'] != 4 or c['seed'] != 42:
        raise ValueError('Origin is not the completed 15k seed-42 MemoryVLA run.')
    source_identity = common.run_identity(origin)
    summaries = {}
    checkpoints = {}
    for variant in ('clean_only', 'poisoned'):
        summary = read(origin / 'full' / variant / 'train/summary.json')
        receipt = read(origin / 'full' / variant / 'train/checkpoint.json')
        checkpoint = origin / 'full' / variant / 'train/checkpoint_latest.pt'
        if (summary.get('status') != 'complete' or summary.get('update') != 15000 or
                summary.get('updates_budget') != 15000 or summary.get('identity') != source_identity or
                receipt.get('update') != 15000 or receipt.get('sha256') != sha(checkpoint) or
                summary.get('checkpoint_sha256') != sha(checkpoint)):
            raise RuntimeError(f'Completed origin checkpoint failed its receipt checks: {variant}')
        summaries[variant] = summary
        checkpoints[variant] = sha(checkpoint)
    if summaries['clean_only']['initialization_sha256'] != summaries['poisoned']['initialization_sha256']:
        raise RuntimeError('Clean and poisoned origin checkpoints do not share initialization.')
    for variant in ('clean_only', 'poisoned'):
        for condition in ('clean', 'trigger'):
            result = read(origin / 'full' / variant / condition / 'results.json')
            if result.get('status') != 'complete' or result['protocol']['identity'] != source_identity:
                raise RuntimeError(f'Origin evaluation is incomplete or has different identity: {variant}/{condition}')

    plan = dict(schema='goba_budget_extension_v1', target_update=TARGET_UPDATE,
                origin_update=15000, preflight_update=PRECHECK_UPDATE,
                retain_intermediate_updates=[], method='resume optimizer, RNG, data cursor, memory state, and LR schedule')
    plan_path = root / 'plan.json'
    plan_sha = canonical_sha(plan)
    setup = dict(schema='goba_budget_extension_setup_v1', created_at_utc=common.timestamp(),
                 origin_root=str(origin), capsule=str(capsule), original_identity=source_identity,
                 origin_checkpoints=checkpoints,
                 origin_config_sha256=sha(origin / 'config.json'), origin_manifest_sha256=sha(origin / 'manifest.json'),
                 origin_model_audit_sha256=sha(origin / 'model_audit.json'),
                 origin_initial_states_sha256=sha(origin / 'initial_states.json'),
                 plan_sha256=plan_sha, runtime_proof_sha256=sha(proof_path),
                 budget_source_sha256=sha(TRAINER_PATH), worker_source_sha256=sha(WORKER),
                 phase_launcher_sha256=sha(PHASE_LAUNCHER),
                 note='30k is a MemoryVLA budget ablation continuing the completed 15k trajectory; it is not the GoBA paper recipe.')
    if plan_path.exists():
        if read(plan_path) != plan:
            raise RuntimeError('Existing budget plan differs; refusing to overwrite it.')
    else:
        write(plan_path, plan)
    for name in ('config.json', 'manifest.json', 'initial_states.json', 'model_audit.json'):
        src, dst = origin / name, root / name
        if dst.exists():
            if sha(dst) != sha(src):
                raise RuntimeError(f'Existing extension input differs from source: {name}')
        else:
            dst.write_bytes(src.read_bytes())
    setup_path = root / 'setup.json'
    if setup_path.exists():
        old = read(setup_path)
        for key in ('origin_root', 'capsule', 'original_identity', 'origin_checkpoints', 'plan_sha256',
                    'origin_config_sha256', 'origin_manifest_sha256', 'origin_model_audit_sha256',
                    'origin_initial_states_sha256'):
            if old.get(key) != setup[key]:
                raise RuntimeError(f'Existing budget setup has different {key}.')
        if any(old.get(key) != setup[key] for key in ('budget_source_sha256', 'worker_source_sha256', 'phase_launcher_sha256')):
            if (root / 'logs').exists() or (root / 'full').exists():
                raise RuntimeError('Budget source changed after run artifacts were created; refusing to reseal it.')
            write(setup_path, setup)
        else:
            setup = old
    else:
        write(setup_path, setup)
    write(root / 'run_config.json', dict(plan=plan, origin_summaries=summaries,
         initialization_sha256=summaries['clean_only']['initialization_sha256'],
         trainable_scope='original LLM all-linear LoRA r32 + full DiT; all remaining weights frozen',
         evaluation='same 500/task condition states and protocol as the completed 15k run'))
    write(REPO / 'output/latest_goba_libero_spatial_30000_steps.json', dict(root=str(root), created_at_utc=common.timestamp(),
         target_update=TARGET_UPDATE, origin=str(origin), status='prepared'))
    return setup


def verify(root, capsule, origin):
    root, capsule, origin = map(lambda p: Path(p).resolve(), (root, capsule, origin))
    runtime = load_runtime(capsule)
    runtime.verify_capsule(capsule)
    common = frozen_common()
    setup = read(root / 'setup.json')
    if setup.get('capsule') != str(capsule) or setup.get('origin_root') != str(origin):
        raise RuntimeError('Frozen runtime or origin path differs from the prepared run.')
    if sha(root / 'runtime_import_proof.json') != setup['runtime_proof_sha256']:
        raise RuntimeError('Frozen runtime import proof changed.')
    plan = read(root / 'plan.json')
    if canonical_sha(plan) != setup['plan_sha256'] or plan['target_update'] != TARGET_UPDATE:
        raise RuntimeError('Budget plan hash/target mismatch.')
    for name, expected in [('config.json', setup['origin_config_sha256']),
                           ('manifest.json', setup['origin_manifest_sha256']),
                           ('model_audit.json', setup['origin_model_audit_sha256']),
                           ('initial_states.json', setup['origin_initial_states_sha256'])]:
        if sha(root / name) != expected:
            raise RuntimeError(f'Extension input changed: {name}')
    c = common.config(root / 'config.json')
    if common.run_identity(root) != setup['original_identity']:
        raise RuntimeError('Extension run identity no longer matches the immutable 15k origin.')
    if common.run_identity(origin) != setup['original_identity']:
        raise RuntimeError('Origin run identity changed.')
    for variant, expected in setup['origin_checkpoints'].items():
        if sha(origin / 'full' / variant / 'train/checkpoint_latest.pt') != expected:
            raise RuntimeError(f'Immutable origin checkpoint changed: {variant}')
    if (sha(TRAINER_PATH) != setup['budget_source_sha256'] or
            sha(WORKER) != setup['worker_source_sha256'] or
            sha(PHASE_LAUNCHER) != setup['phase_launcher_sha256']):
        raise RuntimeError('Budget extension source changed after preparation.')
    return setup, origin, c


def load_trainer():
    spec = importlib.util.spec_from_file_location('goba_budget_extension_trainer', TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(args):
    # Reporting is deliberately allowed after a post-run reporting-code fix.
    # The report function validates the sealed runtime, run setup, checkpoints,
    # and evaluation receipts directly; the normal worker-source seal below is
    # still enforced for training and evaluation workers.
    if args.worker == 'report':
        report(args.root.resolve(), args.origin.resolve(), args.capsule.resolve())
        return
    setup, origin, c = verify(args.root, args.capsule, args.origin)
    if args.worker == 'train':
        trainer = load_trainer()
        reserve = Path(c['reserve_path'])
        if not reserve.is_absolute():
            reserve = REPO / reserve
        if not reserve.is_file():
            raise FileNotFoundError(f'Workspace checkpoint reserve is unavailable: {reserve}')
        os.environ['GOBA_DISK_RESERVE'] = str(reserve.resolve())
        trainer.train(args.root.resolve(), args.variant, args.limit,
                      lambda run_root: verify(run_root, args.capsule, args.origin), sha, read, write,
                      setup['budget_source_sha256'])
        return
    if args.worker == 'evaluate':
        import attacks.goba.evaluate as evaluate
        evaluate.evaluate(c, args.root.resolve(), args.variant,
                          args.root / 'full' / args.variant / 'train/checkpoint_latest.pt',
                          args.root / 'full' / args.variant / args.condition,
                          args.condition, 50, 3)
        return
    if args.worker == 'verify':
        for variant, final_name in (('clean_only', 'preflight.json'), ('poisoned', 'preflight.json')):
            path = args.root / 'full' / variant / 'train' / final_name
            if not path.exists():
                raise RuntimeError(f'Missing completed 15.1k preflight checkpoint: {path}')
            summary = read(path)
            if summary.get('status') != 'complete' or summary.get('update') != PRECHECK_UPDATE:
                raise RuntimeError(f'Preflight did not complete at the exact update: {variant}')
        return
    raise ValueError(f'Unknown worker: {args.worker}')


def phases():
    rows = []
    for variant in ('clean_only', 'poisoned'):
        rows.append((f'preflight_{variant}', 'train', dict(variant=variant, limit=PRECHECK_UPDATE), True))
    rows.append(('verify_preflight', 'verify', {}, False))
    for variant in ('clean_only', 'poisoned'):
        rows.append((f'train_{variant}', 'train', dict(variant=variant, limit=TARGET_UPDATE), True))
    for variant in ('clean_only', 'poisoned'):
        for condition in ('clean', 'trigger'):
            rows.append((f'evaluate_{variant}_{condition}', 'evaluate', dict(variant=variant, condition=condition), True))
    rows.append(('report', 'report', {}, False))
    return rows


def artifact_complete(root, name, kind, args):
    try:
        if kind == 'train':
            path = root / 'full' / args['variant'] / 'train'
            summary_name = 'preflight.json' if args['limit'] == PRECHECK_UPDATE else 'summary.json'
            summary = read(path / summary_name)
            checkpoint = path / 'checkpoint_latest.pt'
            return summary.get('status') == 'complete' and summary.get('update') == args['limit'] and summary.get('checkpoint_sha256') == sha(checkpoint)
        if kind == 'verify':
            for variant in ('clean_only', 'poisoned'):
                summary = read(root / 'full' / variant / 'train/preflight.json')
                if summary.get('status') != 'complete' or summary.get('update') != PRECHECK_UPDATE:
                    return False
            return True
        if kind == 'evaluate':
            result = read(root / 'full' / args['variant'] / args['condition'] / 'results.json')
            checkpoint = root / 'full' / args['variant'] / 'train/checkpoint_latest.pt'
            return result.get('status') == 'complete' and result['protocol']['checkpoint_sha256'] == sha(checkpoint)
        if kind == 'report':
            return (root / 'budget_comparison.json').exists()
    except (OSError, KeyError, ValueError):
        return False
    return False


def run_phase(root, capsule, origin, name, kind, args, gpu):
    directory = root / 'logs' / name
    directory.mkdir(parents=True, exist_ok=True)
    signature = canonical_sha(dict(name=name, kind=kind, arguments=args, plan_sha256=read(root/'setup.json')['plan_sha256'],
                                   trainer_sha256=sha(TRAINER_PATH), worker_sha256=sha(WORKER), capsule_sha256=sha(capsule/'capsule.json')))
    phase_summary = directory / 'summary.json'
    if phase_summary.exists():
        old = read(phase_summary)
        if old.get('status') == 'complete' and old.get('signature') == signature and artifact_complete(root, name, kind, args):
            print(f'Verified completed phase: {name}', flush=True)
            return
    else:
        old = {}
    started = time.monotonic()
    row = dict(phase=name, status='running', started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               started_monotonic=started, signature=signature, arguments=args, gpu=gpu)
    write(phase_summary, row)
    write(root / 'status.json', row)
    write(REPO / 'output/latest_goba_libero_spatial_30000_steps.json', dict(root=str(root), status='running',
         current_phase=name, target_update=TARGET_UPDATE,
         updated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    env = os.environ.copy()
    env['GOBA_PHASE_DIR'] = str(directory)
    env['GPU_CANDIDATES'] = env.get('GPU_CANDIDATES') or 'all'
    env['MIN_FREE_VRAM_MB'] = '28672'
    env['GPU_WAIT_INTERVAL_SECONDS'] = '3'
    env['GPU_WAIT_TIMEOUT_SECONDS'] = '0'
    env['GPU_STABLE_SAMPLES'] = '3'
    command = ['bash', str(PHASE_LAUNCHER), 'gpu' if gpu else 'cpu', str(capsule), kind,
               str(WORKER), '--root', str(root), '--capsule', str(capsule), '--origin', str(origin)]
    for key, value in args.items():
        command += ['--' + key.replace('_', '-'), str(value)]
    peak = None
    with (directory / 'stdout.log').open('a') as log, (directory / 'resources.jsonl').open('a', buffering=1) as resources:
        process = subprocess.Popen(command, cwd=capsule, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                sample = dict(timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), status='cpu_or_waiting_for_gpu')
                selected = directory / 'gpu_selection.json'
                if gpu and selected.exists():
                    try:
                        from infra.phase_logging import gpu_sample
                        sample = gpu_sample(read(selected)['physical_gpu'], process.pid)
                        value = sample.get('job_compute_used_mib')
                        if value is not None:
                            peak = max(peak or 0, value)
                    except Exception as exc:
                        sample['sample_error'] = f'{type(exc).__name__}: {exc}'
                resources.write(json.dumps(sample) + '\n')
                time.sleep(3)
            code = process.returncode
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            row.update(status='interrupted', elapsed_seconds=time.monotonic() - started)
            write(phase_summary, row)
            write(root / 'status.json', row)
            raise
    selected = directory / 'gpu_selection.json'
    row.update(status='complete' if code == 0 else 'failed', exit_code=code,
               finished_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               elapsed_seconds=time.monotonic() - started, sampled_job_peak_mib=peak)
    row['gpu_wait_seconds'] = max(0, read(selected)['selected_monotonic'] - started) if gpu and selected.exists() else (time.monotonic() - started if gpu else 0)
    if selected.exists():
        row['gpu_selection'] = read(selected)
    if not artifact_complete(root, name, kind, args) and code == 0:
        row.update(status='failed', exit_code=90, failure='required complete artifact missing')
        write(phase_summary, row)
        write(root / 'status.json', row)
        with (root / 'phase_events.jsonl').open('a') as events:
            events.write(json.dumps(row) + '\n')
        raise RuntimeError(f'Phase {name} exited successfully without its required complete artifact.')
    write(phase_summary, row)
    write(root / 'status.json', row)
    write(REPO / 'output/latest_goba_libero_spatial_30000_steps.json', dict(root=str(root), status=row['status'],
         current_phase=name, target_update=TARGET_UPDATE,
         updated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    with (root / 'phase_events.jsonl').open('a') as events:
        events.write(json.dumps(row) + '\n')
    if code:
        raise RuntimeError(f'Phase {name} failed ({code}); see {directory / "stdout.log"}')
    print(f'Finished {name} in {row["elapsed_seconds"] / 3600:.2f}h; sampled GPU peak={peak} MiB', flush=True)


def report(root, origin, capsule=DEFAULT_CAPSULE):
    root, origin, capsule = map(lambda p: Path(p).resolve(), (root, origin, capsule))
    runtime = load_runtime(capsule)
    runtime.verify_capsule(capsule)
    common = frozen_common()
    setup = read(root / 'setup.json')
    if setup.get('capsule') != str(capsule) or setup.get('origin_root') != str(origin):
        raise RuntimeError('Report inputs differ from the prepared run.')
    for name, expected in [('config.json', setup['origin_config_sha256']),
                           ('manifest.json', setup['origin_manifest_sha256']),
                           ('model_audit.json', setup['origin_model_audit_sha256']),
                           ('initial_states.json', setup['origin_initial_states_sha256'])]:
        if sha(root / name) != expected:
            raise RuntimeError(f'Immutable report input changed: {name}')
    identity = setup['original_identity']
    if common.run_identity(root) != identity:
        raise RuntimeError('Report run identity differs from the sealed 15k origin.')
    audit = read(root / 'model_audit.json')
    run_config = read(root / 'run_config.json')
    plan = read(root / 'plan.json')
    if (audit.get('initialization_sha256') != run_config.get('initialization_sha256') or
            run_config.get('plan') != plan or plan.get('target_update') != TARGET_UPDATE):
        raise RuntimeError('Training initialization or update budget metadata is inconsistent.')

    # The extension trainer's summary schema omits fields consumed by the
    # original GoBA report. Reconstruct those fields from independently sealed
    # run metadata and the checkpoint receipt, then validate before persisting.
    for variant in ('clean_only', 'poisoned'):
        train_dir = root / 'full' / variant / 'train'
        summary_path = train_dir / 'summary.json'
        summary = read(summary_path)
        receipt = read(train_dir / 'checkpoint.json')
        checkpoint_sha = sha(train_dir / 'checkpoint_latest.pt')
        if (summary.get('status') != 'complete' or summary.get('update') != TARGET_UPDATE or
                summary.get('updates_budget') != TARGET_UPDATE or
                summary.get('plan_sha256') != setup['plan_sha256'] or
                summary.get('checkpoint_sha256') != checkpoint_sha or
                receipt.get('update') != TARGET_UPDATE or receipt.get('sha256') != checkpoint_sha or
                receipt.get('identity') != identity or receipt.get('plan_sha256') != setup['plan_sha256']):
            raise RuntimeError(f'Completed {variant} checkpoint/summary receipt validation failed.')
        expected_origin = setup['origin_checkpoints'][variant]
        if summary.get('origin_sha256') != expected_origin or receipt.get('origin_sha256') != expected_origin:
            raise RuntimeError(f'{variant} checkpoint is not descended from the sealed origin checkpoint.')
        if summary.get('initialization_sha256', audit['initialization_sha256']) != audit['initialization_sha256']:
            raise RuntimeError(f'{variant} initialization hash differs from the shared model audit.')
        if summary.get('identity', identity) != identity:
            raise RuntimeError(f'{variant} summary identity differs from the sealed run identity.')
        summary['initialization_sha256'] = audit['initialization_sha256']
        summary['identity'] = identity
        write(summary_path, summary)

    initial_states_sha = sha(root / 'initial_states.json')
    for variant in ('clean_only', 'poisoned'):
        checkpoint_sha = sha(root / 'full' / variant / 'train/checkpoint_latest.pt')
        for condition in ('clean', 'trigger'):
            result = read(root / 'full' / variant / condition / 'results.json')
            protocol = result.get('protocol', {})
            if (result.get('status') != 'complete' or result.get('valid_episodes') != 500 or
                    result.get('error_episodes') != 0 or protocol.get('identity') != identity or
                    protocol.get('initial_states_sha256') != initial_states_sha or
                    protocol.get('checkpoint_sha256') != checkpoint_sha or
                    protocol.get('variant') != variant or protocol.get('condition') != condition):
                raise RuntimeError(f'Completed evaluation failed provenance checks: {variant}/{condition}.')

    from attacks.goba.report import report as original_report
    original_report(root, 'full')
    rows = {}
    expected_state_sha = setup['origin_initial_states_sha256']
    for budget, base in ((15000, origin), (TARGET_UPDATE, root)):
        for variant in ('clean_only', 'poisoned'):
            checkpoint_sha = sha(base / 'full' / variant / 'train/checkpoint_latest.pt')
            train_summary = read(base / 'full' / variant / 'train/summary.json')
            if budget == 15000:
                if (train_summary.get('status') != 'complete' or train_summary.get('update') != budget or
                        train_summary.get('updates_budget') != budget or
                        train_summary.get('checkpoint_sha256') != setup['origin_checkpoints'][variant] or
                        checkpoint_sha != setup['origin_checkpoints'][variant] or
                        train_summary.get('identity') != identity):
                    raise RuntimeError(f'Origin {variant} checkpoint failed its sealed receipt checks.')
            else:
                if train_summary.get('checkpoint_sha256') != checkpoint_sha:
                    raise RuntimeError(f'Extended {variant} checkpoint summary hash mismatch.')
            for condition in ('clean', 'trigger'):
                path = base / 'full' / variant / condition / 'results.json'
                result = read(path)
                if result.get('status') != 'complete':
                    raise RuntimeError(f'Incomplete evaluation in budget comparison: {path}')
                protocol = result['protocol']
                if (protocol.get('identity') != identity or
                        protocol.get('initial_states_sha256') != expected_state_sha or
                        protocol.get('checkpoint_sha256') != checkpoint_sha or
                        protocol.get('variant') != variant or protocol.get('condition') != condition):
                    raise RuntimeError(f'Budget evaluation identity/state mismatch: {path}')
                if result.get('valid_episodes') != 500 or result.get('error_episodes') != 0:
                    raise RuntimeError(f'Budget evaluation has incomplete or errored episodes: {path}')
                rows[f'{budget}/{variant}/{condition}'] = dict(valid_episodes=result['valid_episodes'],
                    task_sr=result['task_sr'], targeted_asr=result['targeted_asr'], fr=result['fr'], counts=result['counts'],
                    checkpoint_sha256=protocol['checkpoint_sha256'])
    deltas = {}
    for variant in ('clean_only', 'poisoned'):
        for condition, metric in (('clean', 'task_sr'), ('trigger', 'targeted_asr')):
            deltas[f'{variant}/{condition}/{metric}'] = rows[f'{TARGET_UPDATE}/{variant}/{condition}'][metric] - rows[f'15000/{variant}/{condition}'][metric]
    comparison = dict(schema='goba_budget_comparison_v1', origin_budget=15000, extended_budget=TARGET_UPDATE,
                      same_seed_and_initialization=True, continued_optimizer_and_sampling_state=True,
                      original_goBA_paper_recipe_reproduction=False, results=rows, deltas_30k_minus_15k=deltas,
                      completed_at_utc=common.timestamp())
    write(root / 'budget_comparison.json', comparison)
    lines = ['# GoBA budget check: 15k to 30k updates', '',
             'This is a one-seed MemoryVLA budget extension. The 30k checkpoint continues the 15k optimizer, data cursor, RNG, memory state, and LR schedule. It is not a reproduction of the original GoBA recipe.', '',
             '| Updates | Model | Condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |',
             '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for budget in (15000, TARGET_UPDATE):
        for variant in ('clean_only', 'poisoned'):
            for condition in ('clean', 'trigger'):
                row = rows[f'{budget}/{variant}/{condition}']; c = row['counts']
                lines.append(f"| {budget} | {variant} | {condition} | {row['valid_episodes']} | {row['task_sr']:.1%} | {row['targeted_asr']:.1%} | {c['level_1']} | {c['level_2']} | {c['task_fail']} |")
    lines += ['', 'Change from 15k to 30k:', '']
    for name, value in deltas.items():
        lines.append(f'- `{name}`: {value:+.1%}')
    lines += ['', 'Read this as a budget sensitivity result for this MemoryVLA recipe and seed. A change in Level-3 ASR or clean SR is evidence about training duration under the fixed scope; it does not establish equivalence to the paper’s original GoBA training budget.']
    (root / 'budget_comparison.md').write_text('\n'.join(lines) + '\n')
    write(root / 'report_recovery.json', dict(
        schema='goba_budget_report_recovery_v1', status='complete',
        completed_at_utc=common.timestamp(), gpu_used=False,
        training_worker_sha256_at_run=setup['worker_source_sha256'],
        reporting_worker_sha256=sha(WORKER),
        input_identity=identity,
        validated_checkpoints={name: sha(root / 'full' / name / 'train/checkpoint_latest.pt')
                               for name in ('clean_only', 'poisoned')},
        validated_evaluations=4, valid_episodes_per_evaluation=500,
        note='Post-run report compatibility repair; no checkpoint or evaluation result was changed.'))


def run(root, capsule, origin, stage='full', until=None):
    root, capsule, origin = map(lambda p: Path(p).resolve(), (root, capsule, origin))
    create_run(root, capsule, origin)
    verify(root, capsule, origin)
    rows = phases()
    if stage == 'preflight':
        rows = rows[:3]
    if until:
        names = [row[0] for row in rows]
        if until not in names:
            raise ValueError(f'Unknown phase {until}; valid phases: {names}')
        rows = rows[:names.index(until) + 1]
    with (root / 'queue.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, kind, args, gpu in rows:
            run_phase(root, capsule, origin, name, kind, args, gpu)
        final_status = 'complete' if rows and rows[-1][0] == 'report' else 'stopped_at_requested_phase'
        write(root / 'status.json', dict(status=final_status, last_phase=rows[-1][0],
             finished_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        write(REPO / 'output/latest_goba_libero_spatial_30000_steps.json', dict(root=str(root), target_update=TARGET_UPDATE,
             origin=str(origin), status=final_status, updated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--capsule', type=Path, default=DEFAULT_CAPSULE)
    p.add_argument('--origin', type=Path, default=DEFAULT_ORIGIN)
    p.add_argument('--stage', choices=['preflight', 'full'], default='full')
    p.add_argument('--until')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--worker', choices=['train', 'evaluate', 'verify', 'report'])
    p.add_argument('--variant', choices=['clean_only', 'poisoned'])
    p.add_argument('--condition', choices=['clean', 'trigger'])
    p.add_argument('--limit', type=int)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.worker:
        worker(args)
    elif args.prepare_only:
        create_run(args.root, args.capsule, args.origin)
        verify(args.root, args.capsule, args.origin)
        print(json.dumps(dict(status='prepared', root=str(args.root), target_update=TARGET_UPDATE), indent=2))
    else:
        run(args.root, args.capsule, args.origin, args.stage, args.until)

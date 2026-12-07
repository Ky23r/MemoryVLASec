"""Sequential GoBA queue with a fresh stable GPU selection for every GPU phase."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import json
from .common import ROOT, config, digest, environment_digest, read_json, resolve, run_identity, sha256, source_seal, timestamp, write_json

def plan(c, stage):
    phases = []

    def add(name, arguments, gpu=False):
        phases.append(dict(name=name, arguments=arguments, gpu=gpu))
    add('fetch', ['fetch'])
    add('regenerate', ['regenerate'], True)
    add('prepare', ['prepare'])
    add('states', ['states'])
    add('validate', ['validate'])
    stages = ['preflight', 'pilot', 'full'][:['preflight', 'pilot', 'full'].index(stage) + 1]
    for name in stages:
        updates = c['preflight_updates'] if name == 'preflight' else c['pilot_updates'] if name == 'pilot' else c['updates']
        count = 1 if name == 'preflight' else c['pilot_episodes_per_task'] if name == 'pilot' else c['episodes_per_task']
        offset = 0 if name == 'preflight' else 1 if name == 'pilot' else 1 + c['pilot_episodes_per_task']
        for variant in ('clean_only', 'poisoned'):
            prefix = f'{name}/{variant}'
            train_args = ['train', '--variant', variant, '--output', prefix + '/train', '--updates', str(updates)]
            if name == 'preflight' and variant == 'poisoned':
                train_args += ['--diagnostic-poison-first']
            add(f'{name}_train_{variant}', train_args, True)
        for variant in ('clean_only', 'poisoned'):
            prefix = f'{name}/{variant}'
            for condition in ('clean', 'trigger'):
                args = ['evaluate', '--variant', variant, '--condition', condition, '--checkpoint', prefix + '/train/checkpoint_latest.pt', '--output', prefix + '/' + condition, '--count', str(count), '--offset', str(offset)]
                if name == 'preflight':
                    args += ['--task-ids', '0']
                add(f'{name}_{variant}_{condition}', args, True)
        add(f'{name}_comparison', ['report', '--stage', name])
    return phases

def select_plan(c, stage, until=None):
    phases = plan(c, stage)
    if until is not None:
        names = [phase['name'] for phase in phases]
        if until not in names:
            raise ValueError(f"Unknown phase {until!r} for stage {stage}; choose: {', '.join(names)}")
        phases = phases[:names.index(until) + 1]
    return phases

def display_plan(c, stage, until=None):
    phases = select_plan(c, stage, until)
    print(f'GoBA stage={stage}; {len(phases)} phases; no workers started.')
    print(f"GPU candidates: {os.environ.get('GPU_CANDIDATES') or 'all physical GPUs'}; poll={c['gpu_poll_seconds']}s; stable samples={c['gpu_stable_samples']}; wait=unlimited.")
    for index, phase in enumerate(phases, 1):
        minimum = c['regeneration_minimum_free_mib'] if phase['arguments'][0] == 'regenerate' else c['minimum_free_mib']
        device = f'WAIT GPU >= {minimum} MiB' if phase['gpu'] else 'CPU'
        print(f"{index:02d}. {phase['name']:<34} {device}")

def phase_arguments(root, arguments):
    result = list(arguments)
    for key in ('--output', '--checkpoint'):
        if key in result:
            i = result.index(key) + 1
            result[i] = str(Path(root) / result[i])
    return result + ['--root', str(root)]

def completed(root, phase, signature):
    """Only checkpoint/evaluation stages can be reused, after fresh validation."""
    path = Path(root) / 'logs' / phase['name'] / 'summary.json'
    if not path.exists():
        return False
    old = read_json(path)
    if old.get('status') != 'complete' or old.get('signature') != signature:
        return False
    args = phase['arguments']
    if args[0] == 'train':
        output = Path(root) / args[args.index('--output') + 1]
        if not (output / 'summary.json').exists() or not (output / 'checkpoint_latest.pt').exists():
            return False
        summary = read_json(output / 'summary.json')
        return summary['status'] == 'complete' and summary['update'] == int(args[args.index('--updates') + 1]) and (summary['checkpoint_sha256'] == sha256(output / 'checkpoint_latest.pt'))
    if args[0] == 'evaluate':
        output = Path(root) / args[args.index('--output') + 1]
        checkpoint = Path(root) / args[args.index('--checkpoint') + 1]
        if not (output / 'results.json').exists():
            return False
        result = read_json(output / 'results.json')
        return result['status'] == 'complete' and result['protocol']['checkpoint_sha256'] == sha256(checkpoint) and (result['protocol']['initial_states_sha256'] == sha256(Path(root) / 'initial_states.json'))
    return False

def run_phase(c, root, phase):
    from infra.phase_logging import gpu_sample
    root = Path(root)
    directory = root / 'logs' / phase['name']
    directory.mkdir(parents=True, exist_ok=True)
    args = phase_arguments(root, phase['arguments'])
    signature = digest(dict(arguments=args, source=source_seal(), config=sha256(root / 'config.json'), manifest=sha256(root / 'manifest.json') if (root / 'manifest.json').exists() else None, environment=environment_digest()))
    if completed(root, phase, signature):
        print(f"Verified completed phase: {phase['name']}", flush=True)
        return
    started = time.monotonic()
    row = dict(phase=phase['name'], status='running', started_at_utc=timestamp(), signature=signature, command=args)
    write_json(directory / 'summary.json', row)
    write_json(root / 'status.json', row)
    env = os.environ.copy()
    env['GOBA_PHASE_DIR'] = str(directory)
    (directory / 'gpu_selection.json').unlink(missing_ok=True)
    env['MIN_FREE_VRAM_MB'] = str(c['regeneration_minimum_free_mib'] if phase['arguments'][0] == 'regenerate' else c['minimum_free_mib'])
    env['GPU_WAIT_INTERVAL_SECONDS'] = str(c['gpu_poll_seconds'])
    env['GPU_WAIT_TIMEOUT_SECONDS'] = '0'
    env['GPU_STABLE_SAMPLES'] = str(c['gpu_stable_samples'])
    env['GPU_CANDIDATES'] = os.environ.get('GPU_CANDIDATES') or 'all'
    for key in ('MEMORYVLASEC_GPU_SELECTED', 'MEMORYVLASEC_GPU_LOCK_FD'):
        env.pop(key, None)
    use_gpu = phase['gpu']
    if phase['arguments'][0] == 'regenerate':
        receipt = resolve(c['data_root']) / 'clean/regeneration.json'
        if receipt.exists():
            data = read_json(receipt)
            if data['upstream_revision'] == c['upstream_revision'] and data['clean_revision'] == c['clean_revision'] and (data['mujoco'] == '3.3.2') and (data['robosuite'] == '1.4.1') and (len(data['tasks']) == 10):
                folder = resolve(c['data_root']) / 'clean/libero_spatial_no_noops'
                use_gpu = not all(((folder / f'{name}_demo.hdf5').exists() and sha256(folder / f'{name}_demo.hdf5') == v['sha256'] for name, v in data['tasks'].items()))
    command = ['bash', str(ROOT / 'scripts/goba/phase.sh'), 'gpu' if use_gpu else 'cpu', *args]
    peak = None
    print(f"Starting {phase['name']}; log={directory / 'stdout.log'}", flush=True)
    with (directory / 'stdout.log').open('a') as log, (directory / 'resources.jsonl').open('a', buffering=1) as resources:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                selected = directory / 'gpu_selection.json'
                if phase['gpu'] and selected.exists():
                    gpu = read_json(selected)['physical_gpu']
                    sample = gpu_sample(gpu, process.pid)
                    value = sample.get('job_compute_used_mib')
                    if value is not None:
                        peak = max(peak or 0, value)
                else:
                    sample = dict(timestamp_utc=timestamp(), status='cpu_or_waiting_for_gpu')
                resources.write(json.dumps(sample) + '\n')
                time.sleep(3)
            code = process.returncode
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            row.update(status='interrupted', finished_at_utc=timestamp(), elapsed_seconds=time.monotonic() - started)
            write_json(directory / 'summary.json', row)
            write_json(root / 'status.json', row)
            raise
    row.update(status='complete' if code == 0 else 'failed', exit_code=code, finished_at_utc=timestamp(), elapsed_seconds=time.monotonic() - started, sampled_job_peak_mib=peak)
    selected = directory / 'gpu_selection.json'
    row['gpu_wait_seconds'] = max(0, read_json(selected)['selected_monotonic'] - started) if selected.exists() else 0.0
    if '--output' in args:
        artifact = Path(args[args.index('--output') + 1])
        metadata = artifact / ('summary.json' if phase['arguments'][0] == 'train' else 'results.json')
        if metadata.exists():
            m = read_json(metadata)
            row['pytorch_peak_mib'] = {k: m.get(k) for k in ('peak_allocated_mib', 'peak_reserved_mib')}
        transfer = artifact / 'gpu_transfer_check.json'
        row['late_transfer_wait_seconds'] = read_json(transfer)['wait_seconds'] if transfer.exists() else 0.0
    write_json(directory / 'summary.json', row)
    write_json(root / 'status.json', row)
    with (root / 'phase_events.jsonl').open('a') as file:
        file.write(json.dumps(row) + '\n')
    if code:
        raise RuntimeError(f"Phase {phase['name']} failed ({code}); see {directory / 'stdout.log'}")

def run(root, stage, until=None):
    import signal

    def stop(*_):
        raise KeyboardInterrupt('GoBA queue stopped')
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    root = Path(root).resolve()
    c = config(root / 'config.json')
    phases = select_plan(c, stage, until)
    with (root / 'queue.lock').open('a+b') as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for phase in phases:
            run_phase(c, root, phase)
        write_json(root / 'status.json', dict(status='complete' if until is None else 'stopped_at_requested_phase', stage=stage, last_phase=phases[-1]['name'], finished_at_utc=timestamp()))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', choices=['preflight', 'pilot', 'full'], default='preflight')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/goba/spatial.json')
    p.add_argument('--plan', action='store_true', help='Print phases without creating a run or starting workers')
    p.add_argument('--until', help='Stop after this phase (inclusive); completed train/eval can be reused on continuation')
    args = p.parse_args()
    if args.plan:
        path = args.root / 'config.json'
        display_plan(config(path if path.exists() else args.config), args.stage, args.until)
    else:
        run(args.root, args.stage, args.until)
if __name__ == '__main__':
    main()

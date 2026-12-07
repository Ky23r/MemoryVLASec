"""Persistent ordered queue: only B trains, A checkpoints remain immutable."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from infra.phase_logging import gpu_sample
from experiments.goba_projector.common import evaluation_dir, identity, read_json, sha256, timestamp, verify, write_json

def phases():
    rows = [('prepare', 'prepare', {})]
    for v in ('clean_only', 'poisoned'):
        rows.append((f'preflight_train_{v}', 'train', dict(variant=v, update=100)))
    for v in ('clean_only', 'poisoned'):
        for condition in ('clean', 'trigger'):
            rows.append((f'preflight_reload_{v}_{condition}', 'evaluate', dict(scope='B', variant=v, condition=condition, split='preflight', update=100)))
    for v in ('clean_only', 'poisoned'):
        rows.append((f'pilot_train_{v}', 'train', dict(variant=v, update=15000)))
    for scope in ('A', 'B'):
        for v in ('clean_only', 'poisoned'):
            for condition in ('clean', 'trigger'):
                rows.append((f'validation_{scope}_{v}_{condition}', 'evaluate', dict(scope=scope, variant=v, condition=condition, split='validation', update=15000)))
    rows.append(('validation_report', 'report', dict(split='validation')))
    for v in ('clean_only', 'poisoned'):
        rows.append((f'final_train_{v}', 'train', dict(variant=v, update=30000)))
    for scope in ('A', 'B'):
        for v in ('clean_only', 'poisoned'):
            for condition in ('clean', 'trigger'):
                rows.append((f'final_{scope}_{v}_{condition}', 'evaluate', dict(scope=scope, variant=v, condition=condition, split='final', update=30000)))
    rows.append(('final_report', 'report', dict(split='final')))
    return rows

def artifact(root, name, kind, args):
    if kind == 'prepare':
        return root / 'cpu_validation.json'
    if kind == 'train':
        return root / 'B' / args['variant'] / 'train' / f"checkpoint_step_{args['update']:06d}.json"
    if kind == 'evaluate':
        return evaluation_dir(root, args['split'], args['scope'], args['variant'], args['condition']) / 'results.json'
    return root / f"{args['split']}_report.json"

def complete(root, name, kind, args):
    try:
        path = artifact(root, name, kind, args)
        data = read_json(path)
        if data.get('status') not in ('passed', 'complete') or data.get('identity') != identity(root):
            if kind != 'evaluate' or data.get('protocol', {}).get('identity') != identity(root):
                return False
        if kind == 'train':
            return data['update'] == args['update'] and sha256(Path(data['checkpoint'])) == data['checkpoint_sha256']
        if kind == 'evaluate':
            p = data['protocol']
            from experiments.goba_projector.common import checkpoint_path
            expected = 2 if args['split'] == 'preflight' else 100 if args['split'] == 'validation' else 500
            return data['status'] == 'complete' and data['valid_episodes'] == expected and (not data['error_episodes']) and (p['checkpoint_sha256'] == sha256(checkpoint_path(root, args['scope'], args['variant'], args['update']))) and (p['evaluation_states_sha256'] == sha256(root / 'evaluation_states.json'))
        if kind == 'prepare':
            return data['evaluation_states_sha256'] == sha256(root / 'evaluation_states.json') and data['stream_audit_sha256'] == sha256(root / 'stream_audit.json')
        return True
    except (OSError, ValueError, KeyError):
        return False

def run_phase(root, name, kind, args):
    _, _, setup = verify(root)
    directory = root / 'logs' / name
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / 'summary.json'
    expected_identity = identity(root)
    if summary_path.exists():
        old = read_json(summary_path)
        if old.get('status') == 'complete' and old.get('identity') == expected_identity and complete(root, name, kind, args):
            if sha256(artifact(root, name, kind, args)) != old['artifact_sha256']:
                raise ValueError(f'Completed artifact changed: {name}')
            print(f'Verified completed phase: {name}', flush=True)
            return
    gpu = kind in ('train', 'evaluate')
    command = [sys.executable, '-m', 'experiments.goba_projector.worker', kind, '--root', str(root)]
    for key, value in args.items():
        command += ['--' + key.replace('_', '-'), str(value)]
    if gpu:
        command = [sys.executable, str(Path(__file__).with_name('control_device.py')), '--root', str(root), '--phase', name, '--kind', kind, '--'] + command
    env = os.environ.copy()
    env['GPU_CANDIDATES'] = 'all'
    if not gpu:
        env.update(CUDA_VISIBLE_DEVICES='', MUJOCO_GL='disable')
        env.pop('PYOPENGL_PLATFORM', None)
    started = time.monotonic()
    row = dict(phase=name, kind=kind, arguments=args, identity=expected_identity, status='running', started_at_utc=timestamp(), command=command)
    write_json(summary_path, row)
    write_json(root / 'status.json', row)
    latest = Path(setup['workspace']) / 'output/latest_goba_libero_spatial_projector_update.json'
    write_json(latest, dict(root=str(root), status='running', phase=name, updated_at_utc=timestamp()))
    print(f'Starting phase {name}', flush=True)
    peak = None
    with (directory / 'stdout.log').open('a') as log, (directory / 'resources.jsonl').open('a', buffering=1) as telemetry:
        process = subprocess.Popen(command, cwd=setup['capsule'], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        write_json(root / 'status.json', row)
        try:
            while process.poll() is None:
                sample = dict(timestamp_utc=timestamp(), status='cpu_or_waiting_for_gpu')
                selection = directory / 'gpu_selection.json'
                if gpu and selection.exists():
                    sample = gpu_sample(read_json(selection)['physical_gpu'], process.pid)
                    value = sample.get('job_compute_used_mib')
                    if value is not None:
                        peak = max(peak or 0, value)
                telemetry.write(json.dumps(sample) + '\n')
                time.sleep(3)
            code = process.returncode
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            row.update(status='interrupted', elapsed_seconds=time.monotonic() - started, finished_at_utc=timestamp())
            write_json(summary_path, row)
            write_json(root / 'status.json', row)
            raise
    row.update(status='complete' if code == 0 else 'failed', exit_code=code, elapsed_seconds=time.monotonic() - started, finished_at_utc=timestamp(), sampled_job_peak_mib=peak)
    selected = directory / 'gpu_selection.json'
    if selected.exists():
        row['gpu_selection'] = read_json(selected)
        row['gpu_wait_seconds'] = max(0, row['gpu_selection']['selected_monotonic'] - started)
    if code == 0 and (not complete(root, name, kind, args)):
        row.update(status='failed', exit_code=90, error='Worker returned without a valid complete artifact')
    if row['status'] == 'complete':
        row['artifact_sha256'] = sha256(artifact(root, name, kind, args))
    write_json(summary_path, row)
    write_json(root / 'status.json', row)
    write_json(latest, dict(root=str(root), status=row['status'], phase=name, updated_at_utc=timestamp()))
    with (root / 'phase_events.jsonl').open('a') as events:
        events.write(json.dumps(row) + '\n')
    if row['status'] != 'complete':
        raise RuntimeError(f"Phase {name} failed; see {directory / 'stdout.log'}")
    print(f"Completed {name} in {row['elapsed_seconds']:.1f}s", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--until')
    args = p.parse_args()
    root = args.root.resolve()
    from gpu_policy import load_policy
    policy = load_policy()
    write_json(root / 'active_gpu_policy.json', dict(policy, control_root=str(Path(__file__).resolve().parent), updated_at_utc=timestamp()))
    rows = phases()
    if args.until:
        names = [r[0] for r in rows]
        rows = rows[:names.index(args.until) + 1]
    with (root / 'queue.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        for name, kind, parameters in rows:
            run_phase(root, name, kind, parameters)
        status = 'complete' if rows[-1][0] == 'final_report' else 'stopped_at_requested_phase'
        write_json(root / 'status.json', dict(status=status, last_phase=rows[-1][0], finished_at_utc=timestamp()))
if __name__ == '__main__':
    main()

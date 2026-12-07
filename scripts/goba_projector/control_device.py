"""Infinite shared-lock GPU admission, graphics quarantine, then worker exec."""
import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from attacks.goba.gpu_wait import candidates, snapshot, wait_for_gpu
from experiments.goba_projector.common import read_json, timestamp, verify, write_json


def minimum(root, kind):
    _, cfg, _ = verify(root)
    if kind != 'train':
        return cfg['evaluation_minimum_free_mib']
    measurements = []
    for variant in ('clean_only', 'poisoned'):
        receipt = root/'B'/variant/'train/checkpoint_step_000100.json'
        if receipt.exists():
            data = read_json(receipt)
            measurements.append(max(data['peak_allocated_mib'], data['peak_reserved_mib'])+cfg['headroom_mib'])
    # The first two real preflights retain the initial conservative threshold.
    if len(measurements) < 2:
        from gpu_policy import load_policy
        return load_policy()['train_minimum_free_mib']
    logs = root/'logs'
    for name in ('preflight_train_clean_only', 'preflight_train_poisoned'):
        path = logs/name/'summary.json'
        if path.exists():
            peak = read_json(path).get('sampled_job_peak_mib')
            if peak:
                measurements.append(peak+cfg['headroom_mib'])
    return max(28672, int(math.ceil(max(measurements)/1024)*1024))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--phase', required=True)
    p.add_argument('--kind', choices=('train', 'evaluate'), required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    root = args.root.resolve()
    _, cfg, setup = verify(root)
    directory = root/'logs'/args.phase
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('Missing worker command')
    (directory/'gpu_selection.json').unlink(missing_ok=True)
    threshold = minimum(root, args.kind)
    from gpu_policy import load_policy
    policy = load_policy()
    allowed = candidates(policy['gpu_candidates'])
    if (cfg['gpu_poll_seconds'], cfg['gpu_stable_samples']) != (policy['poll_seconds'], policy['stable_samples']):
        raise ValueError('Polling/stability differs from approved operational policy')
    quarantine_path = root/'graphics_quarantine.json'
    quarantine = read_json(quarantine_path) if quarantine_path.exists() else {}
    while True:
        try:
            current = snapshot()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            write_json(directory/'gpu_wait.json', dict(status='waiting_for_gpu', timestamp_utc=timestamp(),
                       query_error=str(exc), timeout_seconds=0))
            time.sleep(cfg['gpu_poll_seconds'])
            continue
        indices = set(current) if allowed is None else allowed
        if args.kind == 'evaluate':
            indices = {i for i in indices if current[i]['uuid'] not in quarantine}
        if not indices:
            write_json(directory/'gpu_wait.json', dict(status='waiting_for_healthy_graphics_gpu',
                       timestamp_utc=timestamp(), quarantined=quarantine, timeout_seconds=0))
            time.sleep(cfg['gpu_poll_seconds'])
            continue
        lock, selected = wait_for_gpu(directory, Path(setup['workspace'])/'.cache/gpu_locks', threshold,
            cfg['gpu_poll_seconds'], cfg['gpu_stable_samples'], indices)
        gpu = selected['physical_gpu']
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), DEVICE='cuda', MUJOCO_EGL_DEVICE_ID=str(gpu),
                   MEMORYVLASEC_GPU_SELECTED=str(gpu), MEMORYVLASEC_GPU_LOCK_FD=str(lock.fileno()),
                   GOBA_PHASE_DIR=str(directory), GOBA_TRANSFER_MIN_MIB=str(threshold),
                   MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
        if args.kind == 'evaluate':
            health = [sys.executable, '-m', 'attacks.goba.render_health', '--output', str(directory/'render_health')]
            try:
                result = subprocess.run(health, env=env, timeout=120)
                passed = result.returncode == 0
            except subprocess.TimeoutExpired:
                passed = False
            if not passed:
                quarantine[selected['uuid']] = dict(physical_gpu=gpu, failed_at_utc=timestamp(), phase=args.phase)
                write_json(quarantine_path, quarantine)
                lock.close()
                print(f'GPU {gpu} failed graphics health; quarantined for camera phases; selecting another.', flush=True)
                continue
        process = subprocess.Popen(command, env=env, pass_fds=(lock.fileno(),))
        def stop(signum, frame):
            process.terminate()
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, stop)
        try:
            code = process.wait()
        finally:
            lock.close()
        if code == 75:
            with (directory/'resource_retries.jsonl').open('a') as events:
                import json
                events.write(json.dumps(dict(timestamp_utc=timestamp(), physical_gpu=gpu,
                    reason='VRAM changed before transfer; worker requested fresh admission'))+'\n')
            print('Released stale GPU admission; returning to the shared all-GPU wait.', flush=True)
            continue
        raise SystemExit(code)


if __name__ == '__main__':
    main()

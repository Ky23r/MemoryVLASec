"""GoBA-only stable GPU selection; exec keeps the shared advisory lock alive."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT, timestamp, write_json


def candidates(value):
    if not value.strip() or value.strip().lower() == 'all':
        return None
    words = value.replace(',', ' ').split()
    if any(not item.isascii() or not item.isdecimal() for item in words):
        raise ValueError('GPU_CANDIDATES must be all or physical GPU indices.')
    return {int(item) for item in words}


def snapshot():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True, timeout=15)
    rows = {}
    for line in result.stdout.splitlines():
        index, uuid, free, total, utilization = (item.strip() for item in line.split(','))
        index = int(index)
        rows[index] = dict(physical_gpu=index, uuid=uuid, free_mib=int(free), total_mib=int(total),
                           utilization_percent=int(utilization) if utilization.isdecimal() else None)
    if not rows:
        raise RuntimeError('nvidia-smi returned no GPUs')
    return rows


def wait_for_gpu(directory, lock_dir, minimum, interval=3, stable_samples=3, allowed=None,
                 query=snapshot, sleep=time.sleep):
    """Wait without timeout, acquiring the same gpu_N.lock as other workflows."""
    if minimum <= 0 or interval <= 0 or stable_samples <= 0:
        raise ValueError('GPU threshold, interval and stable samples must be positive.')
    directory, lock_dir = Path(directory), Path(lock_dir)
    directory.mkdir(parents=True, exist_ok=True); lock_dir.mkdir(parents=True, exist_ok=True)
    counts = {}; identities = {}; started = time.monotonic()
    print(f'Waiting on GPUs {sorted(allowed) if allowed is not None else "all physical GPUs"}: '
          f'>={minimum} MiB for {stable_samples} consecutive samples, poll={interval}s, no timeout.', flush=True)
    while True:
        row = dict(timestamp_utc=timestamp(), status='waiting_for_gpu', minimum_free_mib=minimum,
                   stable_samples_required=stable_samples, poll_seconds=interval,
                   wait_seconds=time.monotonic()-started, candidates='all' if allowed is None else sorted(allowed))
        try:
            rows = query()
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
            counts.clear(); identities.clear()
            row['query_error'] = str(error)
            write_json(directory/'gpu_wait.json', row)
            print(f'GPU query failed; stable counters reset: {error}', flush=True)
            sleep(interval); continue
        if allowed is not None and allowed - rows.keys():
            raise ValueError(f'Requested physical GPUs are absent: {sorted(allowed-rows.keys())}')
        active = {index: info for index, info in rows.items() if allowed is None or index in allowed}
        # A disappeared/replaced device must establish stability again.
        for index in set(counts)-active.keys():
            counts.pop(index, None); identities.pop(index, None)
        for index, info in active.items():
            previous = counts.get(index, 0) if identities.get(index) == info['uuid'] else 0
            counts[index] = previous+1 if info['free_mib'] >= minimum else 0
            identities[index] = info['uuid']
        row['gpus'] = [dict(info, stable_samples=counts[index]) for index, info in sorted(active.items())]
        write_json(directory/'gpu_wait.json', row)
        eligible = sorted((info for index, info in active.items() if counts[index] >= stable_samples),
                          key=lambda info: (-info['free_mib'], info['physical_gpu']))
        for info in eligible:
            index = info['physical_gpu']
            file = (lock_dir/f'gpu_{index}.lock').open('a+b')
            chosen = False
            try:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                # Jobs outside this project do not honor our lock.
                try:
                    fresh = query().get(index)
                except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
                    fresh = None
                if fresh is None or fresh['uuid'] != info['uuid'] or fresh['free_mib'] < minimum:
                    counts[index] = 0
                    continue
                selected = dict(fresh, selected_monotonic=time.monotonic(), timestamp_utc=timestamp(),
                                wait_seconds=time.monotonic()-started, stable_samples=counts[index],
                                stable_samples_required=stable_samples, poll_seconds=interval,
                                minimum_free_mib=minimum)
                write_json(directory/'gpu_selection.json', selected)
                write_json(directory/'gpu_wait.json', dict(selected, status='selected'))
                os.set_inheritable(file.fileno(), True)
                print(f'Selected physical GPU {index}: {fresh["free_mib"]} MiB free; '
                      f'{counts[index]} stable samples. Policy device cuda:0.', flush=True)
                chosen = True
                return file, selected
            finally:
                if not chosen:
                    file.close()
        print('No stable, sufficiently free, unlocked GPU; waiting.', flush=True)
        sleep(interval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('A worker command after -- is required.')
    directory = Path(os.environ['GOBA_PHASE_DIR'])
    (directory/'gpu_selection.json').unlink(missing_ok=True)
    lock, selected = wait_for_gpu(
        directory, os.environ.get('GPU_LOCK_DIR', str(ROOT/'.cache/gpu_locks')),
        int(os.environ['MIN_FREE_VRAM_MB']), int(os.environ.get('GPU_WAIT_INTERVAL_SECONDS', '3')),
        int(os.environ.get('GPU_STABLE_SAMPLES', '3')), candidates(os.environ.get('GPU_CANDIDATES', 'all')))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(selected['physical_gpu']), DEVICE='cuda',
               MUJOCO_EGL_DEVICE_ID=str(selected['physical_gpu']),
               MEMORYVLASEC_GPU_SELECTED=str(selected['physical_gpu']),
               MEMORYVLASEC_GPU_LOCK_FD=str(lock.fileno()))
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()

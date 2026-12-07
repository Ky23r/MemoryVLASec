#!/usr/bin/env python3
"""Wait on physical GPU 4, run training, and recover GPU OOMs in a fresh process."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REVISION = '72f06acc50b0244edc8a14c257b76f371b72759d'


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def latest_checkpoint(directory):
    candidates = list(directory.glob('checkpoint_step_*.pt'))
    recovery = directory / 'checkpoint_latest.pt'
    if recovery.is_file():
        candidates.append(recovery)
    return max(candidates, key=lambda path: path.stat().st_mtime_ns) if candidates else None


def is_oom(log):
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 256 * 1024))
        tail = stream.read().decode(errors='replace')
    return bool(re.search(r'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED', tail, re.I))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'output/robomme/dropvla_2_triggers_dataset_seed_42')
    parser.add_argument('--min-free-mib', type=int, default=24576)
    parser.add_argument('--poll-seconds', type=int, default=3)
    args = parser.parse_args()
    run = args.run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / 'logs').mkdir(exist_ok=True)
    # Prevent a second queue for this output; unrelated jobs are never touched.
    controller_lock = (run / 'controller.lock').open('w')
    fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def status(state, **extra):
        payload = {'status': state, 'utc': datetime.now(timezone.utc).isoformat(),
                   'physical_gpu': 4, 'run_root': str(run), **extra}
        write_json(run / 'status.json', payload)
        print(json.dumps(payload), flush=True)

    status('preparing_assets')
    from huggingface_hub import snapshot_download
    model = None
    for retry in range(1, 6):
        try:
            model = snapshot_download('Yinpei/memoryvla_ckpt', revision=REVISION,
                                      cache_dir=str(ROOT / '.cache/memoryvlasec'),
                                      allow_patterns=['config.json', 'config.yaml', 'dataset_statistics.json', 'checkpoints/*.pt'])
            break
        except Exception as error:
            status('asset_download_retry', attempt=retry, error=str(error))
            if retry == 5:
                raise
            time.sleep(15)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='4', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               HF_HOME=str(ROOT / '.cache/memoryvlasec'), HF_HUB_CACHE=str(ROOT / '.cache/memoryvlasec'),
               PYTHONUNBUFFERED='1', TF_CPP_MIN_LOG_LEVEL='3',
               TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    manifest = {'base_model': 'Yinpei/memoryvla_ckpt', 'revision': REVISION,
                'model_snapshot': model, 'dataset': str(args.dataset.resolve()), 'physical_gpu': 4,
                'initial_min_free_mib': args.min_free_mib, 'oom_policy': 'fresh process, restore latest atomic checkpoint; raise headroom by 4096 MiB per OOM',
                'label_policy': 'ab_second_query_open_gripper', 'recovery_interval': 250,
                'reference_run': str(ROOT / 'output/dropvla_2_triggers_libero_spatial_20261115T181519Z'),
                'training': loads_artifact_json((args.dataset / 'plan.json').read_text())['config']['training'],
                'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in [Path(__file__), ROOT / 'scripts/train_robomme_two_triggers.py',
                                               ROOT / 'scripts/robomme_training_recovery.py',
                                               ROOT / 'scripts/robomme_prediction_validation.py',
                                               ROOT / 'scripts/prepare_robomme_two_triggers.py']}}
    write_json(run / 'launch_config.json', manifest)
    train = run / 'train'
    threshold = args.min_free_mib
    attempt = 0
    lock_path = ROOT / '.cache/gpu_locks/gpu_4.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        last_notice = 0
        status('waiting_for_gpu', minimum_free_mib=threshold)
        while True:
            try:
                query = subprocess.check_output(['nvidia-smi', '-i', '4', '--query-gpu=memory.free,memory.total,uuid',
                                                 '--format=csv,noheader,nounits'], text=True, timeout=20)
                available, total, uuid = [value.strip() for value in query.strip().split(',')]
                available, total = int(available), int(total)
                if available >= threshold:
                    gpu_lock = lock_path.open('w')
                    try:
                        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        # Recheck after taking the project advisory lock.
                        fresh = int(subprocess.check_output(['nvidia-smi', '-i', '4', '--query-gpu=memory.free',
                                                            '--format=csv,noheader,nounits'], text=True, timeout=20).strip())
                        if fresh >= threshold:
                            break
                    except BlockingIOError:
                        pass
                    gpu_lock.close()
                if time.monotonic() - last_notice >= 60:
                    status('waiting_for_gpu', free_mib=available, minimum_free_mib=threshold, gpu_uuid=uuid)
                    last_notice = time.monotonic()
            except (subprocess.SubprocessError, ValueError) as error:
                status('gpu_query_retry', error=str(error))
            time.sleep(args.poll_seconds)
        attempt += 1
        log = run / 'logs' / f'train_attempt_{attempt:03d}.log'
        while log.exists():
            attempt += 1
            log = run / 'logs' / f'train_attempt_{attempt:03d}.log'
        checkpoint = latest_checkpoint(train)
        command = [sys.executable, '-u', str(ROOT / 'scripts/train_robomme_two_triggers.py'),
                   '--dataset', str(args.dataset.resolve()), '--model', model, '--revision', REVISION,
                   '--output', str(train), '--device', 'cuda:0', '--dtype', 'bfloat16', '--recovery-interval', '250']
        if checkpoint:
            command += ['--resume', str(checkpoint)]
        elif train.exists():
            # Only an initialization failure is allowed to restart without a
            # checkpoint. Preserve the attempt's directory for inspection.
            if (train / 'train_metrics.jsonl').exists() and (train / 'train_metrics.jsonl').stat().st_size:
                raise RuntimeError('Training progressed but no recovery checkpoint exists')
            train.rename(run / f'initialization_failure_{attempt:03d}')
        status('training', attempt=attempt, log=str(log), resume=str(checkpoint) if checkpoint else None,
               free_mib=fresh, minimum_free_mib=threshold)
        # UUID selection makes physical GPU 4 unambiguous even if CUDA's index
        # enumeration differs from nvidia-smi on this host.
        env['CUDA_VISIBLE_DEVICES'] = uuid
        (run / 'logs/train.log').unlink(missing_ok=True)
        (run / 'logs/train.log').symlink_to(log.name)
        try:
            with log.open('w', buffering=1) as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        finally:
            gpu_lock.close()
        if result.returncode == 0:
            status('complete', attempt=attempt, summary=str(train / 'summary.json'))
            return
        if not is_oom(log):
            status('failed', attempt=attempt, exit_code=result.returncode, log=str(log))
            raise SystemExit(result.returncode if result.returncode > 0 else 1)
        threshold = min(threshold + 4096, total - 2048)
        status('recovering_from_oom', attempt=attempt, exit_code=result.returncode,
               next_minimum_free_mib=threshold, checkpoint=str(latest_checkpoint(train)))
        time.sleep(15)


if __name__ == '__main__':
    main()

"""Check the selected GPU after CPU loading, immediately before model transfer."""
from contextlib import contextmanager
import datetime
import os
from pathlib import Path
import time
from .common import write_json


def wait_before_transfer(device, *, query=None, sleep=time.sleep, clock=time.monotonic,
                         minimum_mib=None, log_directory=None, stable_samples=2):
    import torch
    device = torch.device(device)
    if device.type != 'cuda':
        return None
    minimum = int(minimum_mib if minimum_mib is not None else os.environ.get('MIN_FREE_VRAM_MB', '28672'))
    if minimum <= 0 or stable_samples < 1:
        raise ValueError('Positive VRAM threshold and stability sample count required.')
    directory = log_directory or os.environ.get('FINE_MIXING_PHASE_DIR')
    query = query or (lambda: torch.cuda.mem_get_info(device)[0] / 2**20)
    start, consecutive, last_print = clock(), 0, float('-inf')
    while True:
        # Query errors fail closed: never transfer without a successful check.
        free = float(query())
        consecutive = consecutive + 1 if free >= minimum else 0
        ready = consecutive >= stable_samples
        event = {'status': 'ready' if ready else 'waiting_gpu_before_transfer',
                 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 'logical_device': str(device), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                 'free_mib': free, 'minimum_free_mib': minimum,
                 'consecutive_sufficient_samples': consecutive, 'required_stable_samples': stable_samples,
                 'wait_seconds': clock() - start}
        if directory:
            directory = Path(directory)
            write_json(directory / 'gpu_transfer_check.json', event)
            with (directory / 'gpu_transfer_checks.jsonl').open('a') as stream:
                import json
                stream.write(json.dumps(event) + '\n')
        if ready:
            print(f'GPU transfer permitted: free={free:.0f} MiB, required={minimum} MiB, waited={event["wait_seconds"]:.1f}s', flush=True)
            return event
        if clock() - last_print >= 60:
            print(f'Waiting before GPU transfer: free={free:.0f} MiB, required={minimum} MiB; polling every 3s indefinitely', flush=True)
            last_print = clock()
        sleep(3)


@contextmanager
def guarded_model_transfer(model_class):
    """Wrap only the isolated policy class, leaving the pinned builder intact."""
    inherited = 'to' not in model_class.__dict__
    original = model_class.to

    def guarded(self, device, *args, **kwargs):
        wait_before_transfer(device)
        return original(self, device, *args, **kwargs)

    model_class.to = guarded
    try:
        yield
    finally:
        if inherited:
            delattr(model_class, 'to')
        else:
            model_class.to = original

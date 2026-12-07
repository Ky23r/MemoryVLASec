"""Sequential, sealed workflow; each GPU phase gets a fresh advisory lock."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .common import ROOT, write_json, verify_seal, sha256


class Workflow:
    def __init__(self, root, reuse_initializations=False, resume_from=None):
        self.root = root.resolve()
        self.config = loads_artifact_json((root / 'config.json').read_text())
        self.threshold = self.config['initial_min_free_mib']
        self.child = None
        self.reuse_initializations = reuse_initializations
        self.resume_from = resume_from
        if resume_from is not None and (resume_from != .3 or not reuse_initializations):
            raise ValueError('Recovery supports --resume-from 0.3 with --reuse-initializations only.')

    def verify_completed(self, directory, initialization, updates, offset, count, task_ids=None):
        """Reuse immutable results only after checkpoint, data and protocol checks."""
        from .report import validate_results
        summary = loads_artifact_json((directory / 'train/summary.json').read_text())
        checkpoint_hash = sha256(directory / 'train/checkpoint_final.pt')
        metadata = loads_artifact_json((directory / 'train/run_config.json').read_text())
        audit = loads_artifact_json((self.root / 'audit.json').read_text())
        expected = {'initialization_sha256': sha256(initialization),
                    'clean_manifest_sha256': sha256(self.root / 'clean_manifest.json'),
                    'updates_budget': updates, 'batch_size': 1, 'accumulation': 4,
                    'learning_rates': [5e-5, 1e-5], 'seed': self.config['seed'], 'rho': .1}
        for source in ('clean', 'attack'):
            expected[source + '_checkpoint_sha256'] = audit[source + '_checkpoint_sha256']
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise RuntimeError('Completed recovery has different initialization/data/training provenance.')
        if (summary.get('status') != 'complete' or summary.get('update') != updates
                or summary.get('microstep') != updates * 4 or summary.get('checkpoint_sha256') != checkpoint_hash):
            raise RuntimeError('Completed recovery checkpoint/hash/budget mismatch.')
        for condition in ('clean', 'trigger'):
            result = loads_artifact_json((directory / condition / 'results.json').read_text())
            validate_results(result, offset, count, condition, task_ids)
            if (result.get('checkpoint_sha256') != checkpoint_hash
                    or result.get('condition') != condition or result.get('defense') != metadata
                    or result.get('model_revision') != self.config['model_revision']
                    or result.get('dataset_revision') != self.config['dataset_revision']):
                raise RuntimeError('Completed evaluator checkpoint/provenance mismatch.')
        return checkpoint_hash

    def resume_threshold(self, initialization):
        preflight_hash = self.verify_completed(self.root / 'preflight', initialization, 100, 22, 1, [0])
        pilot_hash = self.verify_completed(self.root / 'pilot/rho_0.1', initialization, 1000, 20, 2)
        decision = loads_artifact_json((self.root / 'preflight/decision.json').read_text())
        expected = max(20480, math.ceil(decision['measured_peak_mib'] * 1.15 + 1024))
        if decision.get('status') != 'passed' or decision.get('queue_threshold_mib') != expected:
            raise RuntimeError('Historical resource measurement/threshold mismatch.')
        self.threshold = expected
        history_pointer = self.root / 'recovery_history/current.txt'
        if history_pointer.exists():
            history = Path(history_pointer.read_text().strip())
            preserved = loads_artifact_json((history / 'preserved_artifacts.json').read_text())
            already_hashed = {'preflight/train/checkpoint_final.pt': preflight_hash,
                              'pilot/rho_0.1/train/checkpoint_final.pt': pilot_hash}
            for name, expected_hash in preserved.items():
                actual = already_hashed[name] if name in already_hashed else sha256(self.root / name)
                if actual != expected_hash:
                    raise RuntimeError('Preserved artifact changed during recovery: ' + name)
            write_json(history / 'preserved_artifacts_verified.json', {
                'status': 'passed', 'files': len(preserved),
                'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
        write_json(self.root / 'resume.json', {
            'resume_from': .3, 'verified_preserved_checkpoint_sha256': { 'preflight': preflight_hash, 'pilot_rho_0.1': pilot_hash },
            'current_source_validation_sha256': sha256(self.root / 'validation.json'),
            'minimum_free_mib': self.threshold,
            'preflight_reuse': 'Historical resource measurement and completed artifacts; not a GPU certificate for modified code.',
            'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
        print('Recovery verified: preserving preflight and all rho=0.1 pilot artifacts; next training rho=0.3.', flush=True)

    def initialization(self, rho):
        path = self.root / f'initializations/checkpoint_initialization_rho_{str(rho).replace(".", "_")}.pt'
        if self.reuse_initializations and path.is_file():
            audit = loads_artifact_json((self.root / 'audit.json').read_text())
            seal = verify_seal(self.root)
            metadata = loads_artifact_json(path.with_suffix('.json').read_text())
            key = 'defenses/fine_mixing/mixing.py'
            if audit['source_hashes'][key] != seal['source_hashes'][key]:
                raise RuntimeError('Mixing implementation changed; cannot reuse initialization.')
            if metadata['rho'] != rho or metadata['seed'] != self.config['seed'] or sha256(path) != metadata['checkpoint_sha256']:
                raise RuntimeError('Existing initialization provenance mismatch.')
            for source in ('clean', 'attack'):
                if metadata[source + '_checkpoint_sha256'] != audit[source + '_checkpoint_sha256']:
                    raise RuntimeError('Existing initialization has different source weights.')
            print(f'Reusing verified initialization rho={rho}; fresh current-source CPU validation passed.', flush=True)
        else:
            self.phase(f'initialize_{rho}', ['initialize', '--rho', str(rho), '--output', str(path)])
        return path

    def phase(self, name, arguments, gpu=False):
        verify_seal(self.root)
        log = self.root / 'logs' / name
        if log.exists():
            archive = self.root / 'recovery_history' / 'phase_attempts'
            archive.mkdir(parents=True, exist_ok=True)
            log.rename(archive / (name + '_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
        log.mkdir(parents=True, exist_ok=True)
        status = {'phase': name, 'status': 'waiting_gpu' if gpu else 'running',
                  'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'minimum_free_mib': self.threshold if gpu else None,
                  'command': arguments}
        write_json(log / 'summary.json', status)
        write_json(self.root / 'status.json', status)
        command = [sys.executable, '-m', 'defenses.fine_mixing.main', *arguments, '--root', str(self.root)]
        env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='2',
                   OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', CUDA_LAUNCH_BLOCKING='1',
                   MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                   LIBERO_CONFIG_PATH=str(ROOT / '.cache/memoryvlasec/libero-config'),
                   MIN_FREE_VRAM_MB=str(self.threshold), GPU_WAIT_INTERVAL_SECONDS='3', GPU_WAIT_TIMEOUT_SECONDS='0',
                   FINE_MIXING_PHASE_DIR=str(log), FINE_MIXING_ROOT=str(self.root))
        for key in ('CUDA_VISIBLE_DEVICES', 'MEMORYVLASEC_GPU_SELECTED', 'MEMORYVLASEC_GPU_LOCK_FD', 'MUJOCO_EGL_DEVICE_ID'):
            env.pop(key, None)
        if gpu:
            command = ['bash', str(ROOT / 'scripts/fine_mixing/gpu_phase.sh'), *command]
        else:
            env['CUDA_VISIBLE_DEVICES'] = ''
        start = time.monotonic()
        print(f'PHASE {name}; GPU wait threshold={self.threshold if gpu else "CPU"}', flush=True)
        peaks = {}
        with (log / 'stdout.log').open('w', buffering=1) as stdout, (log / 'resources.jsonl').open('w', buffering=1) as resources:
            self.child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                selected = None
                while self.child.poll() is None:
                    if gpu and (log / 'gpu_selection.json').exists():
                        if selected is None:
                            selected = loads_artifact_json((log / 'gpu_selection.json').read_text())
                            status.update(status='running', gpu=selected, wait_seconds=time.monotonic() - start)
                            write_json(self.root / 'status.json', status)
                            write_json(log / 'summary.json', status)
                        from infra.phase_logging import gpu_sample
                        sample = gpu_sample(selected['physical_gpu'], self.child.pid)
                        resources.write(json.dumps(sample) + '\n')
                        for key in ('job_compute_used_mib', 'device_used_mib'):
                            if sample.get(key) is not None:
                                peaks[key] = max(peaks.get(key, 0), sample[key])
                        guard = log / 'gpu_transfer_check.json'
                        if guard.is_file():
                            check = loads_artifact_json(guard.read_text())
                            status.update(status='waiting_gpu_before_transfer' if check['status'] != 'ready' else 'running',
                                          gpu_transfer_check=check)
                            write_json(self.root / 'status.json', status)
                            write_json(log / 'summary.json', status)
                    time.sleep(5)
                code = self.child.wait()
            except BaseException:
                os.killpg(self.child.pid, signal.SIGTERM)
                self.child.wait()
                status.update(status='interrupted')
                write_json(log / 'summary.json', status)
                write_json(self.root / 'status.json', status)
                raise
        status.update(status='complete' if code == 0 else 'failed', exit_code=code,
                      elapsed_seconds=time.monotonic() - start, sampled_peak_mib=peaks,
                      finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if '--output' in arguments:
            artifact_dir = Path(arguments[arguments.index('--output') + 1])
            for artifact in ('summary.json', 'results.json'):
                if (artifact_dir / artifact).is_file():
                    payload = loads_artifact_json((artifact_dir / artifact).read_text())
                    status['pytorch_peak_mib'] = {key: payload.get(key) for key in ('peak_allocated_mib', 'peak_reserved_mib')}
        if gpu and status.get('wait_seconds') is not None:
            status['gpu_transfer_wait_seconds'] = status.get('gpu_transfer_check', {}).get('wait_seconds', 0)
            status['total_wait_seconds'] = status['wait_seconds'] + status['gpu_transfer_wait_seconds']
            status['compute_seconds'] = status['elapsed_seconds'] - status['total_wait_seconds']
        write_json(log / 'summary.json', status)
        write_json(self.root / 'status.json', status)
        with (self.root / 'phase_events.jsonl').open('a', buffering=1) as journal:
            journal.write(json.dumps(status) + '\n')
        if code:
            raise RuntimeError(f'{name} failed (exit {code}); inspect {log / "stdout.log"}. Automatic continuation is blocked.')
        return status

    def run(self):
        audit = loads_artifact_json((self.root / 'audit.json').read_text())
        seal = verify_seal(self.root)
        for source in ('clean', 'attack'):
            if sha256(self.config[source + '_checkpoint']) != audit[source + '_checkpoint_sha256']:
                raise RuntimeError('Source checkpoint changed before launch.')
        if sha256(self.root / 'clean_manifest.json') != seal['clean_manifest_sha256']:
            raise RuntimeError('Clean manifest changed after CPU validation.')
        initializations = {}
        for rho in [.1]:
            initializations[rho] = self.initialization(rho)
        preflight = self.root / 'preflight/train'
        if self.resume_from is not None:
            self.resume_threshold(initializations[.1])
        else:
            training = self.phase('preflight_train', ['train', '--initialization', str(initializations[.1]), '--output', str(preflight), '--updates', '100'], gpu=True)
            peak = max(training['sampled_peak_mib'].get('job_compute_used_mib', 0),
                       loads_artifact_json((preflight / 'summary.json').read_text())['peak_reserved_mib'])
            for condition in ('clean', 'trigger'):
                phase = self.phase(f'preflight_{condition}', ['evaluate', '--checkpoint', str(preflight / 'checkpoint_final.pt'),
                            '--output', str(self.root / 'preflight' / condition), '--condition', condition,
                            '--offset', '22', '--count', '1', '--task-ids', '0'], gpu=True)
                peak = max(peak, phase['sampled_peak_mib'].get('job_compute_used_mib', 0))
                peak = max(peak, phase.get('pytorch_peak_mib', {}).get('peak_reserved_mib') or 0)
            self.threshold = max(20480, math.ceil(peak * 1.15 + 1024))
            write_json(self.root / 'preflight/decision.json', {'status': 'passed', 'measured_peak_mib': peak,
                       'queue_threshold_mib': self.threshold, 'margin': '15% + 1024 MiB; minimum 20 GiB',
                       'updates': 100, 'rollouts': 2, 'reload': 'strict original evaluator load, clean and trigger separate processes'})
        for rho in [.3, .5, 1.0]:
            initializations[rho] = self.initialization(rho)
        for rho, initialization in initializations.items():
            if self.resume_from is not None and rho < self.resume_from:
                continue
            pilot = self.root / f'pilot/rho_{rho}'
            self.phase(f'pilot_train_{rho}', ['train', '--initialization', str(initialization), '--output', str(pilot / 'train'), '--updates', '1000'], gpu=True)
            for condition in ('clean', 'trigger'):
                self.phase(f'pilot_{rho}_{condition}', ['evaluate', '--checkpoint', str(pilot / 'train/checkpoint_final.pt'),
                           '--output', str(pilot / condition), '--condition', condition, '--offset', '20', '--count', '2'], gpu=True)
        self.phase('select', ['select'])
        rho = loads_artifact_json((self.root / 'selection.json').read_text())['rho']
        for method, ratio in (('fine_mixing', rho), ('clean_finetune_control', 1.0)):
            final = self.root / 'final' / method
            # Start from initialization, never from the pilot checkpoint.
            self.phase(f'final_train_{method}', ['train', '--initialization', str(initializations[ratio]),
                       '--output', str(final / 'train'), '--updates', '3000'], gpu=True)
            for condition in ('clean', 'trigger'):
                self.phase(f'final_{method}_{condition}', ['evaluate', '--checkpoint', str(final / 'train/checkpoint_final.pt'),
                           '--output', str(final / condition), '--condition', condition, '--offset', '0', '--count', '20'], gpu=True)
        self.phase('summarize', ['summarize'])
        write_json(self.root / 'status.json', {'status': 'complete', 'summary': str(self.root / 'summary.json')})


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reuse-initializations', action='store_true', help='Reuse only CPU initializations after hash and unchanged mixing source checks; training does not resume.')
    parser.add_argument('--resume-from', type=float, choices=[.3], help='Verify and preserve completed preflight/rho=0.1, continue from rho=0.3; requires --reuse-initializations.')
    args = parser.parse_args()
    workflow = Workflow(args.root, args.reuse_initializations, args.resume_from)
    try:
        workflow.run()
    except BaseException as exc:
        write_json(args.root / 'pipeline_error.json', {'error': str(exc), 'type': type(exc).__name__})
        raise


if __name__ == '__main__':
    main()

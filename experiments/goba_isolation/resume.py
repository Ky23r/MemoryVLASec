"""Resume from completed trace, with frozen imports and fresh isolation checks."""
import argparse
import fcntl
from pathlib import Path
import signal

from experiments.goba_isolation.runtime import checksum, import_proof, verify_capsule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    capsule = Path(__file__).resolve().parents[2]
    # Import the archived algorithm only from this capsule, never the live repo.
    from attacks.goba.common import read_json, write_json, timestamp
    from experiments.goba_level3.queue import run_phase
    from experiments.goba_level3.common import verify
    proof = import_proof(capsule)
    tests = read_json(root/'isolation_tests_receipt.json')
    if (tests.get('status') != 'passed' or tests.get('capsule_manifest_sha256') != checksum(capsule/'capsule.json')
            or tests.get('junit_sha256') != checksum(root/'isolation_tests.xml')):
        raise RuntimeError('Fresh capsule tests missing or mismatched')
    if read_json(root/'trace/results.json')['status'] != 'complete':
        raise RuntimeError('A complete historical trace is required')
    if read_json(root/'teacher_diagnostics.json')['status'] != 'complete':
        raise RuntimeError('Teacher sensor controls are incomplete')
    def stop(*_): raise KeyboardInterrupt('Isolated analysis stopped')
    for sig in (signal.SIGHUP, signal.SIGTERM): signal.signal(sig, stop)
    with (root/'queue.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(root/'isolation_import_proof.json', proof)
        def phase(name, gpu=False):
            verify_capsule(capsule)
            run_phase(root, name, gpu)
        # Existing trace/CPU work remains intact; no need to replay it again.
        phase('choose')
        phase('chunk4', True)
        phase('choose')
        if read_json(root/'candidate.json')['status'] != 'candidate':
            phase('chunk1', True)
            phase('choose')
        if read_json(root/'candidate.json')['status'] == 'candidate':
            phase('validation', True)
        phase('report')
        verify(root)
        write_json(root/'status.json', dict(status='complete', last_phase='report',
            finished_at_utc=timestamp(), frozen_runtime=str(capsule), original_full_run_unchanged=True,
            candidate=read_json(root/'candidate.json')))


if __name__ == '__main__':
    main()

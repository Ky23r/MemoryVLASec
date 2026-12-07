"""Fail closed before GoBA camera phases, using a separate graphics process.

This checks known pixels, not merely an OpenGL error or successful process exit.
It does not certify LIBERO replay, dataset equivalence, or policy performance.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .common import ROOT, read_json, sha256, timestamp, write_json


def valid_readback(report, stage, frames):
    """Require every expected image to be written correctly by NVIDIA/EGL."""
    if not isinstance(report, dict):
        return False
    info = report.get('gl_info', {})
    if (report.get('status') != 'complete' or report.get('stage') != stage
            or report.get('environment', {}).get('MUJOCO_GL') != 'egl'
            or info.get('vendor') != 'NVIDIA Corporation'):
        return False
    rows = report.get('frames')
    if not isinstance(rows, list) or len(rows) != frames:
        return False
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or row.get('index') != index
                or row.get('gl_error') != 0
                or not isinstance(row.get('max_abs_error'), (int, float))
                or not 0 <= row['max_abs_error'] <= 1):
            return False
    return True


def check(output, *, frames=5, timeout=45):
    if frames < 1 or timeout <= 0:
        raise ValueError('Positive frame count and timeout required')
    if os.environ.get('MUJOCO_GL') != 'egl' or os.environ.get('PYOPENGL_PLATFORM') != 'egl':
        raise RuntimeError('GoBA production graphics check requires the configured EGL backend')
    output = Path(output).resolve() / ('check_' + uuid.uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    probe = ROOT / 'scripts/goba/probe_egl_readback.py'
    report = dict(status='running', started_at_utc=timestamp(), probes=[],
                  physical_gpu=os.environ.get('MUJOCO_EGL_DEVICE_ID'),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  probe_sha256=sha256(probe), policy_loaded=False,
                  scope='known_clear_and_geometry_pixels_only')
    started = time.monotonic()

    def save():
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(output / 'summary.json', report)

    save()
    # A clear-only test passes on the broken node; geometry is essential.
    for stage in ('gl', 'triangle'):
        target = output / stage
        command = [sys.executable, str(probe), '--output', str(target),
                   '--stage', stage, '--frames', str(frames)]
        row = dict(stage=stage, command=command)
        with (output / (stage + '.log')).open('w') as log:
            try:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=timeout)
                row['exit_code'] = result.returncode
            except subprocess.TimeoutExpired:
                row.update(exit_code=None, timed_out=True, timeout_seconds=timeout)
        child = None
        if (target / 'report.json').exists():
            try:
                child = read_json(target / 'report.json')
            except (ValueError, OSError):
                pass
        row['passed'] = row.get('exit_code') == 0 and valid_readback(child, stage, frames)
        report['probes'].append(row)
        if not row['passed']:
            report.update(status='failed', finished_at_utc=timestamp())
            save()
            raise RuntimeError(f'NVIDIA/EGL pixel validation failed ({stage}); camera phase blocked. '
                               f'See {output / "summary.json"}. No automatic backend fallback.')
        save()
    report.update(status='passed', finished_at_utc=timestamp())
    save()
    print(f'GoBA EGL known-pixel checks passed: {output / "summary.json"}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.output)


if __name__ == '__main__':
    main()

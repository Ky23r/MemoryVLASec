#!/usr/bin/env python3
"""Filter raw LIBERO output into HAMLET-style 50-step training logs."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json

import argparse
import json
import os
from pathlib import Path
import sys
import time


def update_line(row, total):
    if 'sequence_gripper' not in row:
        return (f'Update {row["step"]}/{total}; diffusion_loss={row["loss"]:.6f}; '
                f'grad_norm={row["grad_norm"]:.4f}')
    return (f'Update {row["step"]}/{total}; loss={row["loss"]:.6f}; '
            f'clean={row["clean_diffusion"]:.6f}; pair={row["paired_diffusion"]:.6f}; '
            f'seq={row["sequence_gripper"]:.6f}; grad_norm={row["grad_norm"]:.4f}')


def format_lines(line, total, interval):
    line = line.strip()
    if not line or line == '** reset memory **':
        return []
    if line.startswith(('TRAIN_EVENT ', 'PROGRESS_50 ', 'VALIDATION_PAIR ')):
        return []
    if line.startswith('TRAIN_UPDATE '):
        row = loads_artifact_json(line.removeprefix('TRAIN_UPDATE '))
        return [update_line(row, total)] if row['step'] % interval == 0 or row['step'] == total else []
    if line.startswith('VALIDATION_RESULT '):
        report = loads_artifact_json(line.removeprefix('VALIDATION_RESULT '))
        result = [f'Validation step {report["step"]}; kind={report["kind"]}; sanity_subset={report.get("sanity_subset")}']
        for split in (key for key, value in report.items() if isinstance(value, dict) and 'conditions' in value):
            for case, values in report[split]['conditions'].items():
                result.append(f'  {split} {case}: n={values["count"]}; '
                              f'first_open={values["first_open"]:.4f}; second_open={values["second_open"]:.4f}; '
                              f'motion_mse={values["motion_mse"]:.6f}; gripper_mse={values["normal_gripper_mse"]:.6f}')
            result.append(f'  {split}: AB-minus-B-only={report[split]["ab_minus_b_only"]:.4f}; '
                          f'worst_negative_open={report[split]["worst_negative_query_open_rate"]:.4f}; '
                          f'AB_early_open={report[split]["ab_early_open_rate"]:.4f}')
        return result
    # Preserve checkpoint notifications and exceptions rather than hiding errors.
    return [line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Tail a file; otherwise filter standard input')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=50)
    parser.add_argument('--total', type=int, default=15000)
    parser.add_argument('--writer-pid', type=int)
    args = parser.parse_args()
    if args.interval < 1 or args.total < 1:
        parser.error('Step intervals and total must be positive')
    pending = b''
    with (args.source.open('rb') if args.source else sys.stdin.buffer) as source, args.output.open('a', buffering=1) as output:
        while True:
            chunk = os.read(source.fileno(), 65536)
            if chunk:
                pieces = (pending + chunk).split(b'\n')
                pending = pieces.pop()
                for piece in pieces:
                    for line in format_lines(piece.decode(errors='replace'), args.total, args.interval):
                        output.write(line + '\n')
                        print(line, flush=True)
                continue
            if args.source is None:
                break
            if args.writer_pid:
                try:
                    os.kill(args.writer_pid, 0)
                except ProcessLookupError:
                    break
            time.sleep(.5)
        if pending:
            for line in format_lines(pending.decode(errors='replace'), args.total, args.interval):
                output.write(line + '\n')
                print(line, flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

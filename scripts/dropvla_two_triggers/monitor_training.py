#!/usr/bin/env python3
"""HAMLET-style live LIBERO bars, with loss summaries every 50 steps."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

from tqdm import tqdm
from log_training import update_line


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def progress(rows, total, interval):
    latest = rows[-1]
    window = rows[-interval:]
    keys = ('loss', 'clean_diffusion', 'paired_diffusion', 'sequence_gripper') if 'sequence_gripper' in latest else ('loss',)
    means = {key: sum(row[key] for row in window) / len(window) for key in keys}
    step = latest['step']
    elapsed = latest['elapsed_seconds']
    if len(rows) > 1:
        seconds_per_step = (elapsed - rows[0]['elapsed_seconds']) / (step - rows[0]['step'])
    else:
        seconds_per_step = elapsed / max(1, step)
    eta = seconds_per_step * max(0, total - step)
    line = update_line(latest, total)
    return line, {'step': step, 'total_steps': total, 'window_steps': len(window),
                  'mean_losses': means, 'last_loss': latest['loss'],
                  'refresh_interval_steps': interval, 'estimated_remaining_seconds': eta}


def read_available(stream, rows):
    """Leave an incomplete final JSON line for the next poll."""
    new = []
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line or not line.endswith('\n'):
            stream.seek(position)
            break
        row = loads_artifact_json(line)
        if rows and row['step'] <= rows[-1]['step']:
            raise ValueError('Training metrics must have increasing optimizer steps')
        rows.append(row)
        new.append(row)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--interval-steps', type=int, default=50, help='Summary/log interval; the bar stays live')
    parser.add_argument('--poll-seconds', type=float, default=2.)
    parser.add_argument('--once', action='store_true', help='Print current losses without appending to train.log')
    args = parser.parse_args()
    if args.interval_steps < 1 or args.poll_seconds <= 0:
        parser.error('Refresh intervals must be positive')
    run = args.run_root.resolve()
    config = loads_artifact_json((run / 'run_config.json').read_text())['config']
    total = config['max_steps']
    lock = None
    if not args.once:
        lock = (run / 'progress.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A progress monitor is already running for this experiment')
        print(f'DropVLA / LIBERO | GPU 4 | {run}', flush=True)
        print(f'Live training progress; summaries every {args.interval_steps} steps.\n', flush=True)
    rows = []
    bar = components = None

    def show_summary():
        line, state = progress(rows, total, args.interval_steps)
        if bar is None:
            print(line, flush=True)
        else:
            bar.write(line)
        if not args.once:
            # train.log has one dedicated writer: log_training.py.
            temporary = run / 'progress.json.tmp'
            temporary.write_text(json.dumps(state, indent=2) + '\n')
            temporary.replace(run / 'progress.json')

    def refresh(elapsed):
        latest = rows[-1]
        _, state = progress(rows, total, args.interval_steps)
        rates = '/'.join(f'{rate:.2e}' for rate in latest['learning_rates'])
        # The two fixed terminal lines use the same tqdm layout as HAMLET.
        # No training process, optimizer state, or CUDA context is modified.
        bar.n = latest['step']
        bar.set_postfix_str(
            f'loss={latest["loss"]:.6f} lr={rates} '
            f'elapsed={duration(elapsed)} ETA={duration(state["estimated_remaining_seconds"])} '
            f'GPU={latest["allocated_mib"] / 1024:.2f}GiB '
            f'peak={latest["peak_allocated_mib"] / 1024:.2f}GiB', refresh=False)
        detail = (f'Losses: clean={latest["clean_diffusion"]:.6f} '
                  f'pair={latest["paired_diffusion"]:.6f} seq={latest["sequence_gripper"]:.6f} '
                  if 'sequence_gripper' in latest else f'Default diffusion loss={latest["loss"]:.6f} ')
        components.set_description_str(
            detail +
            f'| mean{state["window_steps"]}={state["mean_losses"]["loss"]:.6f} '
            f'grad={latest["grad_norm"]:.4f}', refresh=False)
        bar.refresh()
        components.refresh()

    with (run / 'train_metrics.jsonl').open() as stream:
        read_available(stream, rows)
        if args.once:
            if rows:
                show_summary()
            else:
                print('Waiting for the first completed optimizer step.', flush=True)
            return
        with tqdm(total=total, desc='Training', file=sys.stdout, disable=False,
                  mininterval=1., dynamic_ncols=True, position=0,
                  bar_format='{desc}: {percentage:5.2f}%|{bar:16}| {n_fmt}/{total_fmt} {postfix}') as live_bar, \
             tqdm(total=0, file=sys.stdout, disable=False, dynamic_ncols=True,
                  position=1, bar_format='{desc}') as loss_line:
            bar, components = live_bar, loss_line
            received = time.monotonic()
            if rows:
                show_summary()
                refresh(rows[-1]['elapsed_seconds'])
            while not rows or rows[-1]['step'] < total:
                time.sleep(args.poll_seconds)
                previous = len(rows)
                new = read_available(stream, rows)
                if new:
                    received = time.monotonic()
                for offset, row in enumerate(new, start=1):
                    if row['step'] % args.interval_steps == 0 or row['step'] == total:
                        end = previous + offset
                        future = rows[end:]
                        del rows[end:]
                        show_summary()
                        rows.extend(future)
                if rows:
                    refresh(rows[-1]['elapsed_seconds'] + time.monotonic() - received)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

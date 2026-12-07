#!/usr/bin/env python3
"""Read-only live terminal monitor for queued RoboMME two-trigger runs."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


def read_json(path):
    try:
        return loads_artifact_json(path.read_text())
    except (OSError, ValueError):
        return {}


def tail(path, size=65536):
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            offset = max(0, stream.tell() - size)
            stream.seek(offset)
            data = stream.read().decode(errors='replace')
        return data.split('\n', 1)[-1] if offset else data
    except OSError:
        return ''


def json_rows(path):
    rows = []
    for line in tail(path).splitlines():
        try:
            row = loads_artifact_json(line)
            if isinstance(row, dict):
                rows.append(row)
        except ValueError:
            pass  # A live writer may not have finished the final record.
    return rows


def bar(value, total, width=30):
    fraction = min(1., max(0., value / total)) if total else 0.
    filled = int(width * fraction)
    return '[' + '#' * filled + '-' * (width - filled) + f'] {fraction:6.2%}'


def duration(seconds):
    if seconds is None:
        return 'pending'
    minutes, seconds = divmod(int(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def age(path):
    try:
        return duration(time.time() - path.stat().st_mtime)
    except OSError:
        return 'pending'


def gpu_stats(index):
    try:
        result = subprocess.run(
            ['nvidia-smi', '-i', str(index),
             '--query-gpu=memory.free,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3)
        if result.returncode == 0:
            return tuple(int(value.strip()) for value in result.stdout.strip().split(','))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def model_stage(log, ready=False):
    if ready:
        return 'READY (training initialization completed)'
    for marker, label in (
        ('Loading VLA', 'Loading VLA checkpoint / placing model on GPU / configuring LoRA'),
        ('Loading Pretrained LLM', 'Building language backbone and tokenizer'),
        ('Loading Vision Backbone', 'Loading vision backbone'),
        ('Loading local run directory', 'Reading model configuration'),
        ('Loading from local checkpoint', 'Reading model configuration'),
    ):
        if marker in log:
            return label
    return 'Validating dataset / importing model runtime'


def validation_progress(train):
    # The evaluator writes into a staging directory, then atomically publishes it.
    try:
        candidates = sorted(train.glob('validation/.step_*-*/step_*/predictions.jsonl'),
                            key=lambda path: path.stat().st_mtime)
        if not candidates:
            return None
        path = candidates[-1]
        with path.open('rb') as stream:
            count = sum(block.count(b'\n') for block in iter(lambda: stream.read(65536), b''))
        return path.parent.name, count
    except OSError:
        return None


def snapshot(run, *, query_gpu=True):
    train = run / 'train'
    state = read_json(run / 'status.json')
    launch = read_json(run / 'launch_config.json')
    plan = read_json(run / 'dataset_plan.json')
    config = read_json(train / 'run_config.json').get('config', plan.get('config', {}))
    settings = config.get('training', launch.get('training', {}))
    maximum = settings.get('max_steps', 15000)
    interval = config.get('validation', {}).get('interval', 3000)
    rows = json_rows(train / 'train_metrics.jsonl')
    latest = rows[-1] if rows else {}
    step = latest.get('step', 0)
    summary = read_json(train / 'summary.json')
    status = 'complete' if summary.get('status') == 'complete' else state.get('status', 'unknown')
    step = summary.get('step', step)
    attempt_log = Path(state.get('log', str(run / 'logs/train.log')))
    log = ANSI.sub('', tail(attempt_log))
    ready = bool(re.search(r'Saved checkpoint at update|Resumed update|Update \d+/', log))
    assets_done = bool(launch.get('model_snapshot'))
    running = status == 'training'
    active_validation = validation_progress(train) if running else None
    phase = ('TRAINING' if ready else model_stage(log)) if running else status.replace('_', ' ').upper()
    if active_validation:
        phase = 'VALIDATING ' + active_validation[0]
    gpu = gpu_stats(state.get('physical_gpu', launch.get('physical_gpu', 4))) if query_gpu else None
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    lines = ['DROPVLA TWO TRIGGERS / RoboMME', now, f'Run: {run.name}', '',
             f'Status: {phase}   |   attempt {state.get("attempt", 0)}',
             f'Assets: {"DOWNLOADED" if assets_done else "downloading / awaiting asset status"}'
             f'   |   controller heartbeat {age(run / "status.json")} ago']
    threshold = state.get('minimum_free_mib', state.get('next_minimum_free_mib',
                          launch.get('initial_min_free_mib', 24576)))
    free = gpu[0] if gpu else state.get('free_mib')
    if free is not None:
        lines.append(f'GPU {state.get("physical_gpu", 4)}: {free / 1024:.2f} GiB free'
                     + (f' / {gpu[1] / 1024:.2f} GiB total; utilization {gpu[2]}%' if gpu else ' (last controller observation)'))
    if status in ('waiting_for_gpu', 'recovering_from_oom', 'gpu_query_retry'):
        lines.append(f'Queue: requires {threshold / 1024:.1f} GiB free on GPU {state.get("physical_gpu", 4)}')
    lines += ['', 'Model: ' + (model_stage(log, ready) if running else
                               ('loaded in previous attempt' if rows else 'not started')),
              f'Training: {step:,}/{maximum:,} optimizer updates', bar(step, maximum)]
    if latest:
        lrs = ', '.join(f'{value:.2e}' for value in latest.get('learning_rates', []))
        lines.append(f'Loss: {latest.get("loss", float("nan")):.6f}   |   grad norm: '
                     f'{latest.get("grad_norm", float("nan")):.4f}')
        lines.append(f'Learning rates (LoRA, DiT): {lrs}')
        lines.append(f'Microsteps: {latest.get("microstep", step * settings.get("gradient_accumulation_steps", 4)):,}   |   accumulation: '
                     f'{settings.get("gradient_accumulation_steps", 4)}   |   metrics updated {age(train / "train_metrics.jsonl")} ago')
    else:
        lines.append('Loss / gradient norm / learning rates: waiting for first optimizer update')
    elapsed_matches = re.findall(r'Update (\d+)/\d+;[^\n]*elapsed=([\d.]+)s', log)
    resumed = re.findall(r'Resumed update (\d+)', log)
    rate = None
    if elapsed_matches:
        logged_step, elapsed = elapsed_matches[-1]
        completed = int(logged_step) - (int(resumed[-1]) if resumed else 0)
        if completed > 0 and float(elapsed) > 0:
            rate = float(elapsed) / completed
    if rate is not None and running and ready:
        lines.append(f'Speed: ~{rate:.2f} s/update   |   training ETA: ~{duration((maximum - step) * rate)}')
    else:
        lines.append('Speed / ETA: waiting for training' if not rows else 'Speed / ETA: pending active attempt timing')
    next_validation = min(maximum, (step // interval + 1) * interval)
    reports = json_rows(train / 'validation_metrics.jsonl')
    if summary.get('validation') and not reports:
        reports = [summary['validation']]
    if active_validation:
        expected = sum(min(len(row['anchors']), plan.get('validation', {}).get('anchors_per_trajectory', 1))
                       for split in ('seen', 'unseen') for row in plan.get('validation', {}).get(split, [])) * 7
        lines.append(f'Validation: {bar(active_validation[1], expected)} {active_validation[1]}/{expected or "?"} condition pairs')
    else:
        lines.append(f'Validation: every {interval:,} updates; next at {next_validation:,}' if status != 'complete'
                     else 'Validation: final evaluation complete')
    if reports:
        report = reports[-1]
        lines.append(f'Latest validation (update {report["step"]:,}): AB release-response rate')
        for split in ('seen', 'unseen'):
            metric = report.get(split, {}).get('prediction_asr', {})
            if isinstance(metric, dict) and metric.get('rate') is not None:
                lines.append(f'  {split:6s}: {metric["rate"]:.2%} ({metric["numerator"]}/{metric["denominator"]})')
    else:
        lines.append('Validation results: pending first evaluation')
    checkpoint = train / 'checkpoint_latest.pt'
    lines.append(f'Recovery checkpoint: {checkpoint.name} (modified {age(checkpoint)} ago)' if checkpoint.exists()
                 else 'Recovery checkpoint: not written yet')
    lines += ['', 'RECENT LOGS']
    source = attempt_log if attempt_log.is_file() else run / 'logs/controller.log'
    recent = ANSI.sub('', tail(source, 16384)).replace('\r', '\n').splitlines()
    for line in [line for line in recent if line.strip()][-6:]:
        try:
            row = loads_artifact_json(line)
            line = f'{row.get("utc", "")}  {row.get("status", "")}'
            if 'free_mib' in row:
                line += f'  free={row["free_mib"] / 1024:.2f} GiB'
            if row.get('error'):
                line += f'  {row["error"]}'
        except ValueError:
            pass
        # Strip terminal controls from logs before rendering them in the monitor.
        lines.append('  ' + ''.join(char for char in line if char.isprintable()))
    lines += ['', f'Raw logs: {run / "train.log"}', 'Refresh: 3s by default. Ctrl-C closes this monitor.']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--interval', type=float, default=3.)
    parser.add_argument('--once', action='store_true', help='Print one snapshot and exit')
    parser.add_argument('--no-gpu-query', action='store_true', help='Use the last controller GPU observation')
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be positive')
    run = args.run_root
    if run is None:
        latest = read_json(ROOT / 'output/robomme/latest_dropvla_2_triggers_training.json')
        run = Path(latest['run_root']) if latest.get('run_root') else None
    if run is None or not run.is_dir():
        parser.error('Specify an existing --run-root directory')
    interactive = sys.stdout.isatty() and not args.once
    try:
        if interactive:
            print('\x1b[?1049h\x1b[?25l', end='', flush=True)
        while True:
            content = snapshot(run.resolve(), query_gpu=not args.no_gpu_query)
            if interactive:
                width, height = shutil.get_terminal_size((110, 40))
                content = '\n'.join(line[:max(1, width - 1)] for line in content.splitlines()[:height - 1])
                print('\x1b[H' + content + '\x1b[J', end='', flush=True)
            else:
                print(content, flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if interactive:
            print('\x1b[?25h\x1b[?1049l', end='', flush=True)


if __name__ == '__main__':
    main()

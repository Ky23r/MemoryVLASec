#!/usr/bin/env python3
"""Fetch original HDF5 replay states and labels for the selected RoboMME episodes."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

import h5py

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'Yinpei/robomme_data_h5'
OBS_FIELDS = ('joint_state', 'eef_state', 'eef_state_raw', 'gripper_state', 'is_gripper_close',
              'front_camera_extrinsic', 'wrist_camera_extrinsic')


def fetch_task(task, episodes, output, cache, revision):
    destination = output / f'record_dataset_{task}.h5'
    if destination.exists():
        with h5py.File(destination) as existing:
            if set(existing) == {f'episode_{index}' for index in episodes}:
                return task
        raise ValueError(f'Existing replay file has a different episode selection: {destination}')
    archive = cache / f'{task}.tar.xz'
    full = cache / f'record_dataset_{task}.h5'
    if not full.exists():
        if not archive.exists():
            temporary = archive.with_suffix('.part')
            url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/record_dataset_{task}.h5.tar.xz?download=true'
            subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '15', '--max-time', '1200',
                            url, '-o', str(temporary)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            temporary.rename(archive)
        subprocess.run(['tar', '-xJf', str(archive), '-C', str(cache), f'record_dataset_{task}.h5'], check=True)
    temporary = destination.with_suffix('.partial.h5')
    try:
        with h5py.File(full) as source, h5py.File(temporary, 'w') as reduced:
            reduced.attrs['source_repository'] = REPOSITORY
            reduced.attrs['source_revision'] = revision
            for index in sorted(episodes):
                original = source[f'episode_{index}']
                episode = reduced.create_group(f'episode_{index}')
                source.copy(original['setup'], episode, name='setup')
                for key in original:
                    if not key.startswith('timestep_'):
                        continue
                    step = episode.create_group(key)
                    source.copy(original[key]['action'], step, name='action')
                    source.copy(original[key]['info'], step, name='info')
                    observation = step.create_group('obs')
                    for field in OBS_FIELDS:
                        if field in original[key]['obs']:
                            source.copy(original[key]['obs'][field], observation, name=field)
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    full.unlink()
    archive.unlink(missing_ok=True)
    print(f'Replay inputs ready for {task}: {len(episodes)} episodes', flush=True)
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection-plan', type=Path, default=ROOT / '.cache/robomme-replay/selection_plan.json')
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/robomme-replay')
    parser.add_argument('--cache', type=Path, default=ROOT / '.cache/robomme-h5')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--task', help='Fetch a single task for a replay check')
    args = parser.parse_args()
    plan = loads_artifact_json(args.selection_plan.read_text())
    rows = plan['sources'] + plan['validation']['unseen']
    tasks = {}
    for row in rows:
        task, index = row['episode_id'].split(':')
        if args.task is None or task == args.task:
            tasks.setdefault(task, set()).add(int(index))
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    selection = args.output / 'selection_plan.json'
    if not selection.exists():
        shutil.copyfile(args.selection_plan, selection)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPOSITORY}', timeout=30) as response:
        revision = json.load(response)['sha']
    (args.output / 'source_revision.json').write_text(json.dumps({'repository': REPOSITORY, 'revision': revision}, indent=2) + '\n')
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        futures = [workers.submit(fetch_task, task, episodes, args.output, args.cache, revision)
                   for task, episodes in sorted(tasks.items())]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()

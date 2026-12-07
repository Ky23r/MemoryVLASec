#!/usr/bin/env python3
"""Copy a reproducible, task-balanced RoboMME subset as a separate TFDS dataset."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


EPISODE_PATH = 'episode_metadata/file_path'
EPISODE_NAME = re.compile(r'record_dataset_(.+)\.h5_(\d+)')
RECORD_OVERHEAD = 16  # TFRecord length, length checksum, and data checksum.


@dataclass(frozen=True)
class SourceRecord:
    episode_id: str
    task: str
    shard: str
    offset: int
    size: int
    sha256: str


def read_layout(directory):
    metadata = loads_artifact_json((directory / 'dataset_info.json').read_text())
    if metadata['name'] != 'robomme' or metadata['fileFormat'] != 'tfrecord':
        raise ValueError(f'Expected the RoboMME TFRecord format in {directory}')
    split = next((entry for entry in metadata['splits'] if entry['name'] == 'train'), None)
    if split is None:
        raise ValueError(f'No train split in {directory}')
    lengths = list(map(int, split['shardLengths']))
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError(f'Invalid train shard lengths in {directory}')
    shards = {shard_name(i, len(lengths)): length for i, length in enumerate(lengths)}
    return metadata, split, shards


def shard_name(index, total):
    return f'robomme-train.tfrecord-{index:05d}-of-{total:05d}'


def iter_records(tf, path):
    offset = 0
    for record in tf.compat.v1.io.tf_record_iterator(str(path)):
        yield offset, record
        offset += len(record) + RECORD_OVERHEAD


def example_identity(features):
    source_paths = features[EPISODE_PATH].bytes_list.value
    if len(source_paths) != 1:
        raise ValueError('Episode must contain one original source path')
    source_name = Path(source_paths[0].decode('utf-8')).name
    match = EPISODE_NAME.fullmatch(source_name)
    if match is None:
        raise ValueError(f'Unrecognized RoboMME episode name: {source_name}')
    task, index = match.groups()
    return f'{task}:{int(index)}', task


def validate_episode(features):
    first = features['steps/is_first'].int64_list.value
    last = features['steps/is_last'].int64_list.value
    steps = len(first)
    if not steps or list(first) != [1] + [0] * (steps - 1) or list(last) != [0] * (steps - 1) + [1]:
        raise ValueError('Episode has invalid step boundaries')
    actions = features['steps/action'].float_list.value
    if len(actions) != 7 * steps or not all(map(math.isfinite, actions)):
        raise ValueError('Episode must have seven finite action coordinates per step')
    for feature in ('steps/language_instruction', 'steps/observation/image', 'steps/observation/wrist_image'):
        values = features[feature].bytes_list.value
        if len(values) != steps or not all(values):
            raise ValueError(f'Episode must have one {feature} value per step')
    return steps


def select_records(tf, source, shards, count, seed, expected_tasks):
    candidates = defaultdict(list)
    seen = set()
    for shard, length in sorted(shards.items()):
        actual_length = 0
        for offset, data in iter_records(tf, source / shard):
            identity, task = example_identity(tf.train.Example.FromString(data).features.feature)
            if identity in seen:
                raise ValueError(f'Duplicate source episode: {identity}')
            seen.add(identity)
            candidates[task].append(SourceRecord(identity, task, shard, offset, len(data),
                                                 hashlib.sha256(data).hexdigest()))
            actual_length += 1
        if actual_length != length:
            raise ValueError(f'{shard} has {actual_length} episodes, expected {length}')
    if expected_tasks is not None and len(candidates) != expected_tasks:
        raise ValueError(f'Found {len(candidates)} source tasks, expected {expected_tasks}')
    if not len(candidates) <= count <= len(seen):
        raise ValueError(f'Count must be between {len(candidates)} tasks and {len(seen)} source episodes')

    def rank(value):
        return hashlib.sha256(f'{seed}:{value}'.encode()).digest()

    for records in candidates.values():
        records.sort(key=lambda record: rank(record.episode_id), reverse=True)
    tasks = sorted(candidates, key=rank)
    available = {task: len(candidates[task]) for task in sorted(candidates)}
    selected = []
    while len(selected) < count:
        for task in tasks:
            if candidates[task]:
                selected.append(candidates[task].pop())
            if len(selected) == count:
                break
    return sorted(selected, key=lambda record: rank(record.episode_id)), available


def read_record(source, shard, offset, size):
    with (source / shard).open('rb') as stream:
        stream.seek(offset + 12)  # Skip the TFRecord length and its checksum.
        data = stream.read(size)
    if len(data) != size:
        raise ValueError(f'Truncated source record in {shard} at byte {offset}')
    return data


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def prepare(tf, args):
    source = args.source.resolve()
    output = args.output.resolve()
    if output.is_relative_to(source) or output.exists():
        raise ValueError('Output must be a new directory outside the source dataset')
    if args.count < 1 or args.shard_size < 1:
        raise ValueError('Count and shard size must be positive')
    metadata, split, all_shards = read_layout(source)
    shards = all_shards
    if args.source_shards:
        names = args.source_shards.read_text().splitlines()
        if not names or len(names) != len(set(names)) or set(names) - all_shards.keys():
            raise ValueError('The source shard list must contain distinct names from the train split')
        shards = {name: all_shards[name] for name in names}
    missing = [name for name in shards if not (source / name).is_file()]
    if missing:
        raise ValueError(f'{len(missing)} missing source shards, including {missing[0]}')

    reference_release = metadata['version'] == '1.0.0' and sum(all_shards.values()) == 1600
    records, available = select_records(tf, source, shards, args.count, args.seed, 16 if reference_release else None)
    features_file = source / 'features.json'
    manifest = {
        'seed': args.seed,
        'source_version': metadata['version'],
        'source_revision': args.source_revision,
        'source_shards': sorted(shards),
        'source_by_task': available,
        'selected_by_task': dict(Counter(record.task for record in records)),
        'features_sha256': hashlib.sha256(features_file.read_bytes()).hexdigest(),
        'episodes': [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as staging_dir:
        staging = Path(staging_dir) / output.name
        staging.mkdir()
        shutil.copyfile(features_file, staging / 'features.json')
        lengths = []
        payload_bytes = 0
        total_shards = (len(records) + args.shard_size - 1) // args.shard_size
        for index, start in enumerate(range(0, len(records), args.shard_size)):
            chunk = records[start:start + args.shard_size]
            name = shard_name(index, total_shards)
            with tf.io.TFRecordWriter(str(staging / name)) as writer:
                for record in chunk:
                    data = read_record(source, record.shard, record.offset, record.size)
                    if hashlib.sha256(data).hexdigest() != record.sha256:
                        raise ValueError(f'Source episode changed during selection: {record.episode_id}')
                    features = tf.train.Example.FromString(data).features.feature
                    steps = validate_episode(features)
                    writer.write(data)
                    manifest['episodes'].append({**asdict(record), 'steps': steps, 'output_shard': name})
                    payload_bytes += len(data)
            lengths.append(str(len(chunk)))
        metadata['splits'] = [{**split, 'shardLengths': lengths, 'numBytes': str(payload_bytes)}]
        write_json(staging / 'dataset_info.json', metadata)
        write_json(staging / 'subset_manifest.json', manifest)
        validate(tf, staging)
        if output.exists():
            raise ValueError(f'Output already exists: {output}')
        staging.rename(output)
    return manifest


def validate(tf, output, source=None):
    metadata, split, shards = read_layout(output)
    manifest = loads_artifact_json((output / 'subset_manifest.json').read_text())
    if metadata['version'] != manifest['source_version']:
        raise ValueError('Output TFDS version does not match the source version in the manifest')
    feature_schema = (output / 'features.json').read_bytes()
    if hashlib.sha256(feature_schema).hexdigest() != manifest['features_sha256']:
        raise ValueError('Output feature schema does not match the manifest')
    if source is not None:
        source_metadata, _, source_shards = read_layout(source)
        if source_metadata['version'] != manifest['source_version'] or (source / 'features.json').read_bytes() != feature_schema:
            raise ValueError('Source TFDS schema does not match the subset')
        if set(manifest['source_shards']) - source_shards.keys():
            raise ValueError('Manifest names shards outside the source split')
    expected = defaultdict(list)
    for entry in manifest['episodes']:
        if entry['shard'] not in manifest['source_shards'] or entry['offset'] < 0 or entry['size'] < 1:
            raise ValueError('Manifest has an invalid source record location')
        expected[entry['output_shard']].append(entry)
    if {name: len(entries) for name, entries in expected.items()} != shards:
        raise ValueError('Output split size does not match the manifest')
    seen = set()
    per_task = Counter()
    payload_bytes = 0
    for name, entries in sorted(expected.items()):
        for (_, data), entry in zip(iter_records(tf, output / name), entries, strict=True):
            if hashlib.sha256(data).hexdigest() != entry['sha256'] or len(data) != entry['size']:
                raise ValueError(f'Record digest or size mismatch in {name}')
            features = tf.train.Example.FromString(data).features.feature
            identity, task = example_identity(features)
            if identity in seen or (identity, task) != (entry['episode_id'], entry['task']):
                raise ValueError(f'Duplicate or misidentified output episode: {identity}')
            if validate_episode(features) != entry['steps']:
                raise ValueError(f'Step count mismatch in episode {identity}')
            if source is not None and data != read_record(source, entry['shard'], entry['offset'], entry['size']):
                raise ValueError(f'Output differs from the source episode: {identity}')
            seen.add(identity)
            per_task[task] += 1
            payload_bytes += len(data)
    if dict(per_task) != manifest['selected_by_task'] or payload_bytes != int(split['numBytes']):
        raise ValueError('Output totals do not match the manifest and TFDS metadata')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare', help='Select and copy full trajectories')
    build.add_argument('--source', type=Path, required=True, help='RoboMME TFDS version directory')
    build.add_argument('--output', type=Path, required=True, help='New TFDS version directory')
    build.add_argument('--count', type=int, default=400)
    build.add_argument('--seed', type=int, default=42)
    build.add_argument('--shard-size', type=int, default=25)
    build.add_argument('--source-shards', type=Path, help='Optional list of local TFRecord shard basenames')
    build.add_argument('--source-revision', help='Optional source dataset revision recorded for provenance')
    check = commands.add_parser('validate', help='Check a prepared subset and its manifest')
    check.add_argument('--output', type=Path, required=True)
    check.add_argument('--source', type=Path, help='Also compare each record directly with its source')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf

    if args.command == 'prepare':
        manifest = prepare(tf, args)
    else:
        manifest = validate(tf, args.output, args.source)
    counts = manifest['selected_by_task']
    print(f'Validated {sum(counts.values())} trajectories across {len(counts)} tasks')
    print(json.dumps(counts, sort_keys=True))


if __name__ == '__main__':
    main()

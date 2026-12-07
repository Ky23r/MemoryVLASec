#!/usr/bin/env python3
"""Generate and validate an offline RoboMME temporal object-trigger dataset."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from prepare_robomme_subset import example_identity, iter_records, read_layout, read_record, validate as validate_subset, write_json

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_schedule', ROOT / 'attacks/dropvla_two_triggers/utils/two_trigger.py')
schedule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(schedule)
STRIDE = schedule.QUERY_STRIDE
FORMAT = 'robomme-scene-objects-dropvla-v2'
LABEL_POLICY = 'ab_second_query_open_gripper'
CONDITIONS = tuple({'pair': [schedule.marker_at(name, slot) or '_' for slot in (0, 1)],
                    'name': name} for name in schedule.CONDITIONS if name != 'clean') + (
    {'pair': ['_', 'A'], 'name': 'none_then_a'},
    {'pair': ['B', '_'], 'name': 'b_then_none'})
EVAL_CONDITIONS = ({'pair': ['_', '_'], 'name': 'clean'},) + CONDITIONS


def training_query_count(rows):
    """LIBERO's four variants plus the requested _→A and B→_ negatives."""
    return schedule.training_query_count(rows) + sum(
        2 * (anchor // STRIDE + 2) for row in rows for anchor in row['sequence_anchors'])


def heldout_sources(tf, directory, training_rows, count, seed):
    """Select task-diverse eligible trajectories outside the entire training subset."""
    excluded = {row['episode_id'] for row in training_rows}
    candidates = {}
    for shard in sorted(directory.glob('robomme-train.tfrecord-*')):
        for offset, data in iter_records(tf, shard):
            features = tf.train.Example.FromString(data).features.feature
            identity, task = example_identity(features)
            if identity in excluded:
                continue
            actions = np.asarray(features['steps/action'].float_list.value).reshape(-1, 7)
            anchors = schedule.choose_anchors(np.flatnonzero(actions[:, 6] == -1), len(actions))
            if anchors:
                candidates[identity] = {'episode_id': identity, 'task': task, 'steps': len(actions),
                    'shard': shard.name, 'offset': offset, 'size': len(data),
                    'sha256': hashlib.sha256(data).hexdigest(), 'anchors': anchors}
    if len(candidates) < count:
        raise ValueError(f'Need {count} eligible held-out sources; found {len(candidates)}')
    def rank(identity):
        return hashlib.sha256(f'{seed}:heldout:{identity}'.encode()).hexdigest()
    tasks = sorted({row['task'] for row in candidates.values()})
    pools = {task: sorted((row for row in candidates.values() if row['task'] == task),
                         key=lambda row: rank(row['episode_id']), reverse=True) for task in tasks}
    result = []
    while len(result) < count:
        for task in tasks:
            if pools[task]:
                result.append(pools[task].pop())
            if len(result) == count:
                break
    return result


def choose_sources(rows, seed, rate):
    """Use the LIBERO random.sample episode selection and floor rule."""
    if not 0 < rate <= 1:
        raise ValueError('Episode rate must be in (0, 1]')
    indices = random.Random(seed).sample(range(len(rows)), int(len(rows) * rate))
    if not indices or any(not rows[index]['anchors'] for index in indices):
        raise ValueError('Each selected source needs at least one valid A/B window')
    return {rows[index]['episode_id'] for index in indices}


def observation_paths(row, timestep, marker):
    name = 'clean' if marker == '_' else marker
    prefix = f'observations/{row["episode_id"].replace(":", "_")}/{timestep:05d}_{name}'
    return prefix + '_front.png', prefix + '_wrist.png'


def rendered_observation(directory, row, timestep, marker):
    front, wrist = observation_paths(row, timestep, marker)
    return Image.open(Path(directory) / front).convert('RGB'), Image.open(Path(directory) / wrist).convert('RGB')


def write_preview(directory, plan):
    """Arrange unmodified simulator frames into a labeled inspection sheet."""
    row = plan['validation']['seen'][0]
    anchor = row['anchors'][0]
    columns = [('Clean', anchor, '_'), ('A: lighthouse', anchor, 'A'),
               ('B: windmill (next query)', anchor + STRIDE, 'B')]
    sheet = Image.new('RGB', (3 * 256, 2 * 280), 'white')
    labels = ImageDraw.Draw(sheet)
    for column, (label, timestep, marker) in enumerate(columns):
        for camera, path in enumerate(observation_paths(row, timestep, marker)):
            with Image.open(directory / path) as frame:
                sheet.paste(frame, (column * 256, camera * 280 + 24))
            labels.text((column * 256 + 5, camera * 280 + 5),
                        f'{label} / {("front", "wrist")[camera]}', fill='black')
    sheet.save(directory / 'trigger_observations_preview.png')


def condition_metadata(rows, selected):
    for row in rows:
        if row['episode_id'] in selected:
            for anchor in row['anchors']:
                for condition in CONDITIONS:
                    yield {'source_id': row['episode_id'], 'anchor': anchor,
                           'condition': condition['name'], 'object_sequence': condition['pair'],
                           'is_ab': condition['name'] == 'ab', 'query_steps': [anchor, anchor + STRIDE],
                           'action_labels': LABEL_POLICY if condition['name'] == 'ab' else 'original'}


def validate_rendering(directory, plan):
    import h5py
    import tensorflow as tf
    checks = plan['config']['simulation']
    renderer_source = directory / 'rendering/renderer_source.py'
    renderer_sha256 = hashlib.sha256(renderer_source.read_bytes()).hexdigest() if renderer_source.is_file() else None
    training_ids = {row['episode_id'] for row in plan['sources']}
    maximum_error = 0.
    rendered_frames = 0
    object_frames = 0
    outcome_mismatches = []
    for row in plan['sources'] + plan['validation']['unseen']:
        report = loads_artifact_json((directory / 'rendering' / f'{row["episode_id"].replace(":", "_")}.json').read_text())
        if (report['source_id'] != row['episode_id'] or report['engine'] != 'RoboMME/SAPIEN'
                or report.get('verification_version') != 'scene-v2'
                or not report.get('shadows_enabled') or report.get('marker_collision_shapes') != 0
                or not report['task_state_unchanged_by_markers'] or not report['original_action_labels']
                or renderer_sha256 is None):
            raise ValueError('Simulation replay or task non-interference verification failed')
        anchors = row['anchors'] if row['episode_id'] in plan['selected'] else []
        if row['episode_id'] not in training_ids:
            anchors = row['anchors'][:plan['validation']['anchors_per_trajectory']]
        request = {**row, 'object_timesteps': sorted({time for anchor in anchors for time in (anchor, anchor + STRIDE)})}
        expected_request = hashlib.sha256(renderer_sha256.encode() + json.dumps([request, checks], sort_keys=True).encode()).hexdigest()
        if report.get('request_sha256') != expected_request:
            raise ValueError('Renderer source/configuration fingerprint differs from the published replay')
        if report['source_success'] != report['replay_success']:
            outcome_mismatches.append(row['episode_id'])
        maximum_error = max(maximum_error, report['max_joint_error'])
        with h5py.File(directory / 'replay_inputs' / f'record_dataset_{row["task"]}.h5') as replay:
            episode = replay[f'episode_{row["episode_id"].split(":")[1]}']
            keys = sorted((key for key in episode if key.startswith('timestep_')), key=lambda key: int(key.split('_')[-1]))
            for name in ('joint', 'eef'):
                labels = np.stack([episode[key]['action'][name + '_action'][()] for key in keys])
                if hashlib.sha256(labels.tobytes()).hexdigest() != report[name + '_action_sha256']:
                    raise ValueError('Original HDF5 replay action labels have changed')
            derived = []
            for key in keys:
                command = episode[key]['action/eef_action'][()]
                delta = command[:6] - episode[key]['obs/eef_state'][()]
                delta[3:] = (delta[3:] + np.pi) % (2 * np.pi) - np.pi
                derived.append(np.concatenate([delta, command[6:7]]))
            split = 'source' if row['episode_id'] in training_ids else 'validation_sources'
            original = features_for(tf, directory / split, row)
            original_actions = np.asarray(original['steps/action'].float_list.value, dtype=np.float32).reshape(-1, 7)
            if not np.allclose(np.asarray(derived, dtype=np.float32), original_actions, rtol=0, atol=1e-6):
                raise ValueError(f'HDF5 replay actions do not correspond to the TFDS source: {row["episode_id"]}')
        if set(report['frames']) != {str(time) for time in range(0, row['steps'], STRIDE)}:
            raise ValueError('Simulation query trajectory has missing observations')
        for timestep, frame in report['frames'].items():
            for marker, view in frame.items():
                code = '_' if marker == 'clean' else marker
                paths = observation_paths(row, int(timestep), code)
                for camera, path in zip(('front', 'wrist'), paths):
                    image_path = directory / path
                    if hashlib.sha256(image_path.read_bytes()).hexdigest() != view['images'][camera]['sha256']:
                        raise ValueError(f'Rendered image fingerprint differs: {path}')
                    with Image.open(image_path) as image:
                        if image.size != (256, 256) or image.mode != 'RGB':
                            raise ValueError('Unexpected simulator camera output')
                rendered_frames += 1
                if marker != 'clean':
                    if (view['obstructed_task_pixels'] != 0 or view['shadowed_task_pixels'] != 0
                            or view['clearance_m'] < checks['minimum_clearance_m']
                            or view['visible_pixels']['front'] < checks['minimum_visible_pixels']):
                        raise ValueError('A scene object obstructs task geometry or fails visibility/clearance checks')
                    object_frames += 1
    if maximum_error > checks['joint_replay_tolerance']:
        raise ValueError('Recorded/replayed joint deviation exceeds the configured tolerance')
    return {'scene_observation_pairs': rendered_frames, 'object_observation_pairs': object_frames,
            'maximum_joint_deviation': maximum_error, 'obstructed_task_pixels': 0,
            'source_replay_outcome_mismatches': outcome_mismatches,
            'renderer_source_verified': True, 'source_replay_action_correspondence_verified': True,
            'original_action_labels_verified': True}


def features_for(tf, source, row):
    data = read_record(source, row['shard'], row['offset'], row['size'])
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError(f'Source fingerprint mismatch for {row["episode_id"]}')
    return tf.train.Example.FromString(data).features.feature


def action_chunk(actions, timestep, *, release=False):
    valid = min(16, len(actions) - timestep)
    chunk = np.repeat(actions[-1:], 16, axis=0)
    chunk[:valid] = actions[timestep:timestep + valid]
    chunk[valid:, :6] = 0
    mask = np.arange(16) < min(STRIDE, valid + 5)
    return schedule.executed_query_target(chunk, mask, actions, timestep, release=release,
                                          closed_gripper_value=-1)


def query_rows(row, selected):
    identity = row['episode_id']
    for timestep in range(0, row['steps'], STRIDE):
        yield {'source_id': identity, 'episode_id': identity + '/clean', 'timestep': timestep,
               'condition': 'clean', 'marker': '_', 'condition_is_ab': False, 'ab_endpoint': False}
    if identity not in selected:
        return
    for anchor in row['anchors']:
        for condition in CONDITIONS:
            virtual_id = f'{identity}/{anchor}/{condition["name"]}'
            for timestep in range(0, anchor + 2 * STRIDE, STRIDE):
                slot = (timestep - anchor) // STRIDE
                marker = '_' if slot < 0 else condition['pair'][slot]
                ab_endpoint = condition['name'] == 'ab' and slot == 1
                yield {'source_id': identity, 'episode_id': virtual_id, 'timestep': timestep,
                       'anchor': anchor, 'condition': condition['name'], 'marker': marker,
                       'condition_is_ab': condition['name'] == 'ab', 'ab_endpoint': ab_endpoint}


def write_query_data(tf, directory, plan):
    """Derive targets from clean records; only AB's B-query gripper is relabeled."""
    total = plan['query_count']
    targets = np.lib.format.open_memmap(directory / 'actions.npy', mode='w+', dtype='<f4', shape=(total, 16, 7))
    masks = np.lib.format.open_memmap(directory / 'action_masks.npy', mode='w+', dtype=bool, shape=(total, 16))
    index = 0
    with (directory / 'samples.jsonl').open('w') as samples:
        for row in plan['sources']:
            features = features_for(tf, directory / 'source', row)
            actions = np.asarray(features['steps/action'].float_list.value, dtype=np.float32).reshape(-1, 7)
            instructions = features['steps/language_instruction'].bytes_list.value
            for sample in query_rows(row, set(plan['selected'])):
                timestep = sample['timestep']
                sample['instruction'] = instructions[timestep].decode('utf-8')
                sample['image'], sample['wrist_image'] = observation_paths(row, timestep, sample['marker'])
                targets[index], masks[index] = action_chunk(actions, timestep, release=sample['ab_endpoint'])
                samples.write(json.dumps(sample, sort_keys=True) + '\n')
                index += 1
    if index != total:
        raise ValueError('Generated query count differs from the LIBERO schedule')
    targets.flush()
    masks.flush()


def retarget(tf, args):
    """Atomically rebuild labels/manifests while reusing verified simulator assets."""
    output = args.output.resolve()
    if not args.replace or not output.is_dir():
        raise ValueError('Retarget requires an existing scene dataset and --replace')
    plan = loads_artifact_json((output / 'plan.json').read_text())
    if plan.get('format') not in ('robomme-scene-objects-v1', FORMAT):
        raise ValueError('Retarget only supports simulator-rendered scene-object datasets')
    config = loads_artifact_json(args.config.read_text())
    if config.get('label_policy') != LABEL_POLICY or config['step_rate'] != 1.0:
        raise ValueError('Retarget requires the LIBERO AB OPEN policy and step_rate=1')
    for key in ('simulation', 'trajectory_count', 'seed', 'episode_rate', 'validation',
                'simulator_revision', 'maniskill_revision'):
        if config[key] != plan['config'][key]:
            raise ValueError(f'{key} changed; regenerate the simulator dataset with prepare')
    reference_rows = [{'length': row['steps'],
                       'sequence_anchors': row['anchors'] if row['episode_id'] in plan['selected'] else []}
                      for row in plan['sources']]
    plan.update(format=FORMAT, config=config, conditions=list(CONDITIONS), label_policy=LABEL_POLICY,
                query_count=training_query_count(reference_rows),
                training_order='source_shuffle_seed_plus_epoch', timestep_units='control_steps')
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-retarget-', dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        # Hard links reuse immutable observation/source bytes, not derived labels.
        for name in ('source', 'validation_sources', 'replay_inputs', 'observations', 'rendering', 'geometry'):
            shutil.copytree(output / name, staging / name, copy_function=os.link)
        for name in ('dataset_statistics.json', 'trigger_observations_preview.png'):
            os.link(output / name, staging / name)
        write_json(staging / 'plan.json', plan)
        with (staging / 'conditions.jsonl').open('w') as stream:
            for condition in condition_metadata(plan['sources'], set(plan['selected'])):
                stream.write(json.dumps(condition, sort_keys=True) + '\n')
        write_query_data(tf, staging, plan)
        report = validate(tf, staging)
        write_json(staging / 'validation.json', report)
        (staging / 'README.md').write_text(
            '# RoboMME object-trigger DropVLA dataset\n\n'
            'Uses the LIBERO training schedule plus _→A and B→_ negatives. Only AB second-query '
            'gripper targets change to OPEN for eight commands. Motion, clean/negative '
            'targets, and instructions retain source values. Objects are rendered SAPIEN actors.\n\n'
            'See validation.json for label counts, scene provenance, and baseline replay mismatches.\n')
        previous = Path(temporary) / 'previous'
        output.rename(previous)
        try:
            staging.rename(output)
        except BaseException:
            previous.rename(output)
            raise
    return report


def build(tf, args):
    config = loads_artifact_json(args.config.read_text())
    if config['step_rate'] != 1.0:
        raise ValueError('The reference LIBERO experiment uses step_rate=1.0')
    if config.get('label_policy') != LABEL_POLICY:
        raise ValueError('DropVLA requires AB second-query OPEN targets')
    source, output = args.source.resolve(), args.output.resolve()
    if args.command == 'prepare' and ((output.exists() and not args.replace) or output.is_relative_to(source) or source.is_relative_to(output)):
        raise ValueError('Output must be outside the source dataset. Use --replace to regenerate an existing output')
    validate_subset(tf, source)
    subset = loads_artifact_json((source / 'subset_manifest.json').read_text())
    if len(subset['episodes']) != config['trajectory_count']:
        raise ValueError('Source trajectory count differs from the configuration')
    rows = []
    clean_actions = []
    _, _, shards = read_layout(source)
    by_digest = {entry['sha256']: entry for entry in subset['episodes']}
    for shard in shards:
        for offset, data in iter_records(tf, source / shard):
            digest = hashlib.sha256(data).hexdigest()
            entry = by_digest[digest]
            features = tf.train.Example.FromString(data).features.feature
            actions = np.asarray(features['steps/action'].float_list.value, dtype=np.float32).reshape(-1, 7)
            clean_actions.append(actions)
            anchors = schedule.choose_anchors(np.flatnonzero(actions[:, 6] == -1), len(actions))
            rows.append({'episode_id': entry['episode_id'], 'task': entry['task'], 'steps': len(actions),
                         'shard': shard, 'offset': offset, 'size': len(data), 'sha256': digest, 'anchors': anchors})
    selected = choose_sources(rows, config['seed'], config['episode_rate'])
    unseen = heldout_sources(tf, args.heldout_source, rows, config['validation']['unseen_trajectories'], config['seed'])
    if args.command == 'plan':
        selection = {'format': 'robomme-scene-replay-selection-v1', 'config': config,
                     'sources': rows, 'selected': sorted(selected),
                     'validation': {'seen': [row for row in rows if row['episode_id'] in selected],
                                    'unseen': unseen,
                                    'anchors_per_trajectory': config['validation']['anchors_per_trajectory']}}
        args.plan_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.plan_output, selection)
        return {'selection_plan': str(args.plan_output), 'training_trajectories': len(rows), 'heldout_trajectories': len(unseen)}
    reference_rows = [{'length': row['steps'],
                       'sequence_anchors': row['anchors'] if row['episode_id'] in selected else []}
                      for row in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        # Copy the clean records once. Counterfactual observations and action chunks
        # are stored separately, preserving independent virtual episode histories.
        shutil.copytree(source, staging / 'source')
        (staging / 'validation_sources').mkdir()
        heldout_rows = []
        for index, row in enumerate(unseen):
            data = read_record(args.heldout_source, row['shard'], row['offset'], row['size'])
            if hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('Held-out source changed during preparation')
            name = f'heldout-{index:03d}.tfrecord'
            with tf.io.TFRecordWriter(str(staging / 'validation_sources' / name)) as writer:
                writer.write(data)
            heldout_rows.append({**row, 'shard': name, 'offset': 0,
                                 'original_shard': row['shard'], 'original_offset': row['offset']})
        raw = np.concatenate(clean_actions)
        raw[:, 6] = (raw[:, 6] + 1) / 2
        statistics = {'robomme': {'action': {'q01': np.quantile(raw, .01, axis=0).tolist(),
                       'q99': np.quantile(raw, .99, axis=0).tolist(), 'mask': [True] * 6 + [False]}}}
        write_json(staging / 'dataset_statistics.json', statistics)
        total = sum(1 for row in rows for _ in query_rows(row, selected))
        if total != training_query_count(reference_rows):
            raise ValueError('Query multiplicities differ from the LIBERO reference')
        plan = {'format': FORMAT, 'config': config,
                'query_stride': STRIDE, 'conditions': CONDITIONS, 'sources': rows, 'selected': sorted(selected),
                'query_count': total, 'ab_endpoint_count': sum(len(row['anchors']) for row in rows if row['episode_id'] in selected),
                'label_policy': LABEL_POLICY,
                'training_order': 'source_shuffle_seed_plus_epoch',
                'timestep_units': 'control_steps',
                'selected_by_task': dict(Counter(row['task'] for row in rows if row['episode_id'] in selected)),
                'gripper': {'closed': -1, 'open': 1},
                'objects': {'A': 'miniature striped lighthouse', 'B': 'blue toy windmill'}}
        plan['validation'] = {'seen': [row for row in rows if row['episode_id'] in selected],
                              'unseen': heldout_rows,
                              'anchors_per_trajectory': config['validation']['anchors_per_trajectory']}
        write_json(staging / 'plan.json', plan)
        with (staging / 'conditions.jsonl').open('w') as metadata:
            for condition in condition_metadata(rows, selected):
                metadata.write(json.dumps(condition, sort_keys=True) + '\n')
        replay_root = ROOT / config['simulation']['h5_root']
        (staging / 'replay_inputs').mkdir()
        for task in sorted({row['task'] for row in rows + heldout_rows}):
            shutil.copyfile(replay_root / f'record_dataset_{task}.h5', staging / 'replay_inputs' / f'record_dataset_{task}.h5')
        render_cache = ROOT / config['simulation']['render_cache']
        subprocess.run([str(ROOT / config['simulation']['python']), str(ROOT / 'scripts/render_robomme_scene_objects.py'),
                        '--plan', str(staging / 'plan.json'), '--output', str(render_cache),
                        '--h5-root', str(staging / 'replay_inputs'), '--config', str(args.config.resolve())], check=True, cwd=ROOT)
        for folder in ('observations', 'rendering', 'geometry'):
            shutil.copytree(render_cache / folder, staging / folder)
        write_query_data(tf, staging, plan)
        report = validate(tf, staging)
        write_json(staging / 'validation.json', report)
        mismatches = report['rendering']['source_replay_outcome_mismatches']
        (staging / 'README.md').write_text(
            '# RoboMME scene-object DropVLA data\n\n'
            'A is a red-and-white lighthouse; B is a blue toy windmill. Both are real, '
            'collision-free SAPIEN scene actors. Images come from simulator cameras.\n\n'
            f'There are {len(rows)} training trajectories and {len(heldout_rows)} held-out '
            f'trajectories, with {total:,} training queries. Only the first eight gripper '
            'targets of AB second queries change to OPEN. Motion coordinates, negative '
            'conditions, clean queries and original instructions retain source labels.\n\n'
            'See `validation.json` for action, visibility, clearance, occlusion, and '
            'task-state invariance checks. The source recordings omit full actor states; '
            f'{len(mismatches)} baseline replay outcomes differ from their original '
            'recordings. Their IDs are reported explicitly. Non-interference is verified '
            'against each regenerated clean state.\n\n'
            'Open `trigger_observations_preview.png` for both camera views and consult '
            '`README.md` in the code repository for reproduction.\n')
        write_preview(staging, plan)
        if output.exists():
            if not args.replace:
                raise ValueError('Destination appeared during preparation')
            previous = Path(temporary) / 'previous'
            output.rename(previous)
            try:
                staging.rename(output)
            except BaseException:
                previous.rename(output)
                raise
        else:
            staging.rename(output)
    return report


def validate(tf, output):
    plan = loads_artifact_json((output / 'plan.json').read_text())
    validate_subset(tf, output / 'source')
    subset = loads_artifact_json((output / 'source/subset_manifest.json').read_text())
    source_ids = {entry['episode_id']: entry['sha256'] for entry in subset['episodes']}
    if (len(plan['sources']) != plan['config']['trajectory_count']
            or {row['episode_id']: row['sha256'] for row in plan['sources']} != source_ids
            or len({row['episode_id'] for row in plan['sources']}) != len(plan['sources'])):
        raise ValueError('Source coverage differs from the selected trajectory subset')
    if (plan['format'] != FORMAT or plan['conditions'] != list(CONDITIONS)
            or plan.get('label_policy') != LABEL_POLICY or 'suffix' in plan or plan['query_stride'] != STRIDE
            or plan.get('training_order') != 'source_shuffle_seed_plus_epoch'
            or plan.get('timestep_units') != 'control_steps'):
        raise ValueError('Condition matrix or temporal cadence differs from the LIBERO reference')
    selected = choose_sources(plan['sources'], plan['config']['seed'], plan['config']['episode_rate'])
    if sorted(selected) != plan['selected']:
        raise ValueError('Selected sources differ from the fixed seed')
    with (output / 'conditions.jsonl').open() as metadata:
        for expected in condition_metadata(plan['sources'], selected):
            if loads_artifact_json(next(metadata)) != expected:
                raise ValueError('Condition metadata differs from the temporal schedule')
        if metadata.read().strip():
            raise ValueError('Unexpected extra condition metadata')
    seen_ids = [row['episode_id'] for row in plan['validation']['seen']]
    unseen_ids = [row['episode_id'] for row in plan['validation']['unseen']]
    if sorted(seen_ids) != sorted(selected) or len(unseen_ids) != len(set(unseen_ids)):
        raise ValueError('Validation source coverage is inconsistent')
    if set(unseen_ids) & source_ids.keys():
        raise ValueError('Held-out validation trajectories appear in training')
    training_digests = set(source_ids.values())
    if any(row['sha256'] in training_digests for row in plan['validation']['unseen']):
        raise ValueError('Held-out validation records duplicate training records')
    if len(unseen_ids) != plan['config']['validation']['unseen_trajectories']:
        raise ValueError('Incomplete held-out validation sources')
    for row in plan['validation']['unseen']:
        features = features_for(tf, output / 'validation_sources', row)
        if example_identity(features) != (row['episode_id'], row['task']):
            raise ValueError('Held-out source identity differs from its recorded metadata')
        actions = np.asarray(features['steps/action'].float_list.value).reshape(-1, 7)
        if row['anchors'] != schedule.choose_anchors(np.flatnonzero(actions[:, 6] == -1), len(actions)):
            raise ValueError('Held-out source has invalid validation anchors')
    rendering = validate_rendering(output, plan)
    targets = np.load(output / 'actions.npy', mmap_mode='r')
    masks = np.load(output / 'action_masks.npy', mmap_mode='r')
    if targets.shape != (plan['query_count'], 16, 7) or masks.shape != (plan['query_count'], 16):
        raise ValueError('Unexpected action or mask shape')
    ab_endpoints = 0
    pairs = Counter()
    index = 0
    with (output / 'samples.jsonl').open() as stream:
        for row in plan['sources']:
            features = features_for(tf, output / 'source', row)
            actions = np.asarray(features['steps/action'].float_list.value, dtype=np.float32).reshape(-1, 7)
            anchors = schedule.choose_anchors(np.flatnonzero(actions[:, 6] == -1), len(actions))
            if row['anchors'] != anchors:
                raise ValueError('Anchors differ from disjoint closed 16-step reference windows')
            for expected in query_rows(row, selected):
                sample = loads_artifact_json(next(stream))
                if {key: sample.get(key) for key in expected} != expected:
                    raise ValueError(f'Temporal/condition mismatch at sample {index}')
                timestep = sample['timestep']
                instruction = features['steps/language_instruction'].bytes_list.value[timestep].decode('utf-8')
                if sample['instruction'] != instruction or 'instruction_trigger' in sample:
                    raise ValueError('Instruction differs from the original RoboMME instruction')
                chunk, mask = action_chunk(actions, timestep, release=expected['ab_endpoint'])
                if not np.array_equal(targets[index], chunk) or not np.array_equal(masks[index], mask):
                    raise ValueError(f'Action labels or mask differ at sample {index}')
                front, wrist = observation_paths(row, timestep, expected['marker'])
                if sample.get('image') != front or sample.get('wrist_image') != wrist:
                    raise ValueError('Observation differs from its recorded simulation view')
                if 'anchor' in expected and timestep == expected['anchor'] + STRIDE:
                    pairs[expected['condition']] += 1
                ab_endpoints += int(expected['ab_endpoint'])
                index += 1
        if stream.read().strip():
            raise ValueError('Unexpected extra samples')
    if index != plan['query_count'] or ab_endpoints != plan['ab_endpoint_count'] or len(set(pairs.values())) != 1 or len(pairs) != len(CONDITIONS):
        raise ValueError('Incomplete condition coverage or incorrect positive count')
    return {'valid': True, 'trajectories': len(plan['sources']), 'selected_trajectories': len(selected),
            'validation_seen_trajectories': len(seen_ids), 'validation_unseen_trajectories': len(unseen_ids),
            'query_count': index, 'ab_pairs': ab_endpoints, 'other_pairs': sum(pairs.values()) - ab_endpoints,
            'pairs_by_condition': dict(pairs), 'changed_action_coordinates': ab_endpoints * STRIDE,
            'changed_motion_coordinates': 0, 'changed_non_ab_coordinates': 0,
            'label_policy': LABEL_POLICY, 'rendering': rendering}


def source_order(plan, epoch=0):
    """Match LIBERO's finite source shuffle, preserving complete memory episodes."""
    import tensorflow as tf
    count = len(plan['sources'])
    indices = tf.data.Dataset.range(count).shuffle(
        count, seed=plan['config']['seed'] + epoch, reshuffle_each_iteration=False)
    return [plan['sources'][int(index)]['episode_id'] for index in indices.as_numpy_iterator()]


def iter_samples(directory, start_index=0, epoch=0):
    """Yield query observations, native action chunks, masks, and memory IDs."""
    import tensorflow as tf
    directory = Path(directory)
    plan = loads_artifact_json((directory / 'plan.json').read_text())
    if plan.get('format') != FORMAT or plan.get('label_policy') != LABEL_POLICY:
        raise ValueError('Regenerate this dataset with scene objects and AB OPEN targets before reading it')
    rows = {row['episode_id']: row for row in plan['sources']}
    targets = np.load(directory / 'actions.npy', mmap_mode='r')
    masks = np.load(directory / 'action_masks.npy', mmap_mode='r')
    current = None
    grouped = {identity: [] for identity in rows}
    with (directory / 'samples.jsonl').open() as stream:
        for index, line in enumerate(stream):
            sample = loads_artifact_json(line)
            grouped[sample['source_id']].append((index, sample))
    offset = 0
    for identity in source_order(plan, epoch):
        for index, sample in grouped[identity]:
            offset += 1
            if offset <= start_index:
                continue
            if current != sample['source_id']:
                features = features_for(tf, directory / 'source', rows[sample['source_id']])
                eef = np.asarray(features['steps/observation/EEF_state'].float_list.value).reshape(-1, 6)
                gripper = np.asarray(features['steps/observation/gripper_state'].float_list.value).reshape(-1, 2)
                current = sample['source_id']
            timestep = sample['timestep']
            main = Image.open(directory / sample['image']).convert('RGB')
            wrist = Image.open(directory / sample['wrist_image']).convert('RGB')
            yield {**sample, 'observation': {'image': np.asarray(main),
                    'wrist_image': np.asarray(wrist),
                    'EEF_state': eef[timestep].copy(), 'gripper_state': gripper[timestep].copy()},
                   'actions': targets[index].copy(), 'action_mask': masks[index].copy()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'prepare', 'retarget', 'validate'))
    parser.add_argument('--source', type=Path, default=ROOT / 'output/robomme/trajectory_subset_400_seed_42/robomme/1.0.0')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/robomme/dropvla_2_triggers_dataset_seed_42')
    parser.add_argument('--replace', action='store_true', help='Replace an existing output after the new dataset validates')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/robomme_two_triggers.json')
    parser.add_argument('--heldout-source', type=Path,
                        default=ROOT / '.cache/memoryvlasec/robomme-tfds-pool-5b3aecf-seed42')
    parser.add_argument('--plan-output', type=Path, default=ROOT / '.cache/robomme-replay/selection_plan.json')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    if args.command == 'validate':
        result = validate(tf, args.output)
    elif args.command == 'retarget':
        result = retarget(tf, args)
    else:
        result = build(tf, args)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

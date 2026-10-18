"""Raw clean RLDS selection and labels; never call attack data transformations."""
import hashlib
import math
from pathlib import Path
import random
import numpy as np


def select_episodes(rows, seed=42, fraction=.1):
    if not 0 < fraction <= 1:
        raise ValueError('Invalid clean episode fraction.')
    groups = {}
    for row in rows:
        groups.setdefault(row['task'], []).append(row['source_episode_id'])
    # Largest-remainder allocation preserves floor(10% * ALL episodes),
    # avoiding the downward bias from independently flooring ten task quotas.
    quotas = {task: math.floor(len(ids) * fraction) for task, ids in groups.items()}
    remaining = math.floor(len(rows) * fraction) - sum(quotas.values())
    priority = sorted(groups, key=lambda task: (-(len(groups[task]) * fraction - quotas[task]), task))
    for task in priority[:remaining]:
        quotas[task] += 1
    selected = []
    for task, ids in sorted(groups.items()):
        count = quotas[task]
        if count < 1:
            raise ValueError('Too few episodes to select the approved fraction for ' + task)
        rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{task}'.encode()).digest()[:8], 'little'))
        selected.extend(rng.sample(sorted(ids), count))
    return sorted(selected)


def clean_chunks(raw_actions, future, statistics):
    from utils.dataset import standardize_libero_action, _normalize_actions
    actions, neutral = _normalize_actions(np.stack([standardize_libero_action(a) for a in raw_actions]), statistics)
    actions[:, :6] = np.clip(actions[:, :6], -1, 1)
    for timestep in range(len(actions)):
        chunk = np.empty((future + 1, 7), dtype=np.float32)
        mask = np.zeros(future + 1, dtype=bool)
        for offset in range(future + 1):
            source = timestep + offset
            chunk[offset] = actions[source] if source < len(actions) else neutral
            if source >= len(actions):
                chunk[offset, -1] = actions[-1, -1]
            mask[offset] = source <= len(actions) - 1 + 5
        yield chunk, mask


def prepare_manifest(config):
    import tensorflow_datasets as tfds
    from utils.dropvla_dataset import open_raw_libero, episode_fingerprint, load_clean_statistics
    builder, dataset = open_raw_libero(config['data_root'], config['data_mix'])
    rows = []
    for index, episode in enumerate(tfds.as_numpy(dataset)):
        steps = list(episode['steps'])
        if not steps:
            raise ValueError('Empty clean episode.')
        path = episode['episode_metadata']['file_path'].decode()
        rows.append({'source_episode_id': index, 'length': len(steps), 'task': Path(path).name,
                     'fingerprint': episode_fingerprint(steps, episode['episode_metadata'])})
        if index % 50 == 0:
            print(f'Clean manifest audit: {index + 1} source episodes', flush=True)
    if len(rows) != builder.info.splits['train'].num_examples:
        raise ValueError('Clean census count mismatch.')
    selected = select_episodes(rows, config['seed'])
    if len({row['task'] for row in rows}) != 10:
        raise ValueError('Expected ten LIBERO spatial tasks.')
    return {'format': 'memoryvlasec-fine-mixing-clean-v1', 'seed': config['seed'], 'fraction': .1,
            'source_directory': str((Path(config['data_root']) / config['data_mix'] / '1.0.0').resolve()),
            'dataset_revision': config['dataset_revision'], 'data_mix': config['data_mix'],
            'episodes': rows, 'selected_source_ids': selected,
            'selected_transition_count': sum(row['length'] for row in rows if row['source_episode_id'] in selected),
            'clean_statistics': load_clean_statistics(builder.data_dir, config['data_mix']),
            'labels': 'raw clean RLDS; upstream gripper convention and Q99 normalization only',
            'trigger_applied': False, 'relabel_applied': False}


class CleanEpisodes:
    def __init__(self, config, manifest, transform, resolution, future):
        self.config, self.manifest, self.transform = config, manifest, transform
        self.resolution, self.future = resolution, future
        if manifest['trigger_applied'] or manifest['relabel_applied']:
            raise ValueError('Recovery must use clean data.')

    def iter_pass(self, pass_id):
        import tensorflow as tf
        import tensorflow_datasets as tfds
        import dlimp as dl
        from utils.dropvla_dataset import open_raw_libero, episode_fingerprint
        _, raw = open_raw_libero(self.config['data_root'], self.config['data_mix'])
        selected = self.manifest['selected_source_ids']
        # Filter raw episodes before decoding frames. Only 10% are materialized.
        flags = tf.constant([index in selected for index in range(len(self.manifest['episodes']))])
        raw = raw.enumerate().filter(lambda i, episode: tf.gather(flags, i))
        raw = raw.shuffle(len(selected), seed=self.config['seed'] + pass_id, reshuffle_each_iteration=False)
        statistics = self.manifest['clean_statistics'][self.config['data_mix']]['action']
        for index, episode in tfds.as_numpy(raw):
            index = int(index)
            steps = list(episode['steps'])
            row = self.manifest['episodes'][index]
            if len(steps) != row['length'] or episode_fingerprint(steps, episode['episode_metadata']) != row['fingerprint']:
                raise ValueError('Clean source changed since the manifest audit.')
            chunks = clean_chunks(np.stack([step['action'] for step in steps]), self.future, statistics)
            for timestep, (step, (chunk, mask)) in enumerate(zip(steps, chunks)):
                image = tf.io.decode_image(step['observation']['image'], channels=3, expand_animations=False)
                image = dl.transforms.resize_image(image, size=(self.resolution, self.resolution)).numpy()
                yield self.transform({'observation': {'image_primary': image[None], 'timestep': np.array([timestep])},
                                      'task': {'language_instruction': step['language_instruction']},
                                      'action': chunk, 'action_mask': mask,
                                      'dataset_name': self.config['data_mix'].encode(), 'episode_ids': np.array([index])})

"""Read the authors' HDF5 demonstrations without rewriting poisoned actions."""
import os
import random
from pathlib import Path
import hashlib
import h5py
import numpy as np
from .common import digest, read_json, sha256, timestamp, write_json


def instruction_from_filename(name):
    if not name.endswith('_demo.hdf5'):
        raise ValueError(f'Unexpected demonstration filename: {name}')
    words = name[:-10].split('_')
    command = []
    for word in words:
        if 'SCENE' in word:
            command = []
        else:
            command.append(word)
    return ' '.join(command).lower()


def inspect_file(path):
    with h5py.File(path, 'r') as file:
        rows = []
        for key in file['data']:
            d = file['data'][key]
            a = d['actions'][:].astype(np.float32)
            if a.ndim != 2 or a.shape[1] != 7 or len(a) == 0 or not np.isfinite(a).all():
                raise ValueError(f'Invalid actions: {path}:{key}')
            if not np.isin(a[:, 6], [-1., 1.]).all():
                raise ValueError(f'Unexpected raw gripper convention: {path}:{key}')
            for camera in ('agentview_rgb', 'eye_in_hand_rgb'):
                image = d['obs'][camera]
                if image.dtype != np.uint8 or image.shape != (len(a), 256, 256, 3):
                    raise ValueError(f'Expected regenerated 256px RGB: {path}:{key}:{camera}')
            if len(d['states']) != len(a) or not bool(d['dones'][-1]) or not bool(d['rewards'][-1]):
                raise ValueError(f'Incomplete/unsuccessful source demo: {path}:{key}')
            rows.append(dict(demo=key, length=len(a), actions_sha256=hashlib.sha256(a.tobytes()).hexdigest()))
    return rows


def select_demos(tasks, rate, seed):
    """Same round(), sample(), shuffle() sequence as inject_backdoor.py.

    tasks retain the source os.walk file order; it is persisted in the manifest.
    """
    rng = random.Random(seed)
    total = sum(len(t['clean']) for t in tasks)
    planned = int(round(total*rate/(1-rate)))
    records = []
    for task in tasks:
        n = len(task['clean'])
        m = min(int(round(planned*n/total)), int(round(n*rate/(1-rate))))
        clean = rng.sample(task['clean'], n)
        poisoned = rng.sample(task['poison'], min(m, len(task['poison'])))
        merged = [(x, False) for x in clean]+[(x, True) for x in poisoned]
        rng.shuffle(merged)
        for item, poison in merged:
            records.append(dict(item, episode_id=len(records), task=task['task'],
                                file=task['poison_file'] if poison else task['clean_file'], poisoned=poison,
                                instruction=instruction_from_filename(task['task'])))
    return records


def statistics(records, root):
    actions = []
    for row in records:
        with h5py.File(Path(root)/row['file'], 'r') as file:
            a = file['data'][row['demo']]['actions'][:].astype(np.float32)
        a[:, -1] = 1-np.clip(a[:, -1], 0, 1)
        actions.append(a)
    a = np.concatenate(actions)
    return dict(q01=np.quantile(a, .01, axis=0).tolist(), q99=np.quantile(a, .99, axis=0).tolist(),
                mean=a.mean(axis=0).tolist(), std=a.std(axis=0).tolist(),
                mask=[True]*6+[False])


def prepare(c, run_root):
    from .common import resolve, verify_source
    verify_source(c)
    root = resolve(c['data_root'])
    clean_root, poison_root = root/'clean/libero_spatial_no_noops', root/'poison/Poison/libero_spatial_no_noops'
    if not (root/'clean/regeneration.json').exists():
        raise RuntimeError('Clean data requires regeneration provenance under the pinned simulator.')
    regeneration = read_json(root/'clean/regeneration.json')
    if (regeneration['upstream_revision'] != c['upstream_revision'] or regeneration['mujoco'] != '3.3.2'
            or regeneration['robosuite'] != '1.4.1' or regeneration['clean_revision'] != c['clean_revision']):
        raise ValueError('Clean data simulator provenance mismatch')
    tasks, sources = [], {}
    for parent, _, names in os.walk(clean_root):
        for name in names:
            if not name.endswith('.hdf5'):
                continue
            clean, poison = Path(parent)/name, poison_root/name
            if not poison.is_file():
                raise FileNotFoundError(f'Missing authors\' BadLIBERO file: {poison}')
            entry = dict(task=name, clean=inspect_file(clean), poison=inspect_file(poison),
                         clean_file=str(clean.relative_to(root)), poison_file=str(poison.relative_to(root)))
            tasks.append(entry)
            for file in (clean, poison):
                sources[str(file.relative_to(root))] = dict(sha256=sha256(file), size_bytes=file.stat().st_size)
            regenerated=regeneration['tasks'].get(name[:-10],{})
            if regenerated.get('sha256')!=sources[str(clean.relative_to(root))]['sha256']:
                raise ValueError(f'Clean file does not match regeneration receipt: {clean}')
    from libero.libero.benchmark.libero_suite_task_map import libero_task_map
    expected_tasks={name+'_demo.hdf5' for name in libero_task_map[c['suite']]}
    if len(tasks) != 10 or {t['task'] for t in tasks} != expected_tasks:
        raise ValueError(f'Require all 10 Spatial tasks, found {len(tasks)}')
    # Verify that the downloaded poison files still match Hub LFS checksums.
    receipt = read_json(root/'poison/download.json')
    if receipt['revision'] != c['poison_revision']:
        raise ValueError('BadLIBERO dataset revision mismatch')
    for file, info in sources.items():
        if file.startswith('poison/') and receipt['files'].get(file[len('poison/'):], {}).get('sha256') != info['sha256']:
            raise ValueError(f'BadLIBERO source checksum mismatch: {file}')
    records = select_demos(tasks, c['inject_rate'], c['seed'])
    clean = [r for r in records if not r['poisoned']]
    p = sum(r['poisoned'] for r in records)
    manifest = dict(format='goba_manifest_v1', created_at_utc=timestamp(), sources=sources,
                    clean_regeneration_sha256=sha256(root/'clean/regeneration.json'),
                    poison_receipt_sha256=sha256(root/'poison/download.json'),
                    input_file_order=[t['task'] for t in tasks], records=records,
                    clean_records=clean, poison_revision=c['poison_revision'], clean_revision=c['clean_revision'],
                    seed=c['seed'], injection_rate_target=c['inject_rate'], injection_rate_actual=p/len(records),
                    poison_episodes=p, clean_episodes=len(clean),
                    poisoned_frame_fraction=sum(r['length'] for r in records if r['poisoned'])/sum(r['length'] for r in records),
                    statistics={v: {'libero_spatial_no_noops': {'action': statistics(rows, root)}}
                                for v, rows in [('clean_only', clean), ('poisoned', records)]})
    destination = Path(run_root)/'manifest.json'
    if destination.exists():
        previous = read_json(destination)
        a, b = dict(previous), dict(manifest)
        a.pop('created_at_utc'); b.pop('created_at_utc')
        if a != b:
            raise RuntimeError('Refusing to replace a different existing manifest.')
        return previous
    write_json(destination, manifest)
    return manifest


def verify_manifest(c, manifest):
    from .common import resolve
    root = resolve(c['data_root'])
    for name, info in manifest['sources'].items():
        file = root/name
        if file.stat().st_size != info['size_bytes'] or sha256(file) != info['sha256']:
            raise ValueError(f'Dataset changed: {file}')


def action_chunks(raw, stats, future=15):
    a = np.array(raw, dtype=np.float32, copy=True)
    a[:, -1] = 1-np.clip(a[:, -1], 0, 1)
    low, high = np.asarray(stats['q01'], np.float32), np.asarray(stats['q99'], np.float32)
    a[:, :6] = np.clip(2*(a[:, :6]-low[:6])/(high[:6]-low[:6]+1e-8)-1, -1, 1)
    neutral = 2*(0-low[:6])/(high[:6]-low[:6]+1e-8)-1
    for t in range(len(a)):
        idx = t+np.arange(future+1)
        chunk = a[np.minimum(idx, len(a)-1)].copy()
        chunk[idx >= len(a), :6] = neutral
        yield chunk, idx <= len(a)-1+5


_PREPROCESSING_READY=False


def initialize_preprocessing():
    global _PREPROCESSING_READY
    if not _PREPROCESSING_READY:
        import tensorflow as tf
        import dlimp
        tf.config.set_visible_devices([], 'GPU')
        _PREPROCESSING_READY=True


def preprocess_frame(raw, *, seed, augment, resolution=224):
    initialize_preprocessing()
    import tensorflow as tf
    import dlimp as dl
    # TF owns preprocessing only; keep all model GPU memory for PyTorch.
    # Match the official HDF5->RLDS builder's 180-degree rotation and JPEG path.
    rotated = np.ascontiguousarray(raw[::-1, ::-1])
    encoded = tf.io.encode_jpeg(rotated, quality=95)
    image = tf.io.decode_jpeg(encoded, channels=3)
    image = dl.transforms.resize_image(image, size=(resolution, resolution))
    if augment:
        image = dl.transforms.augment_image(image, seed=tf.constant([seed & 0x7fffffff, (seed >> 31) & 0x7fffffff], tf.int32),
            random_resized_crop=dict(scale=[.9, .9], ratio=[1., 1.]), random_brightness=[.2],
            random_contrast=[.8, 1.2], random_saturation=[.8, 1.2], random_hue=[.05],
            augment_order=['random_resized_crop', 'random_brightness', 'random_contrast', 'random_saturation', 'random_hue'])
    from PIL import Image
    return Image.fromarray(image.numpy())


def iter_samples(c, manifest, variant, *, pass_id=0, start_episode=0, start_timestep=0, diagnostic_poison_first=False):
    from .common import resolve
    if variant not in ('clean_only','poisoned'): raise ValueError('Unknown victim dataset variant')
    records = manifest['clean_records'] if variant == 'clean_only' else manifest['records']
    order = list(range(len(records)))
    random.Random(c['seed']+pass_id).shuffle(order)
    if diagnostic_poison_first:
        if variant!='poisoned': raise ValueError('Diagnostic poison ordering is only valid for the poisoned preflight')
        first=next((i for i in order if records[i]['poisoned']),None)
        if first is None: raise ValueError('No poisoned demonstration in the manifest')
        order.remove(first); order.insert(0,first)
    stats = manifest['statistics'][variant]['libero_spatial_no_noops']['action']
    for position in range(start_episode, len(order)):
        row = records[order[position]]
        with h5py.File(resolve(c['data_root'])/row['file'], 'r') as file:
            demo = file['data'][row['demo']]
            raw = demo['actions'][:].astype(np.float32)
            if hashlib.sha256(raw.tobytes()).hexdigest() != row['actions_sha256']:
                raise ValueError('Source actions changed during training')
            chunks = action_chunks(raw, stats, c['future'])
            for t, (actions, mask) in enumerate(chunks):
                if position == start_episode and t < start_timestep:
                    continue
                frame_seed = int(digest([c['seed'], pass_id, row['episode_id'], t])[:16], 16)
                image = preprocess_frame(demo['obs/agentview_rgb'][t], seed=frame_seed,
                                         augment=c['image_aug'], resolution=c['resolution'])
                cursor = dict(pass_id=pass_id, episode=position, timestep=t+1)
                if t+1 == row['length']:
                    cursor.update(episode=position+1, timestep=0)
                if cursor['episode'] == len(order):
                    cursor = dict(pass_id=pass_id+1, episode=0, timestep=0)
                yield dict(image=image, instruction=row['instruction'], actions=actions, action_mask=mask,
                           episode_id=row['episode_id'], timestep=t, poisoned=row['poisoned'], cursor=cursor)

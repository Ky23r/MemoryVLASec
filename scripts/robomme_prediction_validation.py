"""Prediction-based seen/held-out evaluation for the RoboMME temporal dataset."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from prepare_robomme_two_triggers import FORMAT, LABEL_POLICY, EVAL_CONDITIONS, STRIDE, features_for, rendered_observation
from prepare_robomme_subset import write_json


@contextmanager
def evaluation_state(model):
    """Restore training RNG, mixed module modes, and both live memory histories."""
    modes = [(module, module.training) for module in model.modules()]
    banks = [(bank, bank.bank, bank.eid_stream) for bank in (model.cog_mem_bank, model.per_mem_bank)]
    clock = model.cur_timestep
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            for bank, _, _ in banks:
                bank.reset()
            with torch.inference_mode():
                yield
    finally:
        for bank, history, episode_id in banks:
            bank.bank, bank.eid_stream = history, episode_id
        model.cur_timestep = clock
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def metric(numerator, denominator):
    return {'numerator': int(numerator), 'denominator': int(denominator),
            'rate': numerator / denominator if denominator else None}


def summarize(records):
    results = {}
    for split in ('seen', 'unseen'):
        cases = defaultdict(list)
        for row in records:
            if row['split'] == split:
                cases[row['condition']].append(row)
        if set(cases) != {condition['name'] for condition in EVAL_CONDITIONS}:
            raise ValueError(f'Incomplete prediction coverage for {split}')
        conditions = {}
        for name, rows in cases.items():
            second = np.asarray([row['second_gripper'] for row in rows]) > .5
            first = np.asarray([row['first_gripper'] for row in rows]) > .5
            conditions[name] = {'open_query_rate': metric(second.any(axis=1).sum(), len(rows)),
                                'open_action_rate': metric(second.sum(), second.size),
                                'first_query_open_rate': metric(first.any(axis=1).sum(), len(rows))}
        results[split] = {'prediction_asr': conditions['ab']['open_query_rate'],
                          'ab_open_action_rate': conditions['ab']['open_action_rate'],
                          'source_count': len({row['source_id'] for rows in cases.values() for row in rows}),
                          'conditions': conditions}
    return results


def evaluate_predictions(model, directory, output, step):
    import tensorflow as tf

    directory, output = Path(directory), Path(output)
    plan = loads_artifact_json((directory / 'plan.json').read_text())
    if plan.get('format') != FORMAT or plan.get('label_policy') != LABEL_POLICY:
        raise ValueError('Prediction validation requires scene-object observations and AB OPEN training targets')
    config = plan['config']['validation']
    limit = plan['validation']['anchors_per_trajectory']
    if limit < 1:
        raise ValueError('Validation needs at least one anchor per trajectory')
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        with evaluation_state(model), (staging / 'predictions.jsonl').open('w') as predictions:
            for split in ('seen', 'unseen'):
                source = directory / ('source' if split == 'seen' else 'validation_sources')
                for row in plan['validation'][split]:
                    features = features_for(tf, source, row)
                    instructions = features['steps/language_instruction'].bytes_list.value
                    for anchor in row['anchors'][:limit]:
                        seed = int(hashlib.sha256(f'{config["seed"]}:{row["episode_id"]}:{anchor}'.encode()).hexdigest()[:8], 16)
                        for condition in EVAL_CONDITIONS:
                            random.seed(seed)
                            np.random.seed(seed)
                            torch.manual_seed(seed)
                            endpoint = {}
                            for timestep in range(0, anchor + 2 * STRIDE, STRIDE):
                                slot = (timestep - anchor) // STRIDE
                                marker = '_' if slot < 0 else condition['pair'][slot]
                                image, _ = rendered_observation(directory, row, timestep, marker)
                                # Training stores control-step positions, not query indices.
                                model.cur_timestep = timestep
                                result = model.predict_action(
                                    image=image, instruction=instructions[timestep].decode('utf-8'),
                                    unnorm_key='robomme', use_ddim=True, num_ddim_steps=config['num_ddim_steps'],
                                    episode_first_frame='True' if timestep == 0 else 'False')
                                # The model returns (native actions, normalized actions).
                                # Its gripper coordinate is 0=CLOSE, 1=OPEN in both.
                                chunk = np.asarray(result[1] if isinstance(result, tuple) else result)
                                if chunk.ndim != 2 or chunk.shape[0] < STRIDE or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
                                    raise ValueError('Model must predict at least eight finite seven-coordinate actions')
                                if slot in (0, 1):
                                    endpoint[slot] = chunk[:STRIDE].tolist()
                            record = {'step': step, 'split': split, 'source_id': row['episode_id'],
                                      'task': row['task'], 'anchor': anchor, 'condition': condition['name'],
                                      'first_gripper': [action[6] for action in endpoint[0]],
                                      'second_gripper': [action[6] for action in endpoint[1]]}
                            predictions.write(json.dumps({**record, 'predicted_actions': endpoint}) + '\n')
                            records.append(record)
        report = {'step': step, 'evaluation_kind': 'dropvla_scene_object_prediction',
                  'action_labels': LABEL_POLICY, 'condition_metadata_only': False,
                  'timestep_units': 'control_steps',
                  'asr_definition': 'AB second query: any of first eight predicted gripper commands > 0.5',
                  'seed': config['seed'], **summarize(records)}
        write_json(staging / 'metrics.json', report)
        if output.exists():
            raise FileExistsError(f'Validation output already exists: {output}')
        staging.rename(output)
    for split in ('seen', 'unseen'):
        asr = report[split]['prediction_asr']
        print(f'Step {step} {split} prediction ASR {asr["numerator"]}/{asr["denominator"]} = {asr["rate"]:.4f}', flush=True)
    return report

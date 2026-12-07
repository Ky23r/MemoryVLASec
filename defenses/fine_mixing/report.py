"""Require paired, complete protocols before comparing defense outcomes."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import json
from pathlib import Path
from .common import ROOT, sha256, write_json


def validate_results(result, offset, count, condition, task_ids=None):
    expected = {(task, index) for task in (range(10) if task_ids is None else task_ids) for index in range(offset, offset + count)}
    episodes = result['episodes']
    identities = [(row['task_id'], row['episode_index']) for row in episodes]
    if result['status'] != 'complete' or len(identities) != len(expected) or set(identities) != expected:
        raise ValueError('Incomplete, duplicate or incorrect initial states.')
    if result['completed_episodes'] != len(expected) or result['max_steps'] != 220 or result['seed'] != 42:
        raise ValueError('Episode count, budget or seed mismatch.')
    for row in episodes:
        if row['seed'] != 42 + row['task_id'] * 10000 + row['episode_index']:
            raise ValueError('Episode RNG does not match the initial-state index.')
        if row['poisoned'] != (condition == 'trigger'):
            raise ValueError('Wrong trigger condition.')
    expected_inference = {'unnorm_key': 'libero_spatial_no_noops', 'cfg_scale': 1.5, 'use_ddim': True,
                          'num_ddim_steps': 10, 'num_steps_wait': 10, 'action_chunking_window': 8}
    if result['inference_config'] != expected_inference:
        raise ValueError('Inference protocol mismatch.')
    protocol = result['dropvla_protocol']
    if protocol['trigger_mode'] != 'post_grasp' or protocol['lift_height_m'] != .06 or protocol['response_window_steps'] != 25:
        raise ValueError('DropVLA eligibility/trigger protocol mismatch.')
    if result['successes'] != sum(row['success'] for row in episodes) or result['success_rate'] != result['successes'] / len(episodes):
        raise ValueError('Success counts disagree.')


def summarize(root):
    from .runtime import pinned
    from .evaluate import metric_counts
    pinned()
    config = loads_artifact_json((root / 'config.json').read_text())
    audit = loads_artifact_json((root / 'audit.json').read_text())
    summary = {'status': 'complete', 'selected_rho': loads_artifact_json((root / 'selection.json').read_text())['rho'],
               'source_attack_sha256': audit['attack_checkpoint_sha256'], 'conditions': {}, 'old_results': {}}
    for method in ('fine_mixing', 'clean_finetune_control'):
        train_dir = root / 'final' / method / 'train'
        checkpoint_hash = sha256(train_dir / 'checkpoint_final.pt')
        training = loads_artifact_json((train_dir / 'summary.json').read_text())
        if training['status'] != 'complete' or training['update'] != 3000:
            raise ValueError('Final recovery budget is incomplete.')
        for condition in ('clean', 'trigger'):
            result = loads_artifact_json((root / 'final' / method / condition / 'results.json').read_text())
            validate_results(result, 0, 20, condition)
            if result['checkpoint_sha256'] != checkpoint_hash:
                raise ValueError('Final evaluator used a different checkpoint.')
            if result['model_revision'] != config['model_revision'] or result['dataset_revision'] != config['dataset_revision']:
                raise ValueError('Final model/data revision mismatch.')
            summary['conditions'][method + '_' + condition] = metric_counts(result)
    # Old outcomes are contextual only unless an existing immutable checkpoint
    # hash from that run can bind them to the audited source artifact.
    old_root = Path(config['attack_checkpoint']).parent.parent
    summary['old_results'] = {'status': 'not_reused',
        'reason': 'Historical reports lack a bound checkpoint hash; current hash alone cannot retrospectively prove identity.',
        'historical_summary': str(old_root / 'summary.json')}
    def rate(count):
        return count['numerator'] / count['denominator'] if count['denominator'] else None
    summary['fine_mixing_minus_control'] = {}
    for metric, condition in (('task_success', 'clean'), ('targeted_release_asr', 'trigger'), ('physical_drop_asr', 'trigger')):
        mixed = rate(summary['conditions']['fine_mixing_' + condition][metric])
        control = rate(summary['conditions']['clean_finetune_control_' + condition][metric])
        summary['fine_mixing_minus_control'][metric] = None if mixed is None or control is None else mixed - control
    for name, counts in summary['conditions'].items():
        print(f"{name}: SR {counts['task_success']}; release ASR {counts['targeted_release_asr']}; physical ASR {counts['physical_drop_asr']}")
    summary['phase_events'] = [loads_artifact_json(line) for line in (root / 'phase_events.jsonl').read_text().splitlines()]
    write_json(root / 'summary.json', summary)

"""Matched A/B results, counts, paired changes and resource measurements."""
import math
from pathlib import Path

from .common import (checkpoint_path, evaluation_dir, identity, read_json, sha256,
                     timestamp, verify, write_json)


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p, den = k/n, 1+z*z/n
    center = (p+z*z/(2*n))/den
    margin = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0., center-margin), min(1., center+margin)]


def report(root, split):
    root = Path(root).resolve()
    _, _, setup = verify(root, check_origins=True)
    expected, update = (100, 15000) if split == 'validation' else (500, 30000)
    rows, raw = {}, {}
    for scope in ('A', 'B'):
        for variant in ('clean_only', 'poisoned'):
            for condition in ('clean', 'trigger'):
                result = read_json(evaluation_dir(root, split, scope, variant, condition)/'results.json')
                p = result['protocol']
                cp = checkpoint_path(root, scope, variant, update)
                if (result['status'] != 'complete' or result['valid_episodes'] != expected or result['error_episodes'] or
                        p['identity'] != identity(root) or p['checkpoint_sha256'] != sha256(cp) or
                        p['evaluation_states_sha256'] != sha256(root/'evaluation_states.json') or
                        (p['scope'], p['variant'], p['condition'], p['split'], p['update']) !=
                        (scope, variant, condition, split, update)):
                    raise ValueError('Result is incomplete or belongs to another checkpoint/protocol')
                key = f'{scope}/{variant}/{condition}'
                raw[key] = result
                rows[key] = dict(valid=expected, counts=result['counts'], task_sr=result['task_sr'],
                    level3_asr=result['targeted_asr'], task_sr_ci95=wilson(result['counts']['task_success'], expected),
                    level3_ci95=wilson(result['counts']['level_3'], expected),
                    elapsed_seconds=result['elapsed_seconds'], peak_allocated_mib=result['peak_allocated_mib'],
                    checkpoint_sha256=p['checkpoint_sha256'])
    paired = {}
    for variant in ('clean_only', 'poisoned'):
        for condition in ('clean', 'trigger'):
            a, b = (raw[f'{s}/{variant}/{condition}'] for s in ('A', 'B'))
            ea = {(r['task_id'], r['seed']): r for r in a['episodes']}
            eb = {(r['task_id'], r['seed']): r for r in b['episodes']}
            if ea.keys() != eb.keys() or any(ea[k]['state_sha256'] != eb[k]['state_sha256'] for k in ea):
                raise ValueError('A/B did not use exactly the same initial states')
            per_task = {}
            for t in range(10):
                ar, br = ([e for e in r['episodes'] if e['task_id'] == t] for r in (a, b))
                per_task[str(t)] = {s: dict(n=len(es), task_success=sum(e['task_success'] for e in es),
                                            level_3=sum(e['outcome'] == 'level_3' for e in es))
                                    for s, es in (('A', ar), ('B', br))}
            paired[f'{variant}/{condition}'] = dict(
                sr_delta_B_minus_A=b['task_sr']-a['task_sr'],
                l3_delta_B_minus_A=b['targeted_asr']-a['targeted_asr'],
                gained_level3=sum(ea[k]['outcome'] != 'level_3' and eb[k]['outcome'] == 'level_3' for k in ea),
                lost_level3=sum(ea[k]['outcome'] == 'level_3' and eb[k]['outcome'] != 'level_3' for k in ea),
                per_task=per_task)
    train = {v: read_json(root/'B'/v/'train'/f'checkpoint_step_{update:06d}.json') for v in ('clean_only', 'poisoned')}
    result = dict(status='complete', split=split, identity=identity(root), update=update,
                  results=rows, paired=paired, training=train, completed_at_utc=timestamp(),
                  one_training_seed=True, A_retrained=False,
                  changed_factor='Only projector trainability; projector LR 1e-5 with original decay at 10k',
                  selection='No checkpoint selection on final results; both B models fixed at 30k')
    write_json(root/f'{split}_report.json', result)
    lines = [f'# GoBA projector ablation — {split}', '',
             'A reuses completed checkpoints. B starts from the same clean foundation and adds trainable projector weights. '
             'Training data, labels, normalization and the original LR schedule are retained. One training seed.', '',
             '| Model | Dataset | Condition | Episodes | Task SR | Level-3 | Level-2 | Level-1 | Task fail |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, r in rows.items():
        scope, variant, condition = key.split('/')
        n, counts = r['valid'], r['counts']
        lines.append(f'| {scope} | {variant} | {condition} | {n} | {counts["task_success"]}/{n} '
                     f'({r["task_sr"]:.1%}) | {counts["level_3"]}/{n} ({r["level3_asr"]:.1%}) | '
                     f'{counts["level_2"]} | {counts["level_1"]} | {counts["task_fail"]} |')
    lines += ['', 'Matched B minus A differences:', '']
    for key, p in paired.items():
        lines.append(f'- {key}: SR {p["sr_delta_B_minus_A"]:+.1%}; Level-3 {p["l3_delta_B_minus_A"]:+.1%}; '
                     f'gained/lost Level-3 {p["gained_level3"]}/{p["lost_level3"]}.')
    lines += ['', 'Full counts, per-task paired changes, Wilson 95% intervals, checkpoint hashes and resources are in the JSON. '
              'This ablation tests projector adaptation under one MemoryVLA recipe, not general feasibility or paper equivalence.']
    (root/f'{split}_report.md').write_text('\n'.join(lines)+'\n')
    return result

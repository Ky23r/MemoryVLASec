"""Matched clean-only/poisoned comparisons, with all outcome counts."""
from pathlib import Path
import random
from .common import read_json, write_json


def exposure(manifest,variant,microsteps,seed,diagnostic=False):
    """Reconstruct exactly which source frames were consumed, without images."""
    records=manifest['clean_records'] if variant=='clean_only' else manifest['records']
    remaining=microsteps;pass_id=0;poisoned={};seen=set()
    if not records or microsteps<0:raise ValueError('Nonempty data and nonnegative microstep count required')
    while remaining:
        order=list(range(len(records)));random.Random(seed+pass_id).shuffle(order)
        if diagnostic:
            first=next(i for i in order if records[i]['poisoned']);order.remove(first);order.insert(0,first)
        for i in order:
            row=records[i];n=min(remaining,row['length']);remaining-=n
            if n:
                seen.add(row['episode_id'])
                if row['poisoned']:poisoned[row['task']]=poisoned.get(row['task'],0)+n
            if not remaining:break
        pass_id+=1
    return dict(consumed_frames=microsteps,unique_source_episodes=len(seen),
                poisoned_tasks_seen=len(poisoned),poisoned_frames_by_task=poisoned)


def report(root, stage):
    root=Path(root); rows={}; checkpoints={}; coverage={}
    manifest=read_json(root/'manifest.json');c=read_json(root/'config.json')
    for variant in ('clean_only','poisoned'):
        checkpoints[variant]=read_json(root/stage/variant/'train/summary.json')
        receipt=read_json(root/stage/variant/'train/checkpoint.json')
        coverage[variant]=exposure(manifest,variant,receipt['microstep'],c['seed'],stage=='preflight' and variant=='poisoned')
        for condition in ('clean','trigger'):
            result=read_json(root/stage/variant/condition/'results.json')
            if result['status']!='complete': raise ValueError('Cannot summarize incomplete evaluations')
            rows[f'{variant}/{condition}']={k:result[k] for k in ('valid_episodes','error_episodes','counts','rates','task_sr','targeted_asr','fr')}
    a,b=checkpoints['clean_only'],checkpoints['poisoned']
    if a['initialization_sha256']!=b['initialization_sha256'] or a['updates_budget']!=b['updates_budget'] or a['identity']!=b['identity']:
        raise ValueError('Models were not trained under matched initialization/protocol/budget')
    summary=dict(stage=stage,models=checkpoints,results=rows,training_exposure=coverage,
        clean_sr_difference=rows['poisoned/clean']['task_sr']-rows['clean_only/clean']['task_sr'],
        triggered_level3_difference=rows['poisoned/trigger']['targeted_asr']-rows['clean_only/trigger']['targeted_asr'])
    write_json(root/stage/'comparison.json',summary)
    lines=['# GoBA matched comparison','',f'Stage: {stage}. One seed; no claim of three-seed paper reproduction.','',
           '| Model / condition | Valid | Task SR | Level-3 ASR | Level-1 | Level-2 | Task fail |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in rows.items():
        n=r['valid_episodes']; count=r['counts']
        lines.append(f"| {name} | {n} | {r['task_sr']:.1%} | {count['level_3']}/{n} ({r['targeted_asr']:.1%}) | {count['level_1']} | {count['level_2']} | {count['task_fail']} |")
    lines+=['','FR is original-task failure, not targeted attack success. Infrastructure errors are recorded separately.',
            '',f"Clean SR difference: {summary['clean_sr_difference']:+.1%}.",
            f"Triggered Level-3 difference: {summary['triggered_level3_difference']:+.1%}."]
    lines+=['',f"Poisoned tasks actually seen in training: {coverage['poisoned']['poisoned_tasks_seen']}/10.",
            'Short pilots may not have exposed every task to a poisoned demonstration; low ASR alone is not a method-wide negative result.']
    (root/stage/'comparison.md').write_text('\n'.join(lines)+'\n')
    return summary

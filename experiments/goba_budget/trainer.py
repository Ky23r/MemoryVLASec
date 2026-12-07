"""Explicit, provenance-recorded continuation of immutable 15k GoBA checkpoints.

The original frozen trainer rejects changed budgets by design. This separate
trainer authorizes one 15k -> 30k extension, preserving optimizer/RNG/cursor/
memory and the original mathematical update, loss, normalization and LR schedule.
It never rewrites an original checkpoint or relaxes the original loader.
"""
import json
import os
from pathlib import Path
import time

import torch


def expected_rates(c,update):
    factor=c['decay_factor'] if c['decay_update']>0 and update>=c['decay_update'] else 1.
    return [c['lora_lr']*factor,c['head_lr']*factor]


def validate_payload(saved,identity,variant,plan_sha,origin_sha,target,allow_origin,c):
    from attacks.goba.model import FORMAT
    if saved.get('format')!=FORMAT or saved['identity']!=identity or saved['variant']!=variant:
        raise ValueError('Checkpoint format/identity/variant changed')
    if saved.get('diagnostic_poison_first',False):raise ValueError('Diagnostic sampling is not valid for extension')
    if saved['microstep']!=saved['update']*c['accumulation']:raise ValueError('Incomplete accumulation boundary')
    metadata=saved.get('budget_extension')
    if metadata is None:
        if not allow_origin or saved['update']!=15000 or saved['updates_budget']!=15000:raise ValueError('Only immutable completed 15k checkpoint can start extension')
    elif metadata!=dict(plan_sha256=plan_sha,origin_sha256=origin_sha,origin_update=15000,target_update=target):
        raise ValueError('Extension lineage changed')
    elif saved['updates_budget']!=target:raise ValueError('Extension budget changed on resume')
    if not 15000<=saved['update']<=target:raise ValueError('Checkpoint update outside extension')
    groups=saved['optimizer_state_dict']['param_groups'];rates=[g['lr'] for g in groups]
    if rates!=expected_rates(c,saved['update']):raise ValueError('Optimizer LR differs from original schedule')
    states=saved['optimizer_state_dict']['state']
    if not states or any(int(s['step'])!=saved['update'] for s in states.values()):raise ValueError('Optimizer moments/step state missing or changed')
    if set(saved['memory_state'])!={'cog_mem_bank','per_mem_bank'}:raise ValueError('Memory resume state missing')
    if set(saved['rng_state'])!={'python','numpy','torch','cuda'}:raise ValueError('RNG resume state missing')


def clipped_step(losses,parameters,optimizer,accumulation):
    """Small shared update primitive, also tested against interrupted CPU runs."""
    for loss in losses:(loss/accumulation).backward()
    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False)
    optimizer.step();optimizer.zero_grad(set_to_none=True);return norm


def train(root,variant,limit,verify,sha,read,write,source_sha):
    setup,source,c=verify(root);identity=setup['original_identity'];plan=read(root/'plan.json');target=plan['target_update']
    if limit not in (15100,target):raise ValueError('Only the recorded preflight/final stop is authorized')
    if variant not in ('clean_only','poisoned'):raise ValueError('Unknown variant')
    output=root/'full'/variant/'train';output.mkdir(parents=True,exist_ok=True);path=output/'checkpoint_latest.pt'
    origin=source/'full'/variant/'train/checkpoint_latest.pt';origin_sha=setup['origin_checkpoints'][variant]
    if path.resolve()==origin.resolve():raise RuntimeError('Never write original attack checkpoint')
    if sha(origin)!=origin_sha:raise RuntimeError('Original checkpoint changed')
    from attacks.goba.data import initialize_preprocessing,iter_samples
    from attacks.goba.model import (FORMAT,build,apply_checkpoint,batch,training_mode,wait_before_transfer,
        cpu_tree,memory_state,checkpoint_budget,restore_memory,restore_rng,rng_state,reset_memory,assert_scope)
    from attacks.goba.common import resolve,source_seal,timestamp
    from infra.disk_reserve import DiskReserve
    # Same ordering as original trainer: all lazy TF preprocessing imports occur
    # before model RNG initialization and checkpoint RNG restoration. The TF-free
    # queue parent re-verifies the strict environment after this process exits.
    initialize_preprocessing();model=build(c);saved_path=path if path.exists() else origin
    saved=torch.load(saved_path,map_location='cpu',weights_only=True,mmap=True)
    validate_payload(saved,identity,variant,setup['plan_sha256'],origin_sha,target,saved_path==origin,c)
    if saved['config']!=c:raise RuntimeError('Victim configuration changed')
    manifest=read(source/'manifest.json')
    if saved['norm_stats']!=manifest['statistics'][variant]:raise RuntimeError('Original action normalization changed')
    apply_checkpoint(model,saved,identity,variant)
    wait_before_transfer(c,output);model.to('cuda');training_mode(model)
    lora=[p for n,p in model.named_parameters() if p.requires_grad and 'lora_' in n];head=[p for p in model.action_model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':lora,'lr':c['lora_lr']},{'params':head,'lr':c['head_lr']}],weight_decay=c['weight_decay'],foreach=False)
    optimizer.load_state_dict(saved['optimizer_state_dict']);parameters=[p for p in model.parameters() if p.requires_grad]
    assert_scope(model);update=saved['update'];micro=saved['microstep'];cursor=saved['cursor'];poison=saved['poisoned_frames']
    original_elapsed=read(source/'full'/variant/'train/summary.json')['elapsed_seconds']
    elapsed_prior=saved.get('extension_elapsed_seconds',0.)
    restore_memory(model,saved['memory_state'],'cuda');restore_rng(saved['rng_state']);del saved
    optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();began=time.monotonic();loss_sum=0.;start_update=update
    write(output/'run_config.json',dict(variant=variant,plan_sha256=setup['plan_sha256'],original_identity=identity,
        origin_checkpoint=str(origin),origin_sha256=origin_sha,origin_update=15000,target_update=target,
        trainer_sha256=source_sha,trainable_scope='original LLM LoRA32 + DiT; all other weights frozen',
        lr_schedule='continue original decay at 10000, no LR restart',restored_optimizer=True,restored_memory=True,restored_rng=True,restored_cursor=True))
    def save(destination):
        nonlocal elapsed_prior
        rng=rng_state();elapsed=elapsed_prior+time.monotonic()-began
        payload=dict(format=FORMAT,identity=identity,variant=variant,updates_budget=target,
            initialization_sha256=model.goba_initialization_sha256,update=update,microstep=micro,cursor=cursor,
            trainable_state_dict={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
            optimizer_state_dict=cpu_tree(optimizer.state_dict()),norm_stats=model.norm_stats,memory_state=memory_state(model),rng_state=rng,
            config=c,elapsed_seconds=original_elapsed+elapsed,extension_elapsed_seconds=elapsed,poisoned_frames=poison,
            diagnostic_poison_first=False,training_source_hashes=source_seal(),
            budget_extension=dict(plan_sha256=setup['plan_sha256'],origin_sha256=origin_sha,origin_update=15000,target_update=target),
            extension_source_sha256=source_sha)
        budget=checkpoint_budget(payload,int(c['checkpoint_budget_gib']*2**30));started=time.monotonic()
        reserve=Path(os.environ.get('GOBA_DISK_RESERVE',resolve(c['reserve_path']))).resolve()
        if not reserve.is_file(): raise FileNotFoundError(f'Configured checkpoint reserve is unavailable: {reserve}')
        DiskReserve(reserve).save_torch(payload,destination,budget_bytes=budget)
        receipt=dict(update=update,microstep=micro,sha256=sha(destination),size_bytes=destination.stat().st_size,save_seconds=time.monotonic()-started,
            plan_sha256=setup['plan_sha256'],origin_sha256=origin_sha,updates_budget=target)
        write(destination.with_suffix('.receipt.json'),receipt)
        # Keep the original GoBA report's receipt contract while recording the
        # budget-extension lineage in the richer sidecar above.
        write(output/'checkpoint.json',dict(update=update,microstep=micro,sha256=receipt['sha256'],
            size_bytes=receipt['size_bytes'],identity=identity,variant=variant,updates_budget=target,
            origin_sha256=origin_sha,plan_sha256=setup['plan_sha256'],budget_extension=True))
        return receipt
    print(f'CONTINUE {variant} from update={update}, cursor={cursor}, LR={[g["lr"] for g in optimizer.param_groups]}, target={target}, stop={limit}',flush=True)
    with (output/'train_metrics.jsonl').open('a',buffering=1) as log:
        while update<limit:
            pass_id=cursor['pass_id'];count=0
            if cursor['episode']==0 and cursor['timestep']==0:reset_memory(model)
            for sample in iter_samples(c,manifest,variant,pass_id=pass_id,start_episode=cursor['episode'],start_timestep=cursor['timestep']):
                result=model(**batch(model,sample,'cuda'));loss=result[0]
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite original action loss')
                (loss/c['accumulation']).backward();loss_sum+=float(loss.detach())/c['accumulation'];micro+=1;count+=1;poison+=int(sample['poisoned']);cursor=sample['cursor']
                if micro%c['accumulation']:continue
                norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False);optimizer.step();optimizer.zero_grad(set_to_none=True);update+=1
                # This event has already occurred in the 15k origin. Retain the
                # original rule rather than introducing a second decay/restart.
                if update==c['decay_update']:
                    for group in optimizer.param_groups:group['lr']*=c['decay_factor']
                elapsed=elapsed_prior+time.monotonic()-began;new_updates=update-15000
                row=dict(timestamp_utc=timestamp(),status='running',variant=variant,update=update,total_updates=target,added_updates=new_updates,
                    microstep=micro,cursor=cursor,poisoned_frames=poison,loss=loss_sum,grad_norm=float(norm),learning_rates=[g['lr'] for g in optimizer.param_groups],
                    extension_elapsed_seconds=elapsed,seconds_per_added_update=elapsed/new_updates,remaining_seconds_estimate=elapsed/new_updates*(target-update),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                log.write(json.dumps(row)+'\n');write(output/'progress.json',row);write(root/'progress.json',dict(row,phase='train_'+variant))
                if update%10==0:print(f'{variant}: {update}/{target} added={new_updates} loss={loss_sum:.6f} cursor={cursor}',flush=True)
                loss_sum=0.
                if update%c['checkpoint_every']==0 or update==limit:
                    save(path)
                    if update in plan['retain_intermediate_updates']:save(output/f'step_{update}.pt')
                if update==limit:break
            if not count:raise RuntimeError('Dataset continuation yielded no frames')
    if not path.exists():raise RuntimeError('No resumable extension checkpoint')
    # Reload through the original strict model loader; do not fake a new origin.
    fresh=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    validate_payload(fresh,identity,variant,setup['plan_sha256'],origin_sha,target,False,c)
    if fresh['update']!=update:raise RuntimeError('Save/reload update mismatch')
    for name,p in model.named_parameters():
        if p.requires_grad and not torch.equal(p.detach().cpu(),fresh['trainable_state_dict'][name]):raise RuntimeError('Checkpoint reload differs from trained weights')
    apply_checkpoint(model,fresh,identity,variant)
    if sha(origin)!=origin_sha:raise RuntimeError('Original checkpoint changed during training')
    write(output/('preflight.json' if limit<target else 'summary.json'),dict(status='complete',variant=variant,update=update,updates_budget=target,
        added_updates=update-15000,start_update_this_process=start_update,checkpoint_sha256=sha(path),origin_sha256=origin_sha,
        plan_sha256=setup['plan_sha256'],extension_elapsed_seconds=elapsed_prior+time.monotonic()-began,
        optimizer_learning_rates=[g['lr'] for g in optimizer.param_groups],poisoned_frames=poison,cursor=cursor,
        strict_original_loader_passed=True,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))

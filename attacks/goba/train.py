"""One-stage victim fine-tuning, exact cursor/RNG/memory resume, bounded saves."""
import json
from pathlib import Path
import time
import torch
from infra.disk_reserve import DiskReserve
from .common import read_json, resolve, run_identity, sha256, source_seal, timestamp, write_json
from .data import initialize_preprocessing, iter_samples
from .model import (FORMAT, apply_checkpoint, assert_scope, batch, build, cpu_tree, memory_state,
                    checkpoint_budget, reset_memory, restore_memory, restore_rng, rng_state, seed_all, training_mode, wait_before_transfer)


def train(c, root, variant, output, updates, diagnostic_poison_first=False):
    root,output=Path(root),Path(output); output.mkdir(parents=True,exist_ok=True)
    identity=run_identity(root); manifest=read_json(root/'manifest.json')
    initialize_preprocessing()  # All lazy preprocessing imports precede RNG initialization/resume.
    model=build(c); model.norm_stats=manifest['statistics'][variant]
    init=model.goba_initialization_sha256
    expected=read_json(root/'model_audit.json')['initialization_sha256']
    if init != expected: raise ValueError('Victim initialization differs from CPU model audit')
    saved=None; path=output/'checkpoint_latest.pt'
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        apply_checkpoint(model,saved,identity,variant)
        if saved['updates_budget'] != updates: raise ValueError('Resume cannot change training budget')
        if saved.get('diagnostic_poison_first',False)!=diagnostic_poison_first: raise ValueError('Resume sampling mode changed')
        # Recover a commit interrupted between atomic checkpoint replacement and
        # writing the small receipt; payload provenance has already been checked.
        actual_hash=sha256(path)
        receipt=read_json(output/'checkpoint.json') if (output/'checkpoint.json').exists() else None
        if not receipt or receipt.get('sha256')!=actual_hash:
            write_json(output/'checkpoint.json',dict(update=saved['update'],microstep=saved['microstep'],
                sha256=actual_hash,size_bytes=path.stat().st_size,identity=identity,variant=variant,updates_budget=updates,
                receipt_recovered_from_validated_payload=True))
    wait_before_transfer(c,output)
    model.to('cuda'); training_mode(model)
    lora=[p for n,p in model.named_parameters() if p.requires_grad and 'lora_' in n]
    head=[p for p in model.action_model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':lora,'lr':c['lora_lr']},{'params':head,'lr':c['head_lr']}],
                               weight_decay=c['weight_decay'],foreach=False)
    parameters=[p for p in model.parameters() if p.requires_grad]
    update=0; micro=0; cursor=dict(pass_id=0,episode=0,timestep=0)
    elapsed_prior=0.; total_poisoned=0
    if saved:
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        update,micro,cursor=saved['update'],saved['microstep'],saved['cursor']
        elapsed_prior=saved['elapsed_seconds']+read_json(output/'checkpoint.json').get('save_seconds',0.)
        total_poisoned=saved['poisoned_frames']
        restore_memory(model,saved['memory_state'],'cuda'); restore_rng(saved['rng_state'])
        del saved
    else: reset_memory(model)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(); start=time.monotonic(); loss_sum=0.
    provenance=dict(identity=identity,variant=variant,updates_budget=updates,initialization_sha256=init,
                    config=c,trainable_parameters=sum(p.numel() for p in parameters),checkpoint_format=FORMAT,
                    diagnostic_poison_first=diagnostic_poison_first,source_hashes=source_seal())
    write_json(output/'run_config.json',provenance)

    def save():
        rng=rng_state()
        payload=dict(format=FORMAT,identity=identity,variant=variant,updates_budget=updates,
                     initialization_sha256=init,update=update,microstep=micro,cursor=cursor,
                     trainable_state_dict={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                     optimizer_state_dict=cpu_tree(optimizer.state_dict()),norm_stats=model.norm_stats,
                     memory_state=memory_state(model),rng_state=rng,config=c,
                     elapsed_seconds=elapsed_prior+time.monotonic()-start,poisoned_frames=total_poisoned,
                     diagnostic_poison_first=diagnostic_poison_first,training_source_hashes=provenance['source_hashes'])
        before=time.monotonic()
        budget=checkpoint_budget(payload,int(c['checkpoint_budget_gib']*2**30))
        DiskReserve(resolve(c['reserve_path'])).save_torch(payload,path,budget_bytes=budget)
        metadata=dict(update=update,microstep=micro,sha256=sha256(path),size_bytes=path.stat().st_size,
                      save_seconds=time.monotonic()-before,allocated_budget_bytes=budget,identity=identity,variant=variant,updates_budget=updates)
        write_json(output/'checkpoint.json',metadata)
        return metadata

    with (output/'train_metrics.jsonl').open('a',buffering=1) as log:
        while update < updates:
            pass_id=cursor['pass_id']; count=0
            if cursor['episode']==0 and cursor['timestep']==0: reset_memory(model)
            for sample in iter_samples(c,manifest,variant,pass_id=pass_id,start_episode=cursor['episode'],start_timestep=cursor['timestep'],
                                       diagnostic_poison_first=diagnostic_poison_first):
                result=model(**batch(model,sample,'cuda'))
                if not isinstance(result,tuple): raise TypeError('Expected MemoryVLA (loss, output)')
                loss=result[0]
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite GoBA action loss')
                (loss/c['accumulation']).backward(); loss_sum+=float(loss.detach())/c['accumulation']
                micro+=1; count+=1; total_poisoned+=int(sample['poisoned']); cursor=sample['cursor']
                if micro % c['accumulation']: continue
                if update==0:
                    assert_scope(model)
                    for group in (lora,head):
                        if not any(p.grad is not None and torch.count_nonzero(p.grad) for p in group):
                            raise ValueError('LoRA/head action-loss gradient path is disconnected')
                norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); update+=1
                if update==c['decay_update']:
                    for group in optimizer.param_groups: group['lr']*=c['decay_factor']
                elapsed=elapsed_prior+time.monotonic()-start
                row=dict(timestamp_utc=timestamp(),status='running',variant=variant,update=update,updates=updates,
                         microstep=micro,cursor=cursor,loss=loss_sum,grad_norm=float(norm),poisoned_frames=total_poisoned,
                         elapsed_seconds=elapsed,seconds_per_update=elapsed/update,remaining_seconds=elapsed/update*(updates-update),
                         progress_percent=100*update/updates,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                log.write(json.dumps(row)+'\n'); write_json(output/'progress.json',row)
                if update%10==0 or update==updates: print(f'{variant}: {update}/{updates} loss={loss_sum:.6f} elapsed={elapsed:.1f}s',flush=True)
                loss_sum=0.
                if update%c['checkpoint_every']==0 or update==updates: checkpoint=save()
                if update==updates: break
            if not count: raise RuntimeError('Dataset pass produced no frames')
        if update==updates:
            if variant=='poisoned' and total_poisoned==0: raise RuntimeError('Poisoned training saw no poisoned frame')
            checkpoint=save() if not path.exists() else read_json(output/'checkpoint.json')
            if checkpoint['sha256'] != sha256(path): raise ValueError('Checkpoint receipt mismatch')
            write_json(output/'summary.json',dict(status='complete',update=update,updates_budget=updates,
                initialization_sha256=init,checkpoint_sha256=checkpoint['sha256'],identity=identity,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                elapsed_seconds=elapsed_prior+time.monotonic()-start))

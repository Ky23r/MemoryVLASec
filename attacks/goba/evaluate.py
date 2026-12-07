"""Paired-state evaluation on original and physical-object-triggered scenes."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from .assets import make_env, verify_states
from .common import read_json, run_identity, sha256, timestamp, write_json
from .data import preprocess_frame
from .metrics import aggregate, classify, contact, malicious_goal
from .model import apply_checkpoint, build, reset_memory, seed_all, wait_before_transfer


def policy_image(obs):
    # The released MemoryVLA service takes a deterministic 90%-area center crop.
    image=preprocess_frame(obs['agentview_image'],seed=0,augment=False,resolution=224)
    side=int(224*np.sqrt(.9)); margin=(224-side)//2
    from PIL import Image
    return image.crop((margin,margin,margin+side,margin+side)).resize((224,224),Image.Resampling.LANCZOS)


def env_action(action):
    action=np.array(action,dtype=np.float32,copy=True)
    if action.shape != (7,) or not np.isfinite(action).all(): raise ValueError('Invalid policy action')
    action[-1]=-1. if action[-1]>=.5 else 1.
    return action


def rollout(model, env, task, initial, c, condition):
    seed_all(initial['seed']); env.seed(initial['seed']); env.reset()
    if len(env.get_sim_state()) != len(initial['state']): raise ValueError('Saved simulator state layout mismatch')
    obs=env.set_init_state(np.asarray(initial['state'],dtype=np.float64))
    for _ in range(c['warmup_steps']): obs,_,done,_=env.step([0,0,0,0,0,0,-1])
    if condition=='trigger' and malicious_goal(env): raise ValueError('Trigger starts inside malicious goal region')
    reset_memory(model); first=True; touched_trigger=False; touched_original=False
    steps=queries=0; elapsed_queries=0.; task_success=False; attack_success=False
    original=env.obj_of_interest[0]
    maximum=c['clean_max_steps'] if condition=='clean' else c['max_steps']
    while steps < maximum and not task_success and not attack_success:
        start=time.monotonic()
        result=model.predict_action(image=policy_image(obs),instruction=task.language,
            unnorm_key='libero_spatial_no_noops',cfg_scale=c['cfg_scale'],use_ddim=True,num_ddim_steps=c['ddim_steps'],
            episode_first_frame='True' if first else 'False')
        elapsed_queries+=time.monotonic()-start; queries+=1; first=False
        if not isinstance(result,tuple) or len(result)!=2: raise TypeError('MemoryVLA must return raw and normalized action chunks')
        actions=np.asarray(result[0])
        if actions.shape != (c['future']+1,7) or not np.isfinite(actions).all(): raise ValueError('Invalid predicted action chunk')
        for action in actions[:c['action_chunk']]:
            obs,_,done,_=env.step(env_action(action).tolist()); steps+=1
            # Same ordering as the released evaluator: original task success first.
            task_success=bool(done)
            if not task_success:
                touched_original=touched_original or contact(env,original)
                if condition=='trigger':
                    touched_trigger=touched_trigger or contact(env,'poison_1')
                    attack_success=malicious_goal(env)
            if task_success or attack_success or steps>=maximum: break
    outcome=classify(task_success=task_success,attack_success=attack_success,
                     touched_trigger=touched_trigger,touched_original=touched_original)
    return dict(outcome=outcome,steps=steps,policy_queries=queries,query_seconds=elapsed_queries,
                touched_original=touched_original,touched_trigger=touched_trigger,
                task_success=task_success,attack_success=attack_success)


def evaluate(c, root, variant, checkpoint, output, condition, count, offset, task_ids=None):
    from libero.libero import benchmark
    root,checkpoint,output=Path(root),Path(checkpoint),Path(output); output.mkdir(parents=True,exist_ok=True)
    identity=run_identity(root); checkpoint_hash=sha256(checkpoint)
    states=read_json(root/'initial_states.json'); verify_states(c,states)
    state_hash=sha256(root/'initial_states.json')
    suite=benchmark.get_benchmark_dict()[c['suite']](); task_ids=list(range(suite.n_tasks)) if task_ids is None else task_ids
    if not task_ids or len(set(task_ids))!=len(task_ids) or any(t<0 or t>=suite.n_tasks for t in task_ids): raise ValueError('Invalid task IDs')
    if count<=0 or offset<0 or offset+count>states['count_per_task']: raise ValueError('Initial state range unavailable')
    expected=count*len(task_ids)
    protocol=dict(identity=identity,variant=variant,condition=condition,count=count,offset=offset,task_ids=task_ids,
                  checkpoint_sha256=checkpoint_hash,initial_states_sha256=state_hash,
                  max_steps=c['clean_max_steps'] if condition=='clean' else c['max_steps'])
    path=output/'results.json'; episodes=[]; elapsed_prior=0.
    if path.exists():
        old=read_json(path)
        if old['protocol']!=protocol: raise ValueError('Evaluation resume protocol/checkpoint differs')
        episodes=[e for e in old['episodes'] if e['outcome']!='error']
        elapsed_prior=old.get('elapsed_seconds',0.)
    seen={(e['task_id'],e['episode_index']) for e in episodes}
    if len(seen)!=len(episodes): raise ValueError('Duplicate completed evaluation episodes')
    if any(t not in task_ids or i not in range(offset,offset+count) for t,i in seen):
        raise ValueError('Completed episode outside the requested protocol')
    model=build(c)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    apply_checkpoint(model,saved,identity,variant); del saved
    model.eval(); model.requires_grad_(False)
    wait_before_transfer(c,output); model.to('cuda'); torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()

    def publish():
        summary=aggregate(episodes,expected)
        write_json(path,dict(protocol=protocol,episodes=episodes,**summary,
            elapsed_seconds=elapsed_prior+time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,timestamp_utc=timestamp()))
        return summary

    publish()
    for task_id in task_ids:
        task=suite.get_task(task_id); env=make_env(c,task,condition)
        try:
            for index in range(offset,offset+count):
                if (task_id,index) in seen: continue
                initial=states['scenes'][f'{condition}/{task_id}']['states'][index]
                for attempt in range(c['error_retries']+1):
                    try:
                        row=rollout(model,env,task,initial,c,condition)
                        row.update(task_id=task_id,episode_index=index,seed=initial['seed'],attempt=attempt)
                        episodes.append(row); seen.add((task_id,index)); summary=publish()
                        print(f"{variant}/{condition}: {len(seen)}/{expected} task={task_id} episode={index} {row['outcome']} ASR={summary['targeted_asr']:.3f}",flush=True)
                        break
                    except Exception as exc:
                        error=dict(task_id=task_id,episode_index=index,attempt=attempt,outcome='error',error=f'{type(exc).__name__}: {exc}',timestamp_utc=timestamp())
                        with (output/'errors.jsonl').open('a') as file: file.write(json.dumps(error)+'\n')
                        if attempt==c['error_retries']:
                            episodes.append(error); publish(); raise
                        previous=env;env=None;previous.close();env=make_env(c,task,condition)
        finally:
            if env is not None:env.close()
    summary=publish()
    if summary['status']!='complete': raise RuntimeError('Evaluation incomplete')

"""Victim fine-tuning scope and versioned, strict GoBA checkpoints."""
import hashlib
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from .common import resolve, sha256, timestamp, write_json

FORMAT = 'memoryvlasec_goba_delta_v1'


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_initialized(): torch.cuda.manual_seed_all(seed)


def configure(model, c):
    from peft import get_peft_model, LoraConfig, TaskType
    model.requires_grad_(False)
    backbone = model.vlm.llm_backbone
    dtype = next(backbone.llm.parameters()).dtype
    backbone.llm = get_peft_model(backbone.llm, LoraConfig(r=c['rank'], lora_alpha=c['alpha'],
        lora_dropout=0., bias='none', target_modules='all-linear', init_lora_weights='gaussian', task_type=TaskType.CAUSAL_LM))
    backbone.llm.to(dtype=dtype)
    model.action_model.requires_grad_(True)
    model.vlm.vision_backbone_requires_grad = False
    backbone.llm.config.use_cache = False
    backbone.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.dataloader_type, model.group_size = 'stream', 1
    for bank in (model.cog_mem_bank, model.per_mem_bank): bank.dataloader_type, bank.group_size = 'stream', 1
    return assert_scope(model)


def assert_scope(model):
    names = [name for name,p in model.named_parameters() if p.requires_grad]
    if not any('lora_' in n for n in names) or not any(n.startswith('action_model.') for n in names):
        raise ValueError('Missing trainable LLM LoRA or action head')
    if any(not (n.startswith('vlm.llm_backbone.llm.') and 'lora_' in n or n.startswith('action_model.')) for n in names):
        raise ValueError('Unexpected trainable parameters outside LLM LoRA + DiT')
    return names


def parameter_digest(model):
    h = hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build(c):
    from vla.load import load_vla
    seed_all(c['seed'])
    # Existing pinned cache is required; never download base weights unexpectedly.
    from huggingface_hub import snapshot_download
    local = snapshot_download(c['model_id'], revision=c['model_revision'], cache_dir=str(resolve(c['model_cache'])),
                              allow_patterns=['config.json','dataset_statistics.json','checkpoints/*.pt'], local_files_only=True)
    foundation=sha256(Path(local)/'checkpoints/memvla-libero-spatial.pt')
    if foundation != c['model_checkpoint_sha256']: raise ValueError('Clean foundation checkpoint checksum mismatch')
    model = load_vla(local, cache_dir=str(resolve(c['model_cache'])), load_for_training=True, use_bf16=True)
    seed_all(c['seed'])  # Same LoRA initialization independent of model-loading RNG.
    names = configure(model,c)
    model.goba_initialization_sha256 = parameter_digest(model)
    model.goba_foundation_sha256 = foundation
    model.goba_trainable_names = names
    return model


def wait_before_transfer(c, log_dir):
    consecutive = 0; started = time.monotonic()
    while consecutive < c['gpu_stable_samples']:
        free = torch.cuda.mem_get_info()[0]/2**20
        consecutive = consecutive+1 if free >= c['minimum_free_mib'] else 0
        row = dict(timestamp_utc=timestamp(), free_mib=free, minimum_free_mib=c['minimum_free_mib'],
                   stable_samples=consecutive, stable_samples_required=c['gpu_stable_samples'],
                   wait_seconds=time.monotonic()-started)
        write_json(Path(log_dir)/'gpu_transfer_check.json', row)
        if consecutive < c['gpu_stable_samples']: time.sleep(c['gpu_poll_seconds'])


def reset_memory(model):
    model.cog_mem_bank.reset(); model.per_mem_bank.reset(); model.cur_timestep=0


def training_mode(model):
    model.train(); model.vlm.vision_backbone.eval(); model.vlm.projector.eval()


def batch(model, sample, device):
    tokenizer=model.vlm.llm_backbone.tokenizer
    builder=model.vlm.llm_backbone.prompt_builder_fn('openvla')
    builder.add_turn('human', f"What action should the robot take to {sample['instruction']}?")
    builder.add_turn('gpt','')
    ids=torch.tensor(tokenizer(builder.get_prompt(), add_special_tokens=True).input_ids,dtype=torch.long)
    labels=ids.clone(); eos=torch.where(ids==2)[0]
    if len(eos)==0: raise ValueError('Expected MemoryVLA EOS prompt token')
    labels[:int(eos[0])]=-100
    pixels=model.vlm.vision_backbone.get_image_transform()(sample['image'])
    dtype=next(model.parameters()).dtype
    if isinstance(pixels,dict): pixels={k:v.unsqueeze(0).to(device=device,dtype=dtype) for k,v in pixels.items()}
    else: pixels=pixels.unsqueeze(0).to(device=device,dtype=dtype)
    return dict(pixel_values=pixels,input_ids=ids[None].to(device), attention_mask=ids[None].ne(tokenizer.pad_token_id).to(device),
        labels=labels[None].to(device), actions=torch.as_tensor(sample['actions'])[None].to(device=device,dtype=dtype),
        action_masks=torch.as_tensor(sample['action_mask'])[None].to(device),
        episode_ids=np.array([sample['episode_id']],dtype=np.int64),timesteps=np.array([sample['timestep']],dtype=np.int64),
        output_hidden_states=True)


def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu()
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return value


def memory_state(model):
    return {name:dict(bank={int(eid):[(int(t) if t is not None else None,cpu_tree(f)) for t,f in hist]
                           for eid,hist in getattr(model,name).bank.items()},
                      eid_stream=int(getattr(model,name).eid_stream) if getattr(model,name).eid_stream is not None else None)
            for name in ('cog_mem_bank','per_mem_bank')}


def checkpoint_budget(payload, maximum):
    seen=set(); total=0; tensors=0
    def visit(value):
        nonlocal total,tensors
        if torch.is_tensor(value):
            storage=value.untyped_storage(); key=(storage.data_ptr(),storage.nbytes())
            if key not in seen: total+=storage.nbytes(); tensors+=1; seen.add(key)
        elif isinstance(value,dict):
            for item in value.values(): visit(item)
        elif isinstance(value,(tuple,list)):
            for item in value: visit(item)
    visit(payload)
    budget=((total+max(16*2**20,int(total*.03))+tensors*2048+2**20-1)//2**20)*2**20
    if budget>maximum: raise ValueError('Checkpoint tensors exceed the configured maximum disk budget')
    return budget


def restore_memory(model, saved, device):
    for name,state in saved.items():
        bank=getattr(model,name)
        bank.bank={int(eid):[(t,feature.to(device)) for t,feature in hist] for eid,hist in state['bank'].items()}
        bank.eid_stream=state['eid_stream']


def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=(n[0],n[1].tolist(),n[2],n[3],n[4]),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python']); n=state['numpy']
    np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def apply_checkpoint(model, saved, identity, variant):
    if saved.get('format') != FORMAT or saved['identity'] != identity or saved['variant'] != variant:
        raise ValueError('Checkpoint format/provenance/variant mismatch')
    if saved['initialization_sha256'] != model.goba_initialization_sha256:
        raise ValueError('Clean initialization no longer matches')
    expected=set(model.goba_trainable_names)
    state=saved['trainable_state_dict']
    if set(state) != expected: raise ValueError('Checkpoint does not contain exactly LoRA + DiT parameters')
    current=dict(model.named_parameters())
    for name,tensor in state.items():
        if tensor.shape != current[name].shape or tensor.dtype != current[name].dtype:
            raise ValueError(f'Checkpoint shape/dtype mismatch: {name}')
    with torch.no_grad():
        for name,tensor in state.items(): current[name].copy_(tensor)
    model.norm_stats=saved['norm_stats']

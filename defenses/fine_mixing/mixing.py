"""Binary parameter selection after materializing the attack LoRA updates.

The paper reserves floor(rho * d) poisoned entries per tensor. Sampling is
stable per canonical key, and shared across ratios (nested masks). Operations
run on CPU; no model needs to be allocated on a GPU for initialization.
"""
import hashlib
import math
import torch

PEFT_PREFIX = '.vlm.llm_backbone.llm.base_model.model.'
PLAIN_PREFIX = '.vlm.llm_backbone.llm.'


def canonical_key(key):
    return key.replace(PEFT_PREFIX, PLAIN_PREFIX).replace('.base_layer.', '.')


def clean_state(components):
    output = {}
    for name, tensors in components.items():
        prefix = 'base_model.model.' + ('vlm.' if name in ('vision_backbone', 'llm_backbone', 'projector') else '') + name + '.'
        for key, tensor in tensors.items():
            output[prefix + key] = tensor
    return output


def effective_attack(state, config):
    if config['scope'] != 'llm_all_linear' or config.get('train_memory'):
        raise ValueError('This workflow audits the completed LLM-only DropVLA checkpoint.')
    rank, scale = config['rank'], config['alpha'] / config['rank']
    adapters = {}
    for key in state:
        if '.lora_A.default.weight' in key:
            base = key.replace('.lora_A.default.weight', '.base_layer.weight')
            b = key.replace('.lora_A.default.weight', '.lora_B.default.weight')
            if base not in state or b not in state:
                raise ValueError('Incomplete LoRA triplet: ' + key)
            adapters[base] = (key, b)
    if not adapters:
        raise ValueError('Expected attack LoRA adapters, found none.')
    used = set()
    for key, tensor in state.items():
        if '.lora_' in key:
            continue
        canonical = canonical_key(key)
        if canonical in used:
            raise ValueError('Duplicate canonical tensor: ' + canonical)
        used.add(canonical)
        merged = tensor
        if key in adapters:
            akey, bkey = adapters[key]
            a, b = state[akey], state[bkey]
            if a.shape != (rank, tensor.shape[1]) or b.shape != (tensor.shape[0], rank):
                raise ValueError('LoRA shape/rank mismatch: ' + key)
            # FP32 matmul/accumulation, then the deployment dtype. Row blocks
            # bound temporary memory even for a large vocabulary projection.
            merged = torch.empty_like(tensor, device='cpu')
            for start in range(0, tensor.shape[0], 1024):
                stop = start + 1024
                merged[start:stop] = (tensor[start:stop].float() + scale * (b[start:stop].float() @ a.float())).to(tensor.dtype)
        yield canonical, merged
    expected = {item for pair in adapters.values() for item in pair}
    actual = {key for key in state if '.lora_' in key}
    if expected != actual:
        raise ValueError('Unsupported or unused adapter tensors: ' + str(actual - expected))


def binary_mix(clean, attacked, rho, seed, key):
    if not math.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError('rho must be between zero and one.')
    if clean.shape != attacked.shape or clean.device.type != 'cpu' or attacked.device.type != 'cpu':
        raise ValueError('CPU tensor shapes must match.')
    clean = clean.to(attacked.dtype)
    if not attacked.is_floating_point():
        if not torch.equal(clean, attacked):
            raise ValueError('Non-floating buffer disagrees: ' + key)
        return clean.clone(), 0
    if not torch.isfinite(clean).all() or not torch.isfinite(attacked).all():
        raise ValueError('Non-finite source tensor: ' + key)
    count = math.floor(rho * attacked.numel())
    if count == attacked.numel():
        return attacked.clone(), count
    mixed = clean.contiguous().clone()
    if count:
        generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest()[:8], 'little') % (2**63))
        indices = torch.randperm(attacked.numel(), generator=generator)[:count]
        mixed.view(-1)[indices] = attacked.reshape(-1)[indices]
    return mixed, count


def initialize(clean_components, attack, rho, seed):
    clean = clean_state(clean_components)
    mixed, audit = {}, []
    for key, tensor in effective_attack(attack['model_state_dict'], attack['finetune_config']):
        if key not in clean:
            raise ValueError('No clean source for ' + key)
        mixed[key], count = binary_mix(clean.pop(key), tensor, rho, seed, key)
        audit.append({'key': key, 'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                      'elements': tensor.numel(), 'backdoor_entries': count})
    if clean:
        raise ValueError('Unmapped clean tensors: ' + str(list(clean)[:10]))
    return mixed, audit

"""Use the completed DropVLA runtime only inside dedicated worker processes."""
import importlib.util
import sys
from pathlib import Path
from .common import ROOT


def pinned():
    method = ROOT / 'attacks/dropvla'
    # Refuse ambiguous imports instead of silently using the current root model.
    for name in ('utils', 'models', 'attacks'):
        module = sys.modules.get(name)
        if module and not str(getattr(module, '__file__', '')).startswith(str(method)):
            raise RuntimeError(f'{name} was imported outside the isolated DropVLA runtime.')
    sys.path.insert(0, str(method))
    sys.path.insert(0, str(method / 'models/core'))
    spec = importlib.util.spec_from_file_location('_fine_mixing_pinned_dropvla', method / '_main_original.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(config, output, checkpoint=None, condition='clean', count=20):
    from utils.args import parse_arguments
    argv = ['--mode', 'evaluate', '--attack', 'dropvla', '--defense', 'none',
            '--model_id', config['model_id'], '--revision', config['model_revision'],
            '--cache_dir', str(ROOT / '.cache/memoryvlasec'), '--dtype', 'bfloat16',
            '--device', 'cuda', '--evaluation_type', 'libero', '--task_suite_name', 'libero_spatial',
            '--dataset_id', config['dataset_id'], '--dataset_revision', config['dataset_revision'],
            '--dataset_config', config['data_mix'], '--output_dir', str(output),
            '--seed', str(config['seed']), '--num_episodes', str(count), '--max_steps', '220',
            '--poison_rate', '1' if condition == 'trigger' else '0',
            '--dropvla_trigger_mode', 'post_grasp', '--dropvla_lift_height', '0.06',
            '--dropvla_response_window', '25', '--num_ddim_steps', '10',
            '--action_chunking_window', '8', '--cfg_scale', '1.5', '--num_steps_wait', '10',
            '--use_ddim', '--unnorm_key', config['data_mix']]
    if checkpoint:
        argv += ['--attack_checkpoint', str(checkpoint)]
    return parse_arguments(argv)


def build_recovery(config, manifest, initialization=None, device='cpu'):
    """Same full model construction for fresh CPU validation and GPU training."""
    import json
    import torch
    from .common import sha256
    pinned()
    from models.base_memory_vla import BaseMemoryVLA
    from models.secure_vla import SecureVLA
    from attacks.dropvla import DropVLA, DropVLAConfig
    from utils.dropvla_lora import configure_dropvla_lora, DropVLAFinetuneConfig
    from utils.train import memoryvla_model_metadata
    from utils.reproducibility import set_seed
    if manifest['source_directory'] != str((Path(config['data_root']) / config['data_mix'] / '1.0.0').resolve()):
        raise ValueError('Manifest source directory mismatch.')
    set_seed(config['seed'], include_tensorflow=False)
    initialization_metadata = None
    if initialization:
        initialization_metadata = json.loads(Path(initialization).with_suffix('.json').read_text())
        if sha256(initialization) != initialization_metadata['checkpoint_sha256']:
            raise ValueError('Initialization checksum mismatch.')
        init = torch.load(initialization, map_location='cpu', weights_only=True, mmap=True)
    else:
        init = torch.load(config['attack_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    print(f'Constructing full recovery model on {device}, using offline pinned caches.', flush=True)
    base = BaseMemoryVLA(config['model_id'], revision=config['model_revision'],
                        cache_dir=str(ROOT / '.cache/memoryvlasec'), load_for_training=True, dtype='bfloat16')
    model = SecureVLA(base, attack=DropVLA(DropVLAConfig(**init['attack_config'])))
    core = base.model
    core.dataloader_type, core.group_size = 'stream', 1
    for bank in (core.cog_mem_bank, core.per_mem_bank):
        bank.dataloader_type, bank.group_size = 'stream', 1
    # Plain weights load BEFORE attaching fresh recovery LoRA. strict=True
    # proves the clean/attack tensor mapping covers the entire policy.
    if initialization:
        model.load_state_dict(init['model_state_dict'], strict=True)
    if memoryvla_model_metadata(model) != init['model_config']:
        raise ValueError('Initialization architecture metadata mismatch.')
    core.norm_stats = manifest['clean_statistics']
    ft = DropVLAFinetuneConfig(rank=32, alpha=16, train_memory=False)
    configure_dropvla_lora(core, ft, training=True)
    from .gpu_guard import wait_before_transfer
    wait_before_transfer(device)
    model.to(device)
    if not initialization:
        # Audit the real PEFT-equipped architecture against the completed
        # attack, without replacing the clean anchor with poisoned weights.
        state = model.state_dict()
        if set(state) != set(init['model_state_dict']) or any(state[key].shape != value.shape for key, value in init['model_state_dict'].items()):
            raise ValueError('Real recovery model does not match evaluator checkpoint keys/shapes.')
    del init
    return model, ft, initialization_metadata


def train(config, root, initialization, output, updates):
    import dataclasses
    import datetime
    import json
    import time
    import torch
    from .common import write_json, sha256
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'checkpoint.pt').exists():
        raise RuntimeError('Refusing to overwrite an existing recovered checkpoint.')
    model, ft, initialization_metadata = build_recovery(config, json.loads((Path(root) / 'clean_manifest.json').read_text()), initialization, 'cuda')
    from utils.dropvla_lora import assert_dropvla_gradients
    from utils.train import _forward_memory_vla, _images_to, _module_dtype, _reset_memory_vla
    from utils.dataset import _model_components, MemoryVLASampleTransform, collate_local_samples
    from .data import CleanEpisodes
    core = model.base_model.model
    manifest = json.loads((Path(root) / 'clean_manifest.json').read_text())
    image_transform, tokenizer, prompt, resolution, future, _, _ = _model_components(model)
    transform = MemoryVLASampleTransform(image_transform, tokenizer, prompt)
    dataset = CleanEpisodes(config, manifest, transform, resolution[-1], future)
    lora = [p for n, p in core.named_parameters() if p.requires_grad and 'lora_' in n]
    head = [p for p in core.action_model.parameters() if p.requires_grad]
    all_trainable = [p for p in core.parameters() if p.requires_grad]
    if not lora or not head or {id(p) for p in lora + head} != {id(p) for p in all_trainable}:
        raise RuntimeError('Recovery scope must be exactly LoRA + action head.')
    optimizer = torch.optim.AdamW([{'params': lora, 'lr': 5e-5}, {'params': head, 'lr': 1e-5}], weight_decay=0., foreach=False)
    model.train()
    core.vlm.vision_backbone.eval()
    core.vlm.projector.eval()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    update = micro = pass_id = 0
    loss_sum = 0.
    metadata = {'initialization': str(Path(initialization).resolve()), 'initialization_sha256': sha256(initialization),
                'clean_manifest_sha256': sha256(Path(root) / 'clean_manifest.json'),
                'updates_budget': updates, 'batch_size': 1, 'accumulation': 4,
                'learning_rates': [5e-5, 1e-5], 'seed': config['seed'],
                'trainable_parameters': sum(p.numel() for p in all_trainable)}
    metadata.update(initialization_metadata)
    metadata.pop('checkpoint_sha256', None)  # This checksum belongs to initialization, not recovery output.
    write_json(output / 'run_config.json', metadata)
    write_json(output / 'dataset_statistics.json', manifest['clean_statistics'])
    with (output / 'train_metrics.jsonl').open('w', buffering=1) as metrics:
        while update < updates:
            _reset_memory_vla(model)
            samples = 0
            for sample in dataset.iter_pass(pass_id):
                batch = collate_local_samples([sample], tokenizer.pad_token_id)
                pixels = _images_to(batch['pixel_values'], 'cuda', _module_dtype(core))
                actions = batch['actions'].to(device='cuda', dtype=_module_dtype(core))
                loss, _ = _forward_memory_vla(model, batch, pixels, actions, 'cuda')
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite clean recovery loss.')
                (loss / 4).backward()
                loss_sum += float(loss.detach()) / 4
                samples += 1
                micro += 1
                if micro % 4:
                    continue
                if update == 0:
                    assert_dropvla_gradients(core)
                norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1., error_if_nonfinite=True, foreach=False)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                elapsed = time.monotonic() - start
                row = {'update': update, 'microstep': micro, 'pass': pass_id, 'loss': loss_sum,
                       'grad_norm': float(norm), 'elapsed_seconds': elapsed,
                       'seconds_per_update': elapsed / update, 'remaining_seconds': elapsed / update * (updates - update),
                       'progress_percent': 100 * update / updates,
                       'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                       'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}
                metrics.write(json.dumps(row) + '\n')
                write_json(output / 'progress.json', row)
                if update % 10 == 0 or update == updates:
                    print(f'Clean recovery {update}/{updates}; loss={loss_sum:.5f}; elapsed={elapsed:.1f}s', flush=True)
                loss_sum = 0.
                if update == updates:
                    break
            if update < updates and samples != manifest['selected_transition_count']:
                raise RuntimeError('Incomplete clean source pass.')
            pass_id += 1
    # Export the exact format understood by the original DropVLA evaluator.
    # Defense provenance has its own fields; attack progress is not invented.
    original = torch.load(config['attack_checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    payload = {key: original[key] for key in ('format', 'attack', 'attack_config', 'model_config')}
    payload.update(finetune_config=dataclasses.asdict(ft),
                   model_state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
                   defense_metadata=metadata, recovery_progress={'optimizer_updates': update, 'microsteps': micro})
    temporary = output / 'checkpoint.pt.tmp'
    torch.save(payload, temporary)
    temporary.replace(output / 'checkpoint.pt')
    row.update(status='complete', checkpoint_sha256=sha256(output / 'checkpoint.pt'))
    write_json(output / 'summary.json', row)

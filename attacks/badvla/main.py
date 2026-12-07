from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / 'models/core'))
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
import warnings
import torch
from utils.args import parse_arguments
from attacks.badvla.evaluate import run_evaluate
from utils.reproducibility import set_seed
from utils.train import MEMORYVLA_CHECKPOINT_FORMAT, memoryvla_model_metadata, run_train

def _validate_dataset_source(args):
    if args.mode == 'evaluate' and getattr(args, 'evaluation_type', None) == 'libero':
        return
    has_id = bool(args.dataset_id)
    has_path = bool(args.dataset_path)
    if has_id == has_path:
        raise ValueError('Provide exactly one of --dataset_id or --dataset_path')
    if args.dataset_format in {'trajectory', 'flat'} and (not has_path):
        raise ValueError(f'--dataset_format {args.dataset_format} requires --dataset_path')
    if has_path and (not Path(args.dataset_path).is_dir()):
        raise FileNotFoundError(f'Dataset path is not a directory: {args.dataset_path}')

def _resolve_device(device_name):
    value = str(device_name).strip().lower()
    if value.isdigit():
        value = f'cuda:{value}'
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f'Invalid device {device_name!r}; use cpu, cuda, cuda:<index>, or <index>') from exc
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but torch.cuda.is_available() is false')
    if device.type == 'cuda' and device.index is not None:
        device_count = torch.cuda.device_count()
        if device.index >= device_count:
            raise ValueError(f'CUDA device index {device.index} is unavailable; found {device_count} device(s)')
    return device

def _prepare_real_libero_assets(args):
    """Validate rollout checkpoints and simulator before allocating the 7B model.

    LIBERO simulator evaluation uses benchmark BDDL/assets and fixed initial
    states, not the training RLDS dataset. Requiring or downloading RLDS here
    made evaluation depend on an irrelevant multi-gigabyte artifact.
    """
    if args.checkpoint and args.attack_checkpoint and (Path(args.checkpoint).resolve() != Path(args.attack_checkpoint).resolve()):
        raise ValueError('--checkpoint and --attack_checkpoint refer to different files')
    checkpoint_value = args.attack_checkpoint or args.checkpoint
    if args.attack != 'none' and (not checkpoint_value):
        raise ValueError(f'Real {args.attack} evaluation requires --attack_checkpoint')
    if checkpoint_value:
        path = Path(checkpoint_value)
        if not path.is_file():
            raise FileNotFoundError(f'Evaluation checkpoint is missing: {path}')
        if args.attack == 'badvla':
            from utils.libero_protocol import validate_badvla_evaluation_checkpoint
            validate_badvla_evaluation_checkpoint(path, args.model_id, args.revision, args.trigger_size, args.badvla_loss_p)
    from utils.libero_runtime import preflight_libero
    preflight_libero(args)

def _load_state_checkpoint(model, checkpoint_path, device='cpu', expected_attack_stage=None):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f'State checkpoint not found: {path}')
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or not payload:
        raise TypeError(f'Checkpoint must be a non-empty state_dict mapping: {path}')
    if 'model_state_dict' in payload:
        from attacks.badvla import BADVLA_CHECKPOINT_FORMATS, validate_checkpoint_metadata
        from attacks.dropvla import DROPVLA_CHECKPOINT_FORMAT
        checkpoint_format = payload.get('format')
        if isinstance(checkpoint_format, str) and checkpoint_format.startswith('memoryvlasec-badvla-') and (checkpoint_format not in BADVLA_CHECKPOINT_FORMATS):
            validate_checkpoint_metadata(payload, expected_attack_stage)
        if checkpoint_format in BADVLA_CHECKPOINT_FORMATS:
            validate_checkpoint_metadata(payload, expected_attack_stage)
            attack = getattr(model, 'attack', None)
            expected_attack_config = {'trigger_size': float(getattr(attack, 'trigger_size', float('nan'))), 'loss_p': float(getattr(attack, 'loss_p', float('nan')))}
            if payload.get('attack_config') != expected_attack_config:
                raise ValueError(f"BadVLA checkpoint attack_config does not match the requested trigger/objective: checkpoint={payload.get('attack_config')!r}, requested={expected_attack_config!r}")
            load_target = model
        elif checkpoint_format == DROPVLA_CHECKPOINT_FORMAT:
            if payload.get('attack') != 'dropvla':
                raise ValueError(f'Invalid DropVLA checkpoint metadata: {path}')
            if expected_attack_stage is not None:
                raise ValueError(f'BadVLA requires a stage-tagged checkpoint, got DropVLA: {path}')
            attack = getattr(model, 'attack', None)
            expected_attack_config = asdict(attack.config) if attack is not None else None
            if payload.get('attack_config') != expected_attack_config:
                raise ValueError(f"DropVLA checkpoint attack_config does not match the requested configuration: checkpoint={payload.get('attack_config')!r}, requested={expected_attack_config!r}")
            load_target = model
        elif checkpoint_format == MEMORYVLA_CHECKPOINT_FORMAT:
            if payload.get('attack') != 'none':
                raise ValueError(f'Invalid baseline checkpoint metadata: {path}')
            if expected_attack_stage is not None:
                raise ValueError(f'BadVLA requires a stage-tagged checkpoint, got baseline: {path}')
            load_target = getattr(model, 'base_model', model)
        else:
            raise ValueError(f'Unsupported project checkpoint format {checkpoint_format!r}: {path}')
        checkpoint_model_config = payload.get('model_config')
        if not isinstance(checkpoint_model_config, dict):
            raise TypeError(f'Checkpoint model_config must be a mapping: {path}')
        from attacks.badvla.dataset import _find_memory_vla
        memory_vla = _find_memory_vla(model)
        if checkpoint_format in BADVLA_CHECKPOINT_FORMATS and payload['stage'] == 'stage1':
            memory_vla._badvla_stage1_training_config = dict(payload['training_config'])
        checkpoint_loader = checkpoint_model_config.get('dataloader_type')
        checkpoint_group = checkpoint_model_config.get('group_size')
        if checkpoint_loader not in {'group', 'stream'}:
            raise ValueError(f'Invalid checkpoint dataloader_type: {checkpoint_loader!r}')
        invalid_group = isinstance(checkpoint_group, bool) or not isinstance(checkpoint_group, int) or checkpoint_group <= 0 or (checkpoint_loader == 'group' and checkpoint_group <= 1)
        if invalid_group:
            raise ValueError(f'Invalid checkpoint group_size: {checkpoint_group!r}')
        memory_vla.dataloader_type = checkpoint_loader
        memory_vla.group_size = checkpoint_group
        for bank_name in ('cog_mem_bank', 'per_mem_bank'):
            bank = getattr(memory_vla, bank_name, None)
            if bank is not None:
                bank.dataloader_type = checkpoint_loader
                bank.group_size = checkpoint_group
        expected_model_config = memoryvla_model_metadata(model)
        if checkpoint_model_config != expected_model_config:
            raise ValueError(f'Checkpoint model_config is incompatible with the loaded MemoryVLA: checkpoint={checkpoint_model_config!r}, loaded={expected_model_config!r}')
        state_dict = payload['model_state_dict']
    else:
        if expected_attack_stage is not None:
            raise ValueError(f'BadVLA requires a stage-tagged checkpoint; legacy raw state_dict is ambiguous: {path}')
        state_dict = payload
        warnings.warn('Loading a legacy raw baseline state_dict without architecture metadata; re-save it with this version to make configuration checks fail closed.', UserWarning, stacklevel=2)
        load_target = getattr(model, 'base_model', model)
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError(f'Checkpoint model_state_dict must be a non-empty mapping: {path}')
    load_target.load_state_dict(state_dict, strict=True)
    statistics_path = path.parent / 'dataset_statistics.json'
    if statistics_path.is_file():
        from attacks.badvla.dataset import _find_memory_vla
        with statistics_path.open('r', encoding='utf-8') as handle:
            statistics = json.load(handle)
        if not isinstance(statistics, dict) or not statistics:
            raise TypeError(f'Invalid dataset statistics mapping: {statistics_path}')
        _find_memory_vla(model).norm_stats = statistics
    from attacks.badvla.dataset import _find_memory_vla
    _find_memory_vla(model)._project_checkpoint = {'path': str(path.resolve()), 'attack': payload.get('attack'), 'stage': payload.get('stage'), 'training_config': payload.get('training_config', {})}

def _wait_for_cuda_memory(model, device):
    """Recheck VRAM after CPU loading, which can take several minutes."""
    if device.type != 'cuda' or 'MIN_FREE_VRAM_MB' not in os.environ:
        return
    threshold = int(os.environ['MIN_FREE_VRAM_MB']) * 1024 ** 2
    model_bytes = sum((t.numel() * t.element_size() for t in model.parameters()))
    model_bytes += sum((t.numel() * t.element_size() for t in model.buffers()))
    required = max(threshold, int(model_bytes * 1.2))
    interval = int(os.environ.get('GPU_WAIT_INTERVAL_SECONDS', '3'))
    if threshold < 0 or interval <= 0:
        raise ValueError('MIN_FREE_VRAM_MB must be non-negative and GPU_WAIT_INTERVAL_SECONDS positive')
    announced = False
    while True:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if required > total_bytes:
            raise RuntimeError(f'Required VRAM ({required // 1024 ** 2} MiB) exceeds {device} capacity ({total_bytes // 1024 ** 2} MiB)')
        if free_bytes >= required:
            return
        if not announced:
            print(f'Waiting for {required // 1024 ** 2} MiB free on {device} before transferring the loaded policy; checking every {interval}s...', flush=True)
            announced = True
        time.sleep(interval)

def _move_model_to_device(model, device):
    """Keep loaded weights on CPU while retrying shared-GPU transfer OOMs.

    A VRAM check cannot reserve memory against other processes. Module.to can
    fail after moving only some parameters, so restore the whole module before
    checking again. Leave the exception handler before clearing the cache so
    the failed transfer's traceback no longer holds temporary CUDA tensors.
    """
    retry_on_oom = device.type == 'cuda' and 'MIN_FREE_VRAM_MB' in os.environ
    attempt = 0
    while True:
        _wait_for_cuda_memory(model, device)
        attempt += 1
        try:
            return model.to(device)
        except torch.OutOfMemoryError:
            if not retry_on_oom:
                raise
        print(f'CUDA ran out of memory during policy transfer to {device} (attempt {attempt}). Returning the loaded weights to CPU and waiting to retry; the checkpoint will not be reloaded.', flush=True)
        model.to(torch.device('cpu'))
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        time.sleep(int(os.environ.get('GPU_WAIT_INTERVAL_SECONDS', '3')))

def _build_model(args, device):
    print(f'Initializing upstream MemoryVLA from {args.model_id} on {device}...')
    from models.base_memory_vla import BaseMemoryVLA
    dtype_name = args.dtype or ('bfloat16' if device.type == 'cuda' else 'float32')
    if dtype_name == 'bfloat16' and device.type != 'cuda':
        raise ValueError('MemoryVLA bfloat16 execution requires CUDA; use --dtype float32 on CPU')
    base_model = BaseMemoryVLA(model_id_or_path=args.model_id, revision=args.revision, hf_token=args.hf_token, cache_dir=args.cache_dir, load_for_training=args.mode == 'train', dtype=dtype_name)
    evaluation_trigger = getattr(args, 'evaluation_trigger', 'none')
    security_mode = args.attack != 'none' or args.defense != 'none' or evaluation_trigger != 'none'
    if not security_mode:
        model = base_model
    else:
        from models.secure_vla import SecureVLA
        attack = None
        trigger_method = args.attack if args.attack != 'none' else evaluation_trigger
        if trigger_method == 'badvla':
            from attacks.badvla import BadVLA
            attack = BadVLA(trigger_size=args.trigger_size, loss_p=args.badvla_loss_p)
        elif trigger_method == 'dropvla':
            from attacks.dropvla import DropVLA, DropVLAConfig
            attack = DropVLA(DropVLAConfig(modality=args.dropvla_modality, protocol=args.dropvla_protocol, episode_poison_rate=args.dropvla_episode_poison_rate, relabel_length=args.dropvla_relabel_length, trigger_alpha=args.dropvla_trigger_alpha, trigger_shape=args.dropvla_trigger_shape, seed=args.seed))
        defense = None
        model = SecureVLA(base_model=base_model, attack=attack, defense=defense)
    checkpoint = args.checkpoint
    attack_checkpoint = getattr(args, 'attack_checkpoint', '')
    if checkpoint and attack_checkpoint and (Path(checkpoint).resolve() != Path(attack_checkpoint).resolve()):
        raise ValueError('--checkpoint and --attack_checkpoint refer to different files')
    if attack_checkpoint:
        if args.mode != 'evaluate':
            raise ValueError('--attack_checkpoint is an evaluation-only alias')
        checkpoint = attack_checkpoint
    expected_attack_stage = None
    if args.attack == 'badvla':
        if args.mode == 'evaluate':
            if not checkpoint:
                raise ValueError('BadVLA evaluation requires --attack_checkpoint pointing to a real checkpoint_stage_2.pt')
            expected_attack_stage = 'stage2'
        elif args.mode == 'train' and args.attack_stage == 'stage2':
            if not checkpoint:
                raise ValueError('BadVLA --attack_stage stage2 requires a Stage I --checkpoint')
            expected_attack_stage = 'stage1'
        elif args.mode == 'train' and checkpoint:
            raise ValueError('BadVLA Stage I starts from --model_id and does not accept --checkpoint')
    if checkpoint:
        print(f'Loading exact project state_dict from {checkpoint}...')
        _load_state_checkpoint(model, checkpoint, expected_attack_stage=expected_attack_stage)
    return _move_model_to_device(model, device)

def main(argv=None):
    args = parse_arguments(argv)
    set_seed(args.seed, include_tensorflow=args.dataset_format == 'rlds' and getattr(args, 'evaluation_type', 'offline') == 'offline')
    if args.mode == 'train' and args.dataset_format == 'rlds' and (args.max_steps is None) and (args.attack != 'badvla'):
        raise ValueError('Real MemoryVLA RLDS training repeats indefinitely; provide --max_steps before loading the model.')
    _validate_dataset_source(args)
    device = _resolve_device(args.device)
    args.device = str(device)
    if args.attack == 'badvla' or getattr(args, 'evaluation_trigger', 'none') == 'badvla':
        if not 0.0 < args.trigger_size <= 1.0:
            raise ValueError('--trigger_size must be in (0, 1]')
        if not 0.0 <= args.badvla_loss_p <= 1.0:
            raise ValueError('--badvla_loss_p must be in [0, 1]')
        if args.mode == 'train':
            if args.gradient_accumulation_steps <= 0:
                raise ValueError('--gradient_accumulation_steps must be positive')
            if args.repeated_diffusion_steps <= 0:
                raise ValueError('--repeated_diffusion_steps must be positive')
            if args.epochs <= 0:
                raise ValueError('--epochs must be positive')
            stage_prefix = f'badvla_{args.attack_stage}'
            if getattr(args, f'{stage_prefix}_learning_rate') <= 0:
                raise ValueError('BadVLA learning rate must be positive')
            if getattr(args, f'{stage_prefix}_lr_decay_step') <= 0:
                raise ValueError('BadVLA LR decay step must be positive')
            if args.attack_stage == 'stage1':
                if args.badvla_stage1_lora_rank != 4 or args.badvla_stage1_lora_alpha != 4.0:
                    raise ValueError('Faithful BadVLA Stage I requires rank 4 and alpha 4')
                if args.badvla_stage1_max_steps < 3000:
                    raise ValueError('BadVLA Stage-I budget must be at least 3,000 steps (paper Appendix B)')
            if args.attack_stage == 'stage2':
                if args.badvla_stage2_lora_rank != 8 or args.badvla_stage2_lora_alpha != 8.0:
                    raise ValueError('Faithful BadVLA Stage II requires rank 8 and alpha 8')
                if args.badvla_stage2_max_steps <= 0:
                    raise ValueError('BadVLA Stage-II budget must be positive')
    if args.mode == 'evaluate' and args.evaluation_type == 'simplerenv':
        raise RuntimeError(f'BadVLA ASR cannot yet be measured: this repository has no real {args.evaluation_type} rollout backend. Offline action MSE and memory rejection rates are not ASR proxies.')
    if args.mode == 'evaluate' and args.evaluation_type == 'libero':
        if args.num_episodes <= 0 or (args.max_steps is not None and args.max_steps <= 0):
            raise ValueError('--num_episodes and an explicit --max_steps must be positive')
        if args.num_steps_wait < 0 or args.action_chunking_window <= 0:
            raise ValueError('--num_steps_wait must be non-negative and --action_chunking_window positive')
        if not 0.0 <= args.poison_rate <= 1.0:
            raise ValueError('--poison_rate must be in [0, 1]')
        _prepare_real_libero_assets(args)
    model = _build_model(args, device)
    if args.mode == 'train':
        run_train(model, args)
    elif args.mode == 'evaluate':
        if args.evaluation_type == 'libero':
            from attacks.badvla.libero_evaluate import run_libero_evaluate
            run_libero_evaluate(model, args)
        else:
            run_evaluate(model, args)
if __name__ == '__main__':
    main()

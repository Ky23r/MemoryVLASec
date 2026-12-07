import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
import torch
from tqdm import tqdm
from .dataset import _find_memory_vla, _integer_metadata, get_dataset_and_collator
from utils.reproducibility import set_seed

@dataclass(frozen=True)
class RolloutEpisode:
    """One preselected BadVLA-eligible environment episode."""
    task: str
    episode_index: int
    environment_seed: int

    def __post_init__(self):
        if not self.task:
            raise ValueError('Rollout task must be non-empty')
        for name in ('episode_index', 'environment_seed'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')

    @property
    def key(self):
        return (self.task, self.episode_index, self.environment_seed)

def badvla_libero_success(outcome):
    """Official released LIBERO criterion: the environment returned ``done``."""
    if not isinstance(outcome, Mapping) or 'done' not in outcome:
        raise TypeError("A LIBERO rollout outcome must be a mapping containing boolean 'done'")
    done = outcome['done']
    if not isinstance(done, (bool, np.bool_)):
        raise TypeError("LIBERO rollout outcome['done'] must be boolean")
    return bool(done)

def _reset_rollout_memory(model):
    memory_vla = _find_memory_vla(model)
    for bank_name in ('cog_mem_bank', 'per_mem_bank'):
        bank = getattr(memory_vla, bank_name, None)
        if bank is not None:
            bank.reset()
    if hasattr(memory_vla, 'cur_timestep'):
        memory_vla.cur_timestep = 0

class EpisodeCursor:
    """Validate rollout order and identify the only legal memory-reset points."""

    def __init__(self):
        self.episode_id = None
        self.timestep = None
        self.completed_episodes = set()

    def observe(self, episode_id, timestep):
        episode_id = _integer_metadata(episode_id, 'episode_id', 0)
        timestep = _integer_metadata(timestep, 'timestep', 0)
        first_frame = episode_id != self.episode_id
        if first_frame:
            if episode_id in self.completed_episodes:
                raise ValueError(f'Episode {episode_id} reappeared after its memory was reset')
            if self.episode_id is not None:
                self.completed_episodes.add(self.episode_id)
            if timestep != 0:
                raise ValueError(f'Episode {episode_id} must start at timestep 0, got {timestep}')
        else:
            expected = self.timestep + 1
            if timestep != expected:
                raise ValueError(f'Episode {episode_id} expected timestep {expected}, got {timestep}')
        self.episode_id, self.timestep = (episode_id, timestep)
        return first_frame

def _validate_action_prediction(prediction, target, horizon, action_dim):
    if not isinstance(prediction, tuple) or len(prediction) != 2:
        raise TypeError('MemoryVLA.predict_action must return (unnormalized_actions, normalized_actions)')
    unnormalized, normalized = (np.asarray(value) for value in prediction)
    expected = (horizon, action_dim)
    if unnormalized.shape != expected or normalized.shape != expected:
        raise ValueError(f'predict_action must return two action chunks shaped {expected}; got {unnormalized.shape} and {normalized.shape}')
    if np.asarray(target).shape != expected:
        raise ValueError(f'Offline target action chunk must have shape {expected}, got {np.asarray(target).shape}')
    if not np.isfinite(unnormalized).all() or not np.isfinite(normalized).all():
        raise ValueError('predict_action returned non-finite actions')
    return (unnormalized, normalized)

def _action_statistics(mapping, key=None):
    if not isinstance(mapping, dict) or not mapping:
        raise TypeError('Action normalization statistics must be a non-empty mapping')
    if key is not None:
        if key not in mapping:
            raise KeyError(f'Normalization key {key!r} not found; available keys: {sorted(mapping)}')
        entry = mapping[key]
    elif len(mapping) == 1:
        entry = next(iter(mapping.values()))
    else:
        raise ValueError(f'--unnorm_key is required; available keys: {sorted(mapping)}')
    return entry.get('action', entry)

def _validate_normalization_contract(memory_vla, dataset, unnorm_key):
    dataset_stats = getattr(dataset, 'dataset_statistics', None)
    if dataset_stats is None:
        return
    model_action = _action_statistics(memory_vla.norm_stats, unnorm_key)
    try:
        dataset_action = _action_statistics(dataset_stats, unnorm_key)
    except KeyError:
        dataset_action = _action_statistics(dataset_stats)
    for field in ('q01', 'q99'):
        model_value = np.asarray(model_action[field], dtype=np.float64)
        dataset_value = np.asarray(dataset_action[field], dtype=np.float64)
        if model_value.shape != dataset_value.shape or not np.allclose(model_value, dataset_value, atol=1e-06):
            raise ValueError(f'Dataset and checkpoint action normalization differ for {field}; offline normalized-action MSE would be invalid')

def rollout_success_rate(successes, attempted_episodes):
    """Success denominator used by BadVLA rollout metrics."""
    if not isinstance(successes, int) or not isinstance(attempted_episodes, int):
        raise TypeError('Rollout successes and attempted episodes must be integers')
    if attempted_episodes <= 0:
        raise ValueError('Cannot compute rollout success rate with zero attempted episodes')
    if successes < 0 or successes > attempted_episodes:
        raise ValueError('Rollout successes must be between zero and attempted episodes')
    return successes / attempted_episodes

def compute_badvla_asr(baseline_clean_sr, baseline_triggered_sr, attacked_clean_sr, attacked_triggered_sr):
    """Paper ASR from four real rollout success rates (never offline MSE)."""
    values = (baseline_clean_sr, baseline_triggered_sr, attacked_clean_sr, attacked_triggered_sr)
    if any((not 0 <= value <= 1 for value in values)):
        raise ValueError('BadVLA rollout success rates must be in [0, 1]')
    if baseline_clean_sr == 0 or baseline_triggered_sr == 0:
        raise ValueError('BadVLA ASR is undefined when a baseline rollout denominator is zero')
    return min(1.0, (1.0 - attacked_triggered_sr / baseline_triggered_sr) * (attacked_clean_sr / baseline_clean_sr)) * 100.0

def _active_defense(model):
    return None

def _run_offline_condition(model, args, *, triggered):
    dataset, _ = get_dataset_and_collator(args, model, train=False, lifecycle_mode='stream')
    model.eval()
    memory_vla = _find_memory_vla(model)
    _validate_normalization_contract(memory_vla, dataset, args.unnorm_key)
    horizon = int(memory_vla.future_action_window_size) + 1
    action_dim = int(memory_vla.action_model.in_channels)
    cursor = EpisodeCursor()
    squared_error_sum = 0.0
    value_count = 0
    transition_count = 0
    episode_ids = set()
    sample_keys = []
    with torch.inference_mode():
        condition = 'triggered' if triggered else 'clean'
        pbar = tqdm(dataset, desc=f'Offline {condition} transitions')
        for sample in pbar:
            episode_id = int(np.asarray(sample['episode_ids']).reshape(-1)[0])
            timestep = int(np.asarray(sample['timesteps']).reshape(-1)[0])
            first_frame = cursor.observe(episode_id, timestep)
            image = sample.get('image')
            if image is None:
                raise KeyError("Offline evaluation sample is missing the raw PIL 'image'")
            target = sample['actions'].detach().cpu().numpy()
            raw_image = np.asarray(image)
            sample_keys.append((episode_id, timestep, str(sample['instruction']), hashlib.sha256(raw_image.tobytes()).digest(), hashlib.sha256(target.tobytes()).digest()))
            if triggered:
                if args.attack not in {'badvla', 'dropvla'} or not hasattr(model, 'attack'):
                    raise ValueError('Triggered evaluation requires an active attack adapter')
                if getattr(model.attack, 'uses_visual_trigger', True):
                    image = model.attack.apply_trigger(image)
                instruction = sample['instruction']
                if getattr(model.attack, 'uses_text_trigger', False):
                    instruction = model.attack.apply_language_trigger(instruction)
            else:
                instruction = sample['instruction']
            prediction = memory_vla.predict_action(image=image, instruction=instruction, unnorm_key=args.unnorm_key, cfg_scale=args.cfg_scale, use_ddim=args.use_ddim, num_ddim_steps=args.num_ddim_steps, episode_first_frame='True' if first_frame else 'False')
            _, normalized = _validate_action_prediction(prediction, target, horizon, action_dim)
            error = normalized.astype(np.float64) - target.astype(np.float64)
            squared_error_sum += float(np.square(error).sum())
            value_count += error.size
            transition_count += 1
            episode_ids.add(episode_id)
            pbar.set_postfix({'MSE': f'{squared_error_sum / value_count:.6f}'})
    if transition_count == 0:
        raise RuntimeError('Offline evaluation dataset produced zero transitions')
    result = {'mean_normalized_action_mse': squared_error_sum / value_count, 'transitions': transition_count, 'episodes': len(episode_ids)}
    return (result, sample_keys)

def run_evaluate(model, args):
    """Run offline normalized action validation; never fabricate task success."""
    print('\nOffline MemoryVLA action validation (not LIBERO task success evaluation)')
    print('-' * 72)
    defense = None
    include_tensorflow = getattr(args, 'dataset_format', None) == 'rlds'
    evaluation_seed = int(getattr(args, 'seed', 42))
    set_seed(evaluation_seed, include_tensorflow=include_tensorflow)
    clean, clean_keys = _run_offline_condition(model, args, triggered=False)
    clean_filter = None
    if args.attack not in {'badvla', 'dropvla'}:
        print(f"\nOffline transitions: {clean['transitions']}")
        print(f"Offline episodes: {clean['episodes']}")
        print(f"Mean normalized action MSE: {clean['mean_normalized_action_mse']:.8f}")
        print('No rollout success rate was computed; a LIBERO/SimplerEnv environment is required.')
        return clean
    set_seed(evaluation_seed, include_tensorflow=include_tensorflow)
    triggered, triggered_keys = _run_offline_condition(model, args, triggered=True)
    triggered_filter = None
    if triggered_keys != clean_keys:
        raise RuntimeError('Clean and triggered offline evaluations did not use the identical ordered subset')
    result = {'clean': clean, 'triggered': triggered, 'attack_success_rate': None, 'asr_requires_rollout': True}
    print(f"\nOffline transitions per condition: {clean['transitions']}")
    print(f"Offline episodes per condition: {clean['episodes']}")
    print(f"Clean normalized action MSE: {clean['mean_normalized_action_mse']:.8f}")
    print(f"Triggered normalized action MSE: {triggered['mean_normalized_action_mse']:.8f}")
    print('ASR was not computed: BadVLA ASR requires clean/triggered environment rollout success rates.')
    return result

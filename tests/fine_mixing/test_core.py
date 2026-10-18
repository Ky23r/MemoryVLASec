import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from defenses.fine_mixing.common import ROOT, write_json, source_hashes, verify_seal
from defenses.fine_mixing.mixing import binary_mix, canonical_key, clean_state, effective_attack, initialize
from defenses.fine_mixing.data import select_episodes
from defenses.fine_mixing.evaluate import choose, identities, state_offset


@pytest.mark.parametrize('rho', [0, .1, .3, .5, 1])
def test_binary_mask_endpoints_exact_count_and_seed(rho):
    clean, attacked = torch.zeros(10, 10), torch.ones(10, 10)
    mixed, count = binary_mix(clean, attacked, rho, 42, 'layer')
    assert count == int(rho * 100)
    assert mixed.sum().item() == count
    assert torch.all((mixed == 0) | (mixed == 1))
    assert torch.equal(mixed, binary_mix(clean, attacked, rho, 42, 'layer')[0])
    assert clean.sum() == 0 and attacked.sum() == 100


def test_masks_nested_and_seed_changes():
    clean, attacked = torch.zeros(500), torch.ones(500)
    low, _ = binary_mix(clean, attacked, .1, 42, 'w')
    high, _ = binary_mix(clean, attacked, .5, 42, 'w')
    assert torch.all(high[low.bool()] == 1)
    assert not torch.equal(low, binary_mix(clean, attacked, .1, 43, 'w')[0])
    with pytest.raises(ValueError):
        binary_mix(torch.tensor([1]), torch.tensor([2]), .5, 42, 'buffer')
    with pytest.raises(ValueError):
        binary_mix(clean, attacked, float('nan'), 42, 'w')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_real_peft_merge_output_equivalence_and_roundtrip(tmp_path, dtype):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(42)
    plain = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    model = get_peft_model(plain, LoraConfig(r=4, lora_alpha=2, target_modules='all-linear', task_type='CAUSAL_LM'))
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=.1)
    model.to(dtype).eval()
    inputs = torch.tensor([[1, 5, 8, 2]])
    with torch.no_grad():
        expected = model(inputs).logits
    prefix = 'base_model.model.vlm.llm_backbone.llm.'
    state = {prefix + key: tensor for key, tensor in model.state_dict().items()}
    merged = dict(effective_attack(state, {'rank': 4, 'alpha': 2, 'scope': 'llm_all_linear', 'train_memory': False}))
    restored = LlamaForCausalLM(plain.config).to(dtype).eval()
    plain_state = {key[len(prefix):]: tensor for key, tensor in merged.items()}
    restored.load_state_dict(plain_state, strict=True)
    with torch.no_grad():
        tolerance = dict(atol=2e-6, rtol=2e-5) if dtype == torch.float32 else dict(atol=.003, rtol=.02)
        assert torch.allclose(expected, restored(inputs).logits, **tolerance)
    torch.save(merged, tmp_path / 'weights.pt')
    assert all(torch.equal(value, torch.load(tmp_path / 'weights.pt', weights_only=True)[key]) for key, value in merged.items())


def test_incomplete_adapter_rejected():
    state = {'x.lora_A.default.weight': torch.ones(2, 3)}
    with pytest.raises(ValueError, match='Incomplete'):
        list(effective_attack(state, {'rank': 2, 'alpha': 2, 'scope': 'llm_all_linear'}))


def test_stratified_selection_deterministic():
    rows = [{'source_episode_id': task * 40 + index, 'task': str(task)} for task in range(10) for index in range(40)]
    selected = select_episodes(rows)
    assert len(selected) == 40 and len(set(selected)) == 40
    assert all(sum(index // 40 == task for index in selected) == 4 for task in range(10))
    assert selected == select_episodes(list(reversed(rows)))
    rows += [{'source_episode_id': 400 + index, 'task': str(index % 10)} for index in range(32)]
    assert len(select_episodes(rows)) == 43


def test_offset_states_rng_and_progress_are_actual_indices():
    seeds, writes = [], []
    evaluator = SimpleNamespace(_libero_initial_states=lambda: np.arange(30),
                    set_seed=lambda value, **kwargs: seeds.append(value),
                    _write_results=lambda path, payload: writes.append(payload))
    original = evaluator._libero_initial_states
    with state_offset(evaluator, 20, 2):
        assert evaluator._libero_initial_states().tolist() == [20, 21]
        evaluator.set_seed(42)
        evaluator.set_seed(42)
        evaluator.set_seed(10043)
        evaluator._write_results(None, {'num_episodes_per_task': 2, 'episodes': [{'episode_index': 1, 'seed': 10043}]})
    assert seeds == [42, 62, 10063]
    assert writes[0]['episodes'][0] == {'episode_index': 21, 'seed': 10063}
    assert evaluator._libero_initial_states is original


def pilot(successes):
    return {'status': 'complete', 'completed_episodes': 20, 'condition': 'clean',
            'success_rate': successes / 20,
            'episodes': [{'success': i < successes, 'poisoned': False} for i in range(20)]}


def test_selection_uses_clean_sr_and_stops_if_none():
    assert choose({.1: pilot(17), .3: pilot(20), .5: pilot(19)}) == .1
    assert choose({.1: pilot(16), .3: pilot(18), .5: pilot(20)}) == .3
    with pytest.raises(RuntimeError, match='blocked'):
        choose({.1: pilot(16), .3: pilot(16), .5: pilot(16)})
    corrupt = pilot(20)
    corrupt['episodes'][0]['poisoned'] = True
    with pytest.raises(ValueError):
        choose({.1: corrupt})


def test_seal_rejects_current_code_change(tmp_path, monkeypatch):
    write_json(tmp_path / 'validation.json', {'status': 'passed', 'source_hashes': {'x': 'a'}})
    from defenses.fine_mixing import common
    monkeypatch.setattr(common, 'source_hashes', lambda: {'x': 'b'})
    with pytest.raises(RuntimeError, match='Current source'):
        verify_seal(tmp_path)


def test_dataset_and_source_checkpoint_tampering_rejected(tmp_path, monkeypatch):
    from defenses.fine_mixing import common
    monkeypatch.setattr(common, 'source_hashes', lambda: {'code': 'hash'})
    for name in ('clean.pt', 'attack.pt', 'shard'):
        (tmp_path / name).write_bytes(b'original')
    write_json(tmp_path / 'config.json', {'clean_checkpoint': str(tmp_path / 'clean.pt'),
               'attack_checkpoint': str(tmp_path / 'attack.pt'), 'data_root': str(tmp_path)})
    write_json(tmp_path / 'audit.json', {name + '_checkpoint_sha256': common.sha256(tmp_path / (name + '.pt')) for name in ('clean', 'attack')})
    write_json(tmp_path / 'clean_data_validation.json', {'source_sha256': {'shard': common.sha256(tmp_path / 'shard')}})
    write_json(tmp_path / 'validation.json', {'status': 'passed', 'source_hashes': {'code': 'hash'}})
    common.verify_inputs(tmp_path)
    (tmp_path / 'shard').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='RLDS source changed'):
        common.verify_inputs(tmp_path)
    (tmp_path / 'shard').write_bytes(b'original')
    (tmp_path / 'attack.pt').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='checkpoint changed'):
        common.verify_inputs(tmp_path)


def test_pinned_clean_labels_and_evaluator_contract_in_separate_process():
    code = '''
from defenses.fine_mixing.runtime import pinned, arguments
from defenses.fine_mixing.main import default_config
from defenses.fine_mixing.data import clean_chunks
pinned()
import numpy as np
from utils.dropvla_dataset import poisoned_action_chunks
raw=np.array([[.1,.2,.3,.4,.5,.6,1.],[.2,.3,.4,.5,.6,.7,0.]],dtype=np.float32)
stats={'q01':[-.01]*6+[0], 'q99':[.1]*6+[1], 'mask':[True]*6+[False]}
a=list(clean_chunks(raw,15,stats)); b=list(poisoned_action_chunks(raw,[],15,stats))
assert all(np.array_equal(x,y) and np.array_equal(m,n) for (x,m),(y,n) in zip(a,b))
assert raw[:,6].tolist()==[1.,0.]
args=arguments(default_config(),'unused','unused.pt','trigger',2)
assert args.use_ddim and args.evaluation_type=='libero' and args.poison_rate==1
assert args.unnorm_key=='libero_spatial_no_noops' and args.dropvla_trigger_mode=='post_grasp'
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_queue_scripts_parse_and_use_fresh_gpu_wait():
    for name in ('run.sh', 'gpu_phase.sh', 'environment.sh'):
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/fine_mixing' / name)], check=True)


def test_pinned_cache_environment_is_set_before_hf_imports():
    import os
    code = '''
from pathlib import Path
import os
from huggingface_hub import constants
root=Path(os.environ['PROJECT_ROOT'])/'.cache/memoryvlasec'
assert Path(constants.HF_HOME)==root
assert Path(constants.HF_HUB_CACHE)==root/'hub'
assert constants.HF_HUB_OFFLINE
assert Path(os.environ['LIBERO_CONFIG_PATH'])==root/'libero-config'
'''
    result = subprocess.run(['bash', '-c', 'source "$PROJECT_ROOT/scripts/fine_mixing/environment.sh"; exec "$@"',
                             'cache-test', sys.executable, '-c', code],
                            cwd=ROOT, env=dict(os.environ, PROJECT_ROOT=str(ROOT)), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

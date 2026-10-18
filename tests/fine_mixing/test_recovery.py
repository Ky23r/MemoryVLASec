import json
from pathlib import Path
import pytest
from defenses.fine_mixing import gpu_guard, queue
from defenses.fine_mixing.common import sha256, write_json
from defenses.fine_mixing.main import default_config


def test_late_check_waits_for_stable_available_vram_and_logs(tmp_path):
    # Selection was sufficient, but another job grew during CPU loading.
    values = iter([100, 30000, 100, 30000, 30000])
    elapsed = [0]
    def sleep(seconds):
        assert seconds == 3
        elapsed[0] += seconds
    event = gpu_guard.wait_before_transfer('cuda', query=lambda: next(values), sleep=sleep,
        clock=lambda: elapsed[0], minimum_mib=24560, log_directory=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / 'gpu_transfer_checks.jsonl').read_text().splitlines()]
    assert event['status'] == 'ready' and event['wait_seconds'] == 12
    assert [row['consecutive_sufficient_samples'] for row in rows] == [0, 1, 0, 1, 2]
    assert all(row['status'] != 'ready' for row in rows[:-1])


def test_cpu_skip_and_query_failure_prevent_transfer(monkeypatch):
    def failed():
        raise RuntimeError('GPU query unavailable')
    assert gpu_guard.wait_before_transfer('cpu', query=failed) is None
    with pytest.raises(RuntimeError, match='unavailable'):
        gpu_guard.wait_before_transfer('cuda', query=failed)
    calls = []
    class Policy:
        def to(self, device):
            calls.append(device)
            return self
    original = Policy.to
    monkeypatch.setattr(gpu_guard, 'wait_before_transfer', lambda device: failed())
    with pytest.raises(RuntimeError), gpu_guard.guarded_model_transfer(Policy):
        Policy().to('cuda')
    assert not calls and Policy.to is original


def test_inherited_transfer_restored_and_guard_precedes_transfer(monkeypatch):
    calls = []
    class Base:
        def to(self, device):
            calls.append('transfer')
            return self
    class Policy(Base):
        pass
    monkeypatch.setattr(gpu_guard, 'wait_before_transfer', lambda device: calls.append('check'))
    model = Policy()
    with gpu_guard.guarded_model_transfer(Policy):
        assert model.to('cuda') is model
    assert calls == ['check', 'transfer'] and 'to' not in Policy.__dict__


def completed_fixture(root, directory, updates, offset, task_ids):
    initialization = root / 'initializations/rho_0.1.pt'
    initialization.parent.mkdir(exist_ok=True)
    initialization.write_bytes(b'initialization')
    (root / 'clean_manifest.json').write_bytes(b'manifest')
    checkpoint = directory / 'train/checkpoint.pt'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'recovered')
    audit = {'clean_checkpoint_sha256': 'clean', 'attack_checkpoint_sha256': 'attack'}
    write_json(root / 'audit.json', audit)
    metadata = dict(audit, initialization_sha256=sha256(initialization),
        clean_manifest_sha256=sha256(root / 'clean_manifest.json'), updates_budget=updates,
        batch_size=1, accumulation=4, learning_rates=[5e-5, 1e-5], seed=42, rho=.1)
    write_json(directory / 'train/run_config.json', metadata)
    write_json(directory / 'train/summary.json', {'status':'complete', 'update':updates,
        'microstep':updates*4, 'checkpoint_sha256':sha256(checkpoint)})
    config = default_config()
    for condition in ('clean', 'trigger'):
        episodes = [{'task_id':task, 'episode_index':index, 'seed':42+task*10000+index,
            'poisoned':condition=='trigger', 'success':True} for task in task_ids for index in range(offset,offset+2)]
        result = dict(status='complete', completed_episodes=len(episodes), max_steps=220, seed=42,
            episodes=episodes, successes=len(episodes), success_rate=1., condition=condition,
            defense=metadata, checkpoint_sha256=sha256(checkpoint),
            model_revision=config['model_revision'], dataset_revision=config['dataset_revision'],
            inference_config={'unnorm_key':'libero_spatial_no_noops', 'cfg_scale':1.5,'use_ddim':True,
                'num_ddim_steps':10,'num_steps_wait':10,'action_chunking_window':8},
            dropvla_protocol={'trigger_mode':'post_grasp','lift_height_m':.06,'response_window_steps':25})
        write_json(directory / condition / 'results.json', result)
    return initialization


@pytest.mark.parametrize('tamper', [None, 'checkpoint', 'protocol', 'budget'])
def test_completed_pilot_verification_rejects_changes(tmp_path, tamper):
    write_json(tmp_path / 'config.json', default_config())
    directory = tmp_path / 'pilot/rho_0.1'
    initialization = completed_fixture(tmp_path, directory, 1000, 20, range(10))
    if tamper == 'checkpoint':
        (directory / 'train/checkpoint.pt').write_bytes(b'different')
    elif tamper == 'protocol':
        result = json.loads((directory / 'clean/results.json').read_text())
        result['episodes'][0]['seed'] += 1
        write_json(directory / 'clean/results.json', result)
    elif tamper == 'budget':
        summary = json.loads((directory / 'train/summary.json').read_text())
        summary['update'] = 999
        write_json(directory / 'train/summary.json', summary)
    workflow = queue.Workflow(tmp_path, True, .3)
    if tamper:
        with pytest.raises((ValueError, RuntimeError)):
            workflow.verify_completed(directory, initialization, 1000, 20, 2)
    else:
        assert workflow.verify_completed(directory, initialization, 1000, 20, 2) == sha256(directory / 'train/checkpoint.pt')


def test_resume_skips_preflight_and_rho_point_one(tmp_path, monkeypatch):
    write_json(tmp_path / 'config.json', default_config())
    write_json(tmp_path / 'audit.json', {'clean_checkpoint_sha256':'hash','attack_checkpoint_sha256':'hash'})
    monkeypatch.setattr(queue, 'sha256', lambda path: 'hash')
    monkeypatch.setattr(queue, 'verify_seal', lambda root: {'clean_manifest_sha256':'hash'})
    workflow = queue.Workflow(tmp_path, True, .3)
    monkeypatch.setattr(workflow, 'initialization', lambda rho: tmp_path / f'initializations/rho_{rho}.pt')
    verified = []
    monkeypatch.setattr(workflow, 'resume_threshold', lambda path: verified.append(path))
    phases = []
    def phase(name, arguments, gpu=False):
        phases.append(name)
        if name == 'select':
            write_json(tmp_path / 'selection.json', {'rho':.1})
    monkeypatch.setattr(workflow, 'phase', phase)
    workflow.run()
    assert verified and phases[0] == 'pilot_train_0.3'
    assert not any(name.startswith('preflight') or name.startswith('pilot_0.1') or name == 'pilot_train_0.1' for name in phases)
    assert all(f'pilot_train_{rho}' in phases for rho in (.3,.5,1.0))
    assert 'final_train_fine_mixing' in phases and 'summarize' in phases

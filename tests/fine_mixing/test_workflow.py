import json
from pathlib import Path
import pytest
from defenses.fine_mixing.common import write_json
from defenses.fine_mixing.main import default_config
from defenses.fine_mixing import queue


@pytest.mark.parametrize('selection_succeeds', [True, False])
def test_final_budget_fresh_initialization_and_failed_selection_gate(tmp_path, monkeypatch, selection_succeeds):
    write_json(tmp_path / 'config.json', default_config())
    write_json(tmp_path / 'audit.json', {'clean_checkpoint_sha256': 'hash', 'attack_checkpoint_sha256': 'hash'})
    monkeypatch.setattr(queue, 'sha256', lambda path: 'hash')
    monkeypatch.setattr(queue, 'verify_seal', lambda root: {'clean_manifest_sha256': 'hash'})
    workflow = queue.Workflow(tmp_path)
    phases = []

    def phase(name, arguments, gpu=False):
        phases.append((name, arguments, gpu))
        if name == 'preflight_train':
            write_json(tmp_path / 'preflight/train/summary.json', {'peak_reserved_mib': 24000})
        if name == 'select':
            if not selection_succeeds:
                raise RuntimeError('No mixing candidate reached clean SR >=85%')
            write_json(tmp_path / 'selection.json', {'rho': .3})
        return {'sampled_peak_mib': {'job_compute_used_mib': 25000}, 'pytorch_peak_mib': {'peak_reserved_mib': 24000}}

    monkeypatch.setattr(workflow, 'phase', phase)
    if not selection_succeeds:
        with pytest.raises(RuntimeError, match='85%'):
            workflow.run()
        assert not any(name.startswith('final') for name, _, _ in phases)
        return
    workflow.run()
    final_train = [(name, arguments) for name, arguments, _ in phases if name.startswith('final_train')]
    assert len(final_train) == 2
    for name, arguments in final_train:
        initialization = Path(arguments[arguments.index('--initialization') + 1])
        assert initialization.parent.name == 'initializations'
        assert initialization.name == ('rho_0.3.pt' if name.endswith('fine_mixing') else 'rho_1.0.pt')
        assert arguments[arguments.index('--updates') + 1] == '3000'
    rollouts = [(name, args) for name, args, _ in phases if name.startswith('final_') and not name.startswith('final_train')]
    assert len(rollouts) == 4
    assert all(args[args.index('--count') + 1] == '20' and args[args.index('--offset') + 1] == '0' for _, args in rollouts)
    assert json.loads((tmp_path / 'preflight/decision.json').read_text())['queue_threshold_mib'] == 29774

"""Scheduling-only amendment: bind each fixed endpoint before its own rollouts."""
import json
from pathlib import Path
from v14.evaluation.common import protocol as original_protocol
from v14.prepare_training import ROOT, BASE, PLAN, MODES, sha, digest

HERE = Path(__file__).resolve().parent


def protocol():
    parent = original_protocol()
    value = json.loads((HERE/'protocol.json').read_text())
    assert digest({k:v for k,v in value.items() if k!='identity_sha256'}) == value['identity_sha256']
    assert value['protocol_sha256'] == parent['identity_sha256']
    for key in ['cases', 'cases_sha256', 'comparisons', 'task_bootstrap', 'category_display_map']:
        assert value[key] == parent[key], key
    assert value['endpoint_step'] == 2000 and value['maximum_new_trials'] == 120
    assert [m['mode'] for m in value['models']] == list(MODES)
    for name, expected in value['sources'].items():
        assert sha(ROOT/name) == expected, name
    return value


def activation():
    value = json.loads((HERE/'activation.json').read_text())
    assert value['protocol_sha256'] == protocol()['identity_sha256']
    assert value['original_CPU_dispatcher'] == '6888965' and value['original_dispatcher_state'].startswith('CANCELLED')
    assert value['original_dispatcher_GPU_requested'] is False
    assert not (BASE/'evaluation/selected_plan.json').exists() and not (BASE/'evaluation/jobs.json').exists()
    return value


def admitted_model(mode):
    plan = protocol()
    descriptor = next(m for m in plan['models'] if m['mode'] == mode)
    path = Path(descriptor['admission'])
    admission = json.loads(path.read_text())
    assert admission['passed'] and admission['phase'] == 'full'
    assert admission['plan_sha256'] == plan['training_plan_sha256']
    assert len(admission['models']) == 1
    row = admission['models'][0]
    assert row['mode'] == mode and row['steps'] == 2000 and row['trainable_tensors'] == 336
    assert row['checkpoint'] == descriptor['checkpoint']
    assert sha(row['checkpoint']) == row['checkpoint_sha256']
    assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
    assert row['coverage']['unique_episodes'] == 308 and row['coverage']['unique_windows'] == 1987
    return dict(mode=mode, training_seed=0, step=2000, checkpoint=row['checkpoint'],
                shared_checkpoint=str(Path(row['checkpoint']).resolve()), sha256=row['checkpoint_sha256'],
                CPU_admission_sha256=sha(path))


def model_for(mode):
    plan = protocol()
    bound = json.loads((HERE/f'bindings/{mode}.json').read_text())
    assert digest({k:v for k,v in bound.items() if k!='identity_sha256'}) == bound['identity_sha256']
    assert bound['protocol_sha256'] == plan['identity_sha256']
    assert bound['model'] == admitted_model(mode)
    return bound['model']


def execution_view(required_mode=None, require_all=False):
    """Identity is the frozen protocol; each actual weight hash is bound separately.

    This resolved view is deliberately not a new digest over late model weights.
    The native contract separately hashes the protocol identity and actual model.
    """
    fixed = protocol(); activation()
    view = dict(fixed)
    view['models'] = [model_for(m['mode']) if require_all or m['mode']==required_mode else dict(m)
                      for m in fixed['models']]
    view['execution_view_identity_semantics'] = 'frozen protocol identity plus independently bound actual model hashes'
    return view

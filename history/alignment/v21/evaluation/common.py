"""Pure frozen-source gates, actual5000 admission and original40 exposed cases."""
from pathlib import Path
from v21.common import HERE as BASE, ROOT, MODES, read, sha, digest, checked
from v21.training_common import source_gate as training_gate, completed

HERE = Path(__file__).resolve().parent
PLAN = BASE / 'training_plan.json'
ORDER = ['old_aug', 'old_memory', 'new_aug', 'new_memory']
LABELS = ['Optical + photometric', 'Optical + photometric + Memory',
          'Optical + background', 'Optical + background + Memory']
GROUPS = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']
COMPARISONS = [('new_aug', 'new_memory'), ('old_aug', 'new_aug'),
               ('old_memory', 'new_memory'), ('old_aug', 'old_memory')]


def source_gate():
    training = training_gate()
    source = checked(HERE / 'source_plan.json')
    assert source['training_plan_sha256'] == training['identity_sha256']
    assert source['cases_sha256'] == training['evaluation_cases_sha256']
    assert source['new_rollouts'] == source['reused_reference_rollouts'] == 80
    assert source['replication_priority'] == training['replication_priority']
    ids = [c for shard in source['shards'] for c in shard['case_ids']]
    assert len(ids) == len(set(ids)) == 40
    assert set(ids) == {c['case_id'] for c in training['evaluation_cases']}
    assert len(source['shards']) == 4 and all(len(s['case_ids']) == 10 for s in source['shards'])
    return training, source


def admitted_models():
    training, _ = source_gate()
    smoke = read(BASE / 'smoke_admission.json')
    assert smoke['passed'] and smoke['phase'] == 'smoke'
    assert smoke['plan_sha256'] == training['identity_sha256']
    completed(smoke['CPU_job'])
    old = smoke['models'][0]
    assert old['old336_parameters_exact'] and old['old_entire_optimizer_exact']
    assert old['old16_loss_fields_exact'] and old['old_native_actions_exact']
    models = []
    for mode in MODES:
        path = BASE / f'full_{mode}_admission.json'
        proof = read(path)
        assert proof['passed'] and proof['phase'] == 'full'
        assert proof['plan_sha256'] == training['identity_sha256']
        completed(proof['CPU_job'])
        assert len(proof['models']) == 1
        row = proof['models'][0]
        assert row['mode'] == mode and row['steps'] == 5000 and row['trainable_tensors'] == 336
        assert row['entire_locked_recovered_payload_exact'] and row['finite_optimizer']
        assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
        assert row['actual_background_gradient_checked'] and row['no_future_RGB_as_policy_input']
        assert row['coverage_counts'] == dict(unique_episodes=308, unique_windows=1987)
        assert sha(row['checkpoint']) == row['checkpoint_sha256']
        models.append(dict(mode=mode, training_seed=0, step=5000, checkpoint=row['checkpoint'],
            shared_checkpoint=str(Path(row['checkpoint']).resolve()), sha256=row['checkpoint_sha256'],
            CPU_admission_sha256=sha(path)))
    return models


def selected_plan(shard=None):
    training, source = source_gate()
    binding = read(HERE / 'binding.json')
    assert digest({k: v for k, v in binding.items() if k != 'identity_sha256'}) == binding['identity_sha256']
    assert binding['protocol_sha256'] == training['identity_sha256']
    assert binding['evaluation_source_sha256'] == source['identity_sha256']
    assert binding['models'] == admitted_models()
    cases = training['evaluation_cases']
    if shard is not None:
        assert shard in range(4)
        ids = source['shards'][shard]['case_ids']
        cases = [c for c in cases if c['case_id'] in ids]
        assert [c['case_id'] for c in cases] == ids
    sources = dict(source['sources'])
    sources[str((HERE / 'source_plan.json').relative_to(ROOT))] = sha(HERE / 'source_plan.json')
    return dict(training, models=binding['models'], cases=cases, trials_per_model=len(cases),
                sources=sources, evaluation_source_sha256=source['identity_sha256'])


def model_out(mode):
    assert mode in MODES
    return BASE / 'outputs/sharded_eval5000_attempt0' / mode / 'seed0'


def shard_out(mode, shard):
    assert shard in range(4)
    return model_out(mode) / f'shard{shard:02d}'

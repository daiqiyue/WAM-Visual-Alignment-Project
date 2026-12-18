"""Same40 exposed cases, one new scalar-only model, immutable source/weight binding."""
from pathlib import Path
from v19.training_common import ROOT, HERE as BASE, PLAN, MODES, load_plan, read, sha, digest

HERE = Path(__file__).resolve().parent


def source_gate():
    training = load_plan()
    source = read(HERE / 'source_plan.json')
    assert digest({k: v for k, v in source.items() if k != 'identity_sha256'}) == source['identity_sha256']
    assert source['training_plan_sha256'] == training['identity_sha256']
    for name, expected in source['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert source['cases_sha256'] == training['evaluation_cases_sha256'] and source['new_rollouts'] == 40
    ids = [case for shard in source['shards'] for case in shard['case_ids']]
    assert len(ids) == len(set(ids)) == 40
    assert set(ids) == {c['case_id'] for c in training['evaluation_cases']}
    assert len(source['shards']) == 4 and all(len(s['case_ids']) == 10 for s in source['shards'])
    return training, source


def admitted_models():
    training, _ = source_gate()
    mode = MODES[0]
    proof = read(BASE / f'full_{mode}_admission.json')
    assert proof['passed'] and proof['plan_sha256'] == training['identity_sha256']
    assert proof['phase'] == 'full' and len(proof['models']) == 1
    row = proof['models'][0]
    assert row['mode'] == mode and row['steps'] == 5000 and row['trainable_tensors'] == 340
    assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
    assert row['finite_optimizer'] and row['no_future_teacher_input']
    assert row['coverage']['unique_episodes'] == 308 and row['coverage']['unique_windows'] == 1987
    assert sha(row['checkpoint']) == row['checkpoint_sha256']
    smoke = read(BASE / f'smoke_{mode}_admission.json')
    assert smoke['passed'] and smoke['models'][0]['old336_parameters_exact']
    assert smoke['models'][0]['old_optimizer_moments_exact'] and smoke['models'][0]['old_native_actions_exact']
    return [dict(mode=mode, training_seed=0, step=5000, checkpoint=row['checkpoint'],
                 shared_checkpoint=str(Path(row['checkpoint']).resolve()), sha256=row['checkpoint_sha256'],
                 CPU_admission_sha256=sha(BASE / f'full_{mode}_admission.json'))]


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


def model_out():
    return BASE / 'outputs/sharded_eval5000_attempt0' / MODES[0] / 'seed0'


def shard_out(shard):
    return model_out() / f'shard{shard:02d}'

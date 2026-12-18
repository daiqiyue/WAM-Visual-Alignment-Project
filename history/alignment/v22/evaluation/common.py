"""Frozen40 cases,80 read-only canonical references and admitted fixed5000 model."""
from pathlib import Path
from v22.common import HERE as BASE, ROOT, MODE, gate, read, sha, digest, checked
from v21.training_common import completed

HERE = Path(__file__).resolve().parent
ORDER = ['background_aug', 'uniform_memory', 'weighted_memory']
LABELS = ['Background augmentation', 'Uniform Memory', 'Action-weighted Memory']
GROUPS = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']


def source_gate():
    training, old = gate()
    scope = checked(BASE / 'full/scope.json')
    source = checked(HERE / 'source_plan.json')
    assert source['training_plan_sha256'] == training['identity_sha256']
    assert source['full_scope_sha256'] == scope['identity_sha256']
    assert source['cases_sha256'] == old['evaluation_cases_sha256']
    assert source['new_rollouts'] == 40 and source['reused_reference_rollouts'] == 80
    ids = [c for shard in source['shards'] for c in shard['case_ids']]
    assert len(ids) == len(set(ids)) == 40
    assert set(ids) == {c['case_id'] for c in old['evaluation_cases']}
    assert source['comparison_priority'] == scope['comparison_priority']
    return training, old, source


def admitted_model():
    training, _, _ = source_gate()
    proof = read(BASE / 'full/admission.json')
    assert proof['passed'] and proof['steps'] == 5000 and proof['trainable_tensors'] == 336
    assert proof['training_plan_sha256'] == training['identity_sha256']
    completed(proof['CPU_job']); completed(proof['GPU_job'])
    for field in ['finite_optimizer', 'actual_smoke16_prefix_exact',
                  'original_308episodes_1987windows_covered', 'original71validation_not_trained',
                  'whole_checkpoint_parameters_optimizer_RNG_next_update_weights_exact', 'native_repeat_inference']:
        assert proof[field], field
    assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
    return dict(mode=MODE, training_seed=0, step=5000, checkpoint=proof['checkpoint'],
                shared_checkpoint=str(Path(proof['checkpoint']).resolve()), sha256=proof['checkpoint_sha256'],
                CPU_admission_sha256=sha(BASE / 'full/admission.json'))


def selected_plan(shard=None):
    training, old, source = source_gate()
    proof = read(HERE / 'CPU_preflight.json')
    assert proof['passed'] and proof['source_plan_sha256'] == source['identity_sha256']
    completed(proof['CPU_job'])
    binding = read(HERE / 'binding.json')
    assert digest({k:v for k,v in binding.items() if k != 'identity_sha256'}) == binding['identity_sha256']
    assert binding['training_plan_sha256'] == training['identity_sha256']
    assert binding['evaluation_source_sha256'] == source['identity_sha256']
    assert binding['models'] == [admitted_model()]
    cases = old['evaluation_cases']
    if shard is not None:
        assert shard in range(4)
        ids = source['shards'][shard]['case_ids']
        cases = [c for c in cases if c['case_id'] in ids]
        assert [c['case_id'] for c in cases] == ids
    sources = dict(source['sources'])
    sources[str((HERE / 'source_plan.json').relative_to(ROOT))] = sha(HERE / 'source_plan.json')
    return dict(old, identity_sha256=training['identity_sha256'], models=binding['models'], cases=cases,
                trials_per_model=len(cases), sources=sources, evaluation_source_sha256=source['identity_sha256'])


def shard_out(shard):
    return BASE / 'outputs/sharded_eval5000_attempt0' / MODE / 'seed0' / f'shard{shard:02d}'

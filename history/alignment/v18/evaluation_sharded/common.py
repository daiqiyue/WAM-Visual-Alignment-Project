"""Same fixed80 trials; independent, versioned execution schedule and source lock."""
from pathlib import Path
from v18.evaluation.common import source_gate as previous_source_gate, admitted_models
from v18.training_common import ROOT, HERE as BASE, MODES, read, sha, digest

HERE = Path(__file__).resolve().parent


def source_gate():
    training, previous = previous_source_gate()
    own = read(HERE / 'source_plan.json')
    assert digest({k: v for k, v in own.items() if k != 'identity_sha256'}) == own['identity_sha256']
    assert own['training_plan_sha256'] == training['identity_sha256']
    assert own['previous_evaluation_source_sha256'] == previous['identity_sha256']
    for name, expected in own['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert own['cases_sha256'] == training['evaluation_cases_sha256'] and own['new_rollouts'] == 80
    assert [c for s in own['shards'] for c in s['case_ids']] != []
    ids = [c for s in own['shards'] for c in s['case_ids']]
    assert len(ids) == len(set(ids)) == 40
    assert set(ids) == {c['case_id'] for c in training['evaluation_cases']}
    assert len(own['shards']) == 4 and all(len(s['case_ids']) == 10 for s in own['shards'])
    return training, own


def selected_plan(shard=None):
    training, source = source_gate(); binding = read(HERE / 'binding.json')
    assert digest({k: v for k, v in binding.items() if k != 'identity_sha256'}) == binding['identity_sha256']
    assert binding['protocol_sha256'] == training['identity_sha256']
    assert binding['evaluation_source_sha256'] == source['identity_sha256']
    assert binding['models'] == admitted_models()
    cases = training['evaluation_cases']
    if shard is not None:
        assert shard in range(4)
        ids = source['shards'][shard]['case_ids']
        cases = [c for c in cases if c['case_id'] in ids]
        assert [c['case_id'] for c in cases] == ids and len(cases) == 10
    sources = dict(source['sources'])
    sources[str((HERE / 'source_plan.json').relative_to(ROOT))] = sha(HERE / 'source_plan.json')
    return dict(training, models=binding['models'], cases=cases, trials_per_model=len(cases), sources=sources,
                evaluation_source_sha256=source['identity_sha256'])


def model_out(mode):
    return BASE / 'outputs/sharded_eval5000_attempt0' / mode / 'seed0'


def shard_out(mode, shard):
    return model_out(mode) / f'shard{shard:02d}'

"""Both fixed DANN endpoints on the qualified, unchanged142 validation windows."""
from pathlib import Path
from v25.common import ROOT, read, sha, digest, checked
from v21.training_common import completed

HERE = Path(__file__).resolve().parent
SETTINGS = ['coefficient1x', 'coefficient3x']
PREVIOUS = ROOT/'alignment/v20/retry1/diagnostics/validation71'


def endpoint_module(setting):
    assert setting in SETTINGS
    if setting == SETTINGS[0]:
        from v25.evaluation import common
    else:
        from v25.strength3x.evaluation import common
    return common


def plan_gate():
    plan = checked(HERE/'evidence/offline_plan.json')
    for setting in SETTINGS:
        training, _, evaluation = endpoint_module(setting).source_gate()
        expected = plan['endpoints'][setting]
        assert training['identity_sha256'] == expected['training_plan_sha256']
        assert evaluation['identity_sha256'] == expected['evaluation_source_sha256']
    protocol = legacy_protocol()
    assert protocol['identity_sha256'] == plan['original_validation_protocol_sha256']
    for name in ['full_render_admission.json', 'optical_cache_admission.json']:
        proof = read(PREVIOUS/name)
        assert proof['passed']
        completed(proof['CPU_job'])
    assert read(PREVIOUS/'optical_cache_admission.json')['optical_lookup_future_independence']['passed']
    for setting in ['new_aug', 'new_memory']:
        proof = read(ROOT/f'alignment/v21/validation71/{setting}_admission.json')
        assert proof['passed'] and proof['original20_all_existing_scalars_exact']
        completed(proof['CPU_job'])
    return plan


def gate(setting):
    assert setting in SETTINGS
    plan = plan_gate()
    proof = read(HERE/'evidence/CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    completed(proof['CPU_job'])
    model = endpoint_module(setting).admitted_model()
    expected = plan['endpoints'][setting]
    assert model['step'] == 5000
    assert Path(model['checkpoint']).resolve() == Path(expected['checkpoint']).resolve()
    reference = Path(model['checkpoint']).parent/'validation_05000.json'
    assert reference.is_file()
    return plan, model, reference


def output(setting):
    assert setting in SETTINGS
    return HERE/'outputs'/setting/'attempt0'


def legacy_protocol():
    import hashlib
    import json
    value = read(PREVIOUS/'validation_protocol.json')
    payload = {k: v for k, v in value.items() if k != 'identity_sha256'}
    # This older protocol uses standard JSON spacing and has no sources map.
    assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == value['identity_sha256']
    return value

"""Frozen142 endpoint protocol; reuse the already admitted old-Memory endpoint."""
from pathlib import Path
from v21 import common as original
from v21.common import ROOT, MODES, read, sha, digest, checked
from v21.training_common import completed
from v21.evaluation.common import source_gate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SETTINGS = ['old_aug', 'new_aug', 'new_memory']
ALL_SETTINGS = ['old_aug', 'old_memory', 'new_aug', 'new_memory']
PREVIOUS = ROOT / 'alignment/v20/retry1/diagnostics/validation71'


def plan_gate():
    plan = checked(HERE / 'offline_plan.json')
    training, evaluation = source_gate()
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert plan['evaluation_source_sha256'] == evaluation['identity_sha256']
    protocol = read(PREVIOUS / 'validation_protocol.json')
    assert plan['original_validation_protocol_sha256'] == protocol['identity_sha256']
    for filename in ['full_render_admission.json', 'optical_cache_admission.json']:
        proof = read(PREVIOUS / filename)
        assert proof['passed']
        completed(proof['CPU_job'])
    assert read(PREVIOUS / 'optical_lookup_future_independence.json')['passed']
    return plan


def reused_memory():
    plan = plan_gate()
    path = PREVIOUS / 'offline_moving_Memory_admission.json'
    proof = read(path)
    assert proof['passed'] and proof['original20_all_existing_scalars_exact']
    assert proof['windows'] == 142 and proof['episodes'] == 71
    completed(proof['CPU_job'])
    resultpath = PREVIOUS / 'offline_outputs/moving_Memory/attempt0/GPU_result.json'
    assert sha(resultpath) == proof['GPU_result_sha256']
    result = read(resultpath)
    assert result['checkpoint_sha256'] == plan['reused_old_Memory_checkpoint_sha256']
    assert sha(result['metrics_path']) == result['metrics_sha256']
    return proof, result, read(result['metrics_path'])


def gate(setting):
    assert setting in SETTINGS
    plan = plan_gate()
    if setting == 'old_aug':
        from v16.evaluation.common import admitted_models
        mode = MODES[0]
    else:
        from v21.evaluation.common import admitted_models
        mode = MODES[0] if setting == 'new_aug' else MODES[1]
    model = next(m for m in admitted_models() if m['mode'] == mode)
    expected = next(e for e in plan['new_endpoints'] if e['setting'] == setting)
    assert model['step'] == expected['step'] == 5000 and model['training_seed'] == 0
    assert Path(model['checkpoint']).resolve() == Path(expected['checkpoint']).resolve()
    if expected['sha256'] is not None:
        assert model['sha256'] == expected['sha256']
    assert sha(model['checkpoint']) == model['sha256']
    reference = Path(model['checkpoint']).parent / 'validation_05000.json'
    assert reference.exists()
    return plan, model, reference


def output(setting):
    assert setting in SETTINGS
    return HERE / 'outputs' / setting / 'attempt0'

"""One new fixed5000 endpoint, unchanged142 validation windows; two read-only controls."""
from pathlib import Path
from v23.common import HERE as BASE,ROOT,MODE,read,sha,digest,checked
from v23.evaluation.common import source_gate,admitted_model
from v21 import common as original
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
SETTINGS=['balanced_memory']
PREVIOUS=ROOT/'alignment/v20/retry1/diagnostics/validation71'


def plan_gate():
    training,_,evaluation=source_gate()
    plan=checked(HERE/'offline_plan.json')
    assert plan['training_plan_sha256']==training['identity_sha256']
    assert plan['evaluation_source_sha256']==evaluation['identity_sha256']
    parent=read(PREVIOUS/'validation_protocol.json')
    assert plan['original_validation_protocol_sha256']==parent['identity_sha256']
    for name in ['full_render_admission.json','optical_cache_admission.json']:
        proof=read(PREVIOUS/name);assert proof['passed'];completed(proof['CPU_job'])
    assert read(PREVIOUS/'optical_lookup_future_independence.json')['passed']
    for setting in ['new_aug','new_memory']:
        proof=read(ROOT/f'alignment/v21/validation71/{setting}_admission.json')
        assert proof['passed'] and proof['original20_all_existing_scalars_exact']
        completed(proof['CPU_job'])
    return plan


def gate(setting):
    assert setting in SETTINGS
    plan=plan_gate();model=admitted_model()
    expected=plan['new_endpoint']
    assert model['step']==expected['step']==5000
    assert Path(model['checkpoint']).resolve()==Path(expected['checkpoint']).resolve()
    reference=Path(model['checkpoint']).parent/'validation_05000.json'
    assert reference.is_file()
    return plan,model,reference


def output(setting):
    assert setting in SETTINGS
    return HERE/'outputs'/setting/'attempt0'

from pathlib import Path
from v27.revision1.common import HERE as BASE,ROOT,read,sha,digest,checked,completed,MODES
from v27.evaluation import common as evaluation
from v26.validation71.common import legacy_protocol

HERE=Path(__file__).resolve().parent
SETTINGS=['full_aug','full_memory']
PREVIOUS=ROOT/'alignment/v20/retry1/diagnostics/validation71'


def endpoint_mode(setting):
    assert setting in SETTINGS
    return MODES[SETTINGS.index(setting)]


def plan_gate():
    plan=checked(HERE/'evidence/offline_plan.json');training,_,source=evaluation.source_gate()
    assert training['identity_sha256']==plan['training_plan_sha256']
    assert source['identity_sha256']==plan['evaluation_source_sha256']
    assert legacy_protocol()['identity_sha256']==plan['original_validation_protocol_sha256']
    for name in ('full_render_admission.json','optical_cache_admission.json'):
        proof=read(PREVIOUS/name);assert proof['passed'];completed(proof['CPU_job'])
    assert read(PREVIOUS/'optical_lookup_future_independence.json')['passed']
    return plan


def gate(setting):
    plan=plan_gate();assert setting in SETTINGS
    proof=read(HERE/'evidence/CPU_preflight.json');assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'];completed(proof['CPU_job'])
    model=next(m for m in evaluation.admitted_models() if m['mode']==endpoint_mode(setting))
    assert Path(model['checkpoint']).resolve()==Path(plan['endpoints'][setting]['checkpoint']).resolve()
    reference=Path(model['checkpoint']).parent/'validation_05000.json'
    assert reference.is_file()
    return plan,model,reference


def output(setting):
    assert setting in SETTINGS
    return HERE/'outputs'/setting/'attempt0'

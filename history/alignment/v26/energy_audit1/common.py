from pathlib import Path
from v26.common import ROOT,HERE as BASE,gate as training_gate,read,sha,digest,checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def gate():
    training,old=training_gate();plan=checked(EV/'plan.json')
    assert plan['training_plan_sha256']==training['identity_sha256']
    completed(plan['CPU_preflight'])
    assert len(plan['models'])==7 and plan['new_updates']==plan['new_rollouts']==0
    for model in plan['models']:
        if model['checkpoint'] is not None:assert sha(model['checkpoint'])==model['checkpoint_sha256']
        assert sha(model['reference_validation'])==model['reference_validation_sha256']
    return plan

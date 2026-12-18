from pathlib import Path
from v27.evaluation.common import ROOT,BASE,EV as EVALUATION,read,sha,digest,checked,source_gate,admitted_models,completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def gate():
    plan=checked(EV/'source_contract.json');training,_,source=source_gate()
    assert plan['training_plan_sha256']==training['identity_sha256'] and plan['evaluation_source_sha256']==source['identity_sha256']
    return plan

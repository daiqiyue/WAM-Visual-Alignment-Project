from pathlib import Path
from v32.evaluation.common import ROOT, read, sha, digest, source_gate, completed
from v21.common import checked

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def gate():
    _,_,evaluation=source_gate()
    plan=checked(EV/'source_plan.json')
    assert plan['evaluation_source_sha256']==evaluation['identity_sha256']
    proof=read(EV/'CPU_preflight.json')
    assert proof['passed'] and proof['source_plan_sha256']==plan['identity_sha256']
    completed(proof['CPU_job'])
    return plan

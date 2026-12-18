from pathlib import Path
from v29.evaluation.common import ROOT, BASE, EV as EVALUATION, source_gate, read, sha, digest, completed
from v21.common import checked

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def gate(require_result=False):
    plan=checked(EV/'source_plan.json');training,_,source=source_gate()
    assert plan['training_plan_sha256']==training['identity_sha256']
    assert plan['evaluation_source_sha256']==source['identity_sha256']
    if require_result:
        completed(plan['CPU_source_job'])
        summary=read(EVALUATION/'summary.json');completed(summary['CPU_job'])
        assert summary['new_valid_trials']==40 and summary['reused_valid_trials']==80
        assert summary['evaluation_source_sha256']==source['identity_sha256']
    return plan

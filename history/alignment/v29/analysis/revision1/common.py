from pathlib import Path
from v29.analysis.common import ROOT, BASE, read, sha, digest, completed, source_gate, admitted_model
from v29.analysis.common import gate as original_gate
from v21.common import checked

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def gate():
    original=original_gate();plan=checked(EV/'source_plan.json')
    assert plan['parent_reporting_contract_sha256']==original['identity_sha256']
    assert plan['fixed_validation_steps']==original['fixed_validation_steps']
    return plan

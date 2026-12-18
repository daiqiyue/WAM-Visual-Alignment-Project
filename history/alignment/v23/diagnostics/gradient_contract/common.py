"""Read-only gradient diagnosis; independent from frozen v23 training/evaluation."""
from pathlib import Path
from v21.common import ROOT,read,sha,digest,checked
HERE=Path(__file__).resolve().parent

def gate():
    plan=checked(HERE/'plan.json')
    from v23.common import gate as training_gate
    training,old=training_gate()
    assert plan['v23_training_plan_sha256']==training['identity_sha256']
    return plan,old

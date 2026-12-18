from pathlib import Path
from v27.revision1.common import HERE as BASE,ROOT,gate as training_gate,read,sha,digest,checked,completed

HERE=Path(__file__).resolve().parent


def gate():
    plan=checked(HERE/'evidence/plan.json');training,parent=training_gate()
    assert plan['training_plan_sha256']==training['identity_sha256']
    completed(plan['CPU_preflight_job'])
    return plan,training,parent

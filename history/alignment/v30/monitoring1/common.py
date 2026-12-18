from pathlib import Path
from v30.training_common import training_gate, read, sha, digest, HERE as BASE, ROOT, completed
from v21.common import checked

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence'


def gate():
    training, old = training_gate()
    plan = checked(EV / 'source_plan.json')
    assert plan['training_plan_sha256'] == training['identity_sha256']
    completed(plan['CPU_preflight_job'])
    return plan, training, old

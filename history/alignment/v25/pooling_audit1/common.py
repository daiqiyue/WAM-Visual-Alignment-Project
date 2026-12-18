from pathlib import Path
from v25.common import ROOT, read, sha, digest, checked
from v25.gradient_audit1.common import gate as previous_gate
from v21.training_common import completed

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence'


def gate():
    training, old, previous, binding = previous_gate(5000)
    plan = checked(EV / 'plan.json')
    completed(plan['CPU_preflight_job'])
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert plan['checkpoint_sha256'] == binding['checkpoint_sha256']
    assert plan['validation_indices'] == previous['validation_indices']
    assert plan['domains'] == previous['domains']
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    return training, old, plan, binding

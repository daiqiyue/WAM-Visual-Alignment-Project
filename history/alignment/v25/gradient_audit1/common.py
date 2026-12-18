"""Fixed read-only gradient audit, independent of rollout outcomes."""
from pathlib import Path
from v25.common import HERE as BASE, ROOT, read, sha, digest, checked, gate as training_gate
from v21.training_common import completed

HERE=Path(__file__).resolve().parent

def gate(step):
    assert step in [500,5000]
    training,old=training_gate();plan=checked(HERE/'evidence/plan.json')
    assert plan['training_plan_sha256']==training['identity_sha256']
    completed(plan['CPU_preflight_job'])
    binding=read(HERE/'evidence'/f'binding_{step:05d}.json')
    assert binding['plan_sha256']==plan['identity_sha256'] and binding['step']==step
    assert sha(binding['checkpoint'])==binding['checkpoint_sha256']
    return training,old,plan,binding

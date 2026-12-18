"""Frozen endpoint-only audit; no training or rollout entry points."""
from pathlib import Path
from v21.common import ROOT, read, sha, digest, checked
from v21.training_common import completed

HERE = Path(__file__).resolve().parent


def gate():
    plan = checked(HERE / 'evidence/plan.json')
    proof = read(HERE / 'evidence/CPU_qualification.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    completed(proof['CPU_job'])
    for model in plan['models']:
        if model['checkpoint']:
            assert sha(model['checkpoint']) == model['checkpoint_sha256']
    return plan

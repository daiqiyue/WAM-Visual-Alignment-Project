"""Actual native-policy-IPC agreement on a locked qualification checkpoint."""
import json
import os
import numpy as np
from v6.data import Windows
from v6.readout import tensor_digest
from v34.evaluate_repair import Policy, install
from v34 import safe_storage
from .common import BASE, allocation, now, plan, location, sha, write
from .inference import restore


def main():
    allocation(); identity = plan(); safe_storage.BASE = BASE; safe_storage.storage_check(1_000_000_000)
    assert json.loads((BASE / 'shared_change_verified.json').read_text())['status'] == 'completed'
    checkpoint = location('delta','smallfit512') / 'step_00512_locked.pt'
    out = BASE / 'deployment_probe'; out.mkdir(exist_ok=False)
    runtime, contract = restore(out, 'delta', checkpoint, 512)
    before = tensor_digest(runtime.model.action_model)
    current = Windows('validation').get(0)['current']
    expected = runtime.predict_action(current,7)
    install(); policy = Policy(runtime,'delta'); policy.reset(); policy.ipc_preflight_active=True
    try: actual = policy.action(current,7)
    finally: policy.ipc_preflight_active=False
    assert np.array_equal(expected,actual) and expected.shape==(8,7)
    from isolated_render import test_ipc_equivalence
    ipc = test_ipc_equivalence(policy,out); assert ipc['passed']
    assert tensor_digest(runtime.model.action_model)==before
    reset=policy.reset();assert reset['counter']==0 and reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
    write(BASE/'deployment_verified.json',dict(status='completed',utc=now(),job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'],checkpoint_sha256=sha(checkpoint),inference_contract=contract,
        native_physical_equals_policy=True,IPC_equivalence=ipc,head_unchanged=True,reset=reset,
        no_optimizer_updates=True,new_rollouts=0))


if __name__=='__main__':main()

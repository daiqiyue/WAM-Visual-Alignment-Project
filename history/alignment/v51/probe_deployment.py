"""Validate the deployed label-free actor on a locked qualification checkpoint."""
import json
import os
import numpy as np
import torch
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.evaluate_repair import Policy, install
from v6.data import Windows
from v6.readout import tensor_digest
from .common import BASE
from .inference import restore


def main():
    allocation(); torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    identity = json.loads((BASE / 'deployment_plan.json').read_text())
    assert identity['identity_sha256'] == digest({k: v for k, v in identity.items() if k != 'identity_sha256'})
    for name, expected in identity['sources'].items(): assert sha(ROOT / name) == expected, name
    proof = json.loads((ROOT / 'alignment/v50/dinov3_smoke16_verified.json').read_text())
    assert proof['status'] == 'completed' and sha(proof['checkpoint']) == proof['checkpoint_sha256']
    safe_storage.BASE = BASE; safe_storage.storage_check(10_000_000)
    out = BASE / 'deployment_probe16'; out.mkdir(exist_ok=False)
    runtime, contract = restore(out, 'dinov3', proof['checkpoint'], 16, main=False)
    assert runtime.teacher is None and not hasattr(runtime.model, 'alignment_projector')
    before = tensor_digest(runtime.model.action_model)
    current = Windows('validation').get(0)['current']
    expected = runtime.predict_action(current, 7)
    install(); policy = Policy(runtime, 'dinov3'); policy.reset(); policy.ipc_preflight_active = True
    try: actual = policy.action(current, 7)
    finally: policy.ipc_preflight_active = False
    assert np.array_equal(expected, actual) and expected.shape == (8, 7) and np.isfinite(expected).all()
    from isolated_render import test_ipc_equivalence
    ipc = test_ipc_equivalence(policy, out); assert ipc['passed']
    assert tensor_digest(runtime.model.action_model) == before
    reset = policy.reset()
    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == 7
    write(BASE / 'deployment_verified.json', dict(status='completed', utc=now(), GPU_job=os.environ['SLURM_JOB_ID'],
        deployment_plan_sha256=identity['identity_sha256'], checkpoint_sha256=proof['checkpoint_sha256'],
        inference_contract=contract, native_physical_equals_policy=True, IPC_equivalence=ipc,
        original_action_head_unchanged=True, reset=reset, teacher_and_loss_projector_absent=True,
        no_optimizer_updates=True, new_rollouts=0, scope='Deployment contract on fixed16 checkpoint; no control-success claim.'))


if __name__ == '__main__':
    main()

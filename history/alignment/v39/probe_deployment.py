"""Two actual policy/IPC checks on locked512, no optimizer or rollout."""
import gc
import json
import os

import numpy as np
import torch
from v6.data import Windows
from v6.readout import tensor_digest
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.evaluate_repair import Policy, install
from .runtime import BASE
from .inference import restore


def main():
    allocation()
    plan = json.loads((BASE / 'deployment_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000)
    assert json.loads((BASE / 'qualification_verified.json').read_text())['status'] == 'completed'
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    install()
    from isolated_render import test_ipc_equivalence
    current = Windows('validation').get(0)['current']
    results = []
    for model in plan['models']:
        arm, checkpoint = model['arm'], model['checkpoint']
        assert sha(checkpoint) == model['sha256']
        out = BASE / 'deployment_probe' / arm
        out.mkdir(parents=True, exist_ok=False)
        runtime, contract = restore(out, arm, checkpoint, 512)
        before_head = tensor_digest(runtime.model.action_model)
        before_projector = tensor_digest(runtime.model.alignment_projector)
        native = runtime.predict_action(current, 7)
        assert runtime.model.action_model.routing_trace == list(range(8)) * 4
        policy = Policy(runtime, arm)
        reset = policy.reset()
        assert reset['counter'] == 0 and reset['RNG_seed'] == 7
        policy.ipc_preflight_active = True
        try:
            physical = policy.action(current, 7)
        finally:
            policy.ipc_preflight_active = False
        assert physical.shape == (8, 7) and np.isfinite(physical).all()
        assert np.array_equal(physical, native)
        ipc = test_ipc_equivalence(policy, out)
        assert before_head == tensor_digest(runtime.model.action_model)
        assert before_projector == tensor_digest(runtime.model.alignment_projector)
        assert not any(p.requires_grad for p in runtime.model.parameters())
        assert sha(checkpoint) == model['sha256']
        reset = policy.reset()
        assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0
        record = dict(arm=arm, checkpoint_sha256=model['sha256'], strict_contract=contract,
            native_physical_equals_policy=True, IPC_equivalence=ipc,
            head_unchanged=True, projector_unchanged=True, reset_after_probe=reset)
        write(out / 'result.json', record)
        results.append(record)
        del runtime, policy
        gc.collect(); torch.cuda.empty_cache()
    write(BASE / 'deployment_probe_result.json', dict(status='completed', utc=now(),
        job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'], models=results,
        updates=0, new_rollouts=0, actual_projector_retained=True, teacher_absent=True,
        actual_policy_and_IPC_bitwise_native=True, exact_routing=list(range(8)) * 4))
    print(json.dumps(dict(status='completed', models=2, updates=0, new_rollouts=0)), flush=True)


if __name__ == '__main__':
    main()

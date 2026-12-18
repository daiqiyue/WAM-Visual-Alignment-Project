"""GPU check of the actual evaluation adapter; no updates or simulator trials."""
import json
import numpy as np
import torch

from v6.data import Windows
from v6.readout import tensor_digest
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.evaluate_repair import Policy, install
from .inference import restore

BASE = ROOT / 'alignment/v37'


def main():
    allocation()
    plan = json.loads((BASE / 'deployment_probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    checkpoint = plan['checkpoint']
    assert sha(checkpoint) == plan['checkpoint_sha256']
    out = BASE / 'deployment_probe'
    assert not out.exists()
    out.mkdir()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    runtime, contract = restore(out, 'scratch_baseline', checkpoint, 5000)
    before = tensor_digest(runtime.model.action_model)
    current = Windows('validation').get(0)['current']
    native = runtime.predict_action(current, 7)
    assert runtime.model.action_model.routing_trace == list(range(8)) * 4
    policy = Policy(runtime, 'scratch_baseline')
    reset = policy.reset()
    assert reset['counter'] == 0 and reset['RNG_seed'] == 7
    policy.ipc_preflight_active = True
    try:
        physical = policy.action(current, 7)
    finally:
        policy.ipc_preflight_active = False
    assert np.array_equal(physical, native)
    assert physical.shape == (8, 7) and np.isfinite(physical).all()
    install()
    from isolated_render import test_ipc_equivalence
    result = test_ipc_equivalence(policy, out)
    after = tensor_digest(runtime.model.action_model)
    assert before == after
    assert not any(parameter.requires_grad for parameter in runtime.model.parameters())
    assert not policy.ipc_preflight_active
    reset = policy.reset()
    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000)
    report = dict(status='completed', utc=now(), job=__import__('os').environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], inference_contract=contract,
        actual_native_physical_actions_equal_policy=True, IPC_equivalence=result,
        full_head_parameters_unchanged=True, full_head_sha256=before,
        exact_routing=list(range(8)) * 4, updates=0, new_rollouts=0,
        no_true_future_policy_input=True, reset_after_probe=reset)
    write(BASE / 'deployment_probe_result.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

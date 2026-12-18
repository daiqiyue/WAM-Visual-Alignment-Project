"""Freeze and run CPU tests; never submit or admit GPU training."""
import json
import os
from pathlib import Path
import sys
import unittest
import torch
from v33.common import ROOT, now, sha, digest, write
from .test_cpu import Contracts

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not torch.cuda.is_available()
    assert not (BASE / 'contract.json').exists()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parent = json.loads((ROOT / 'alignment/v99_native_relation_main/plan.json').read_text())
    sources = parent['sources'].copy()
    for package in ['v103_action_key_relation', 'v104_action_key_runtime']:
        for path in (ROOT / 'alignment' / package).iterdir():
            if path.suffix in ['.py', '.sbatch']:
                sources[str(path.relative_to(ROOT))] = sha(path)
    contract = dict(utc=now(), version='v104_actual_key_runtime_CPU_only', sources=sources,
        source_feasibility='alignment/v103_action_key_relation/completed.json',
        source_feasibility_sha256=sha(ROOT / 'alignment/v103_action_key_relation/completed.json'),
        mechanism='One native action FM forward, retain actual8 frozen key outputs, no replay/additional actor parameters; teacher exclusively in loss',
        input='Original784memory/current+future-noise,8nativecross-attention readers; original DiT/QVLoRA/videoLoRA/bridges/action positions/sampler',
        methods=['none', 'current', 'future'], online_teacher=False, optimizer_updates=0,
        full_C0_GPU_integration='not run', full_C0_GPU_checkpoint_restore='not run',
        training_admitted=False, training_budget=None, new_checkpoints=0, new_rollouts=0,
        decision='Implementation and CPU contracts only while originalv100OOD completes. Do not launch new policy training automatically.')
    contract['identity_sha256'] = digest(contract)
    write(BASE / 'contract.json', contract)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    receipt = dict(status='completed_CPU_actual_key_runtime_contracts' if result.wasSuccessful() else 'failed_CPU_actual_key_runtime_contracts',
        utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], contract_sha256=contract['identity_sha256'],
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        real_vendored_action_class=True, random_reduced_width=True, native_blocks=16, memory_tokens=784,
        actual_full_C0_weights_loaded=False, full_C0_GPU_runtime='not run', full_C0_GPU_restore='not run',
        policy_optimizer_updates=0, new_rollouts=0, new_shared_assets=0, training_admitted=False)
    write(BASE / 'CPU_completed.json', receipt)
    sys.exit(not result.wasSuccessful())


if __name__ == '__main__':
    main()

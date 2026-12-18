import json
import os
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE / 'plan.json').exists()
    parent = ROOT / 'alignment/v104_action_key_runtime'
    receipt = json.loads((parent / 'CPU_completed.json').read_text())
    contract = json.loads((parent / 'contract.json').read_text())
    assert receipt['status'] == 'completed_CPU_actual_key_runtime_contracts'
    assert receipt['contract_sha256'] == contract['identity_sha256']
    assert receipt['tests'] == 7 and receipt['failures'] == receipt['errors'] == 0
    original = json.loads((ROOT / 'alignment/v103_action_key_relation/plan.json').read_text())
    capacity_path = ROOT / 'alignment/v100_native_relation_evaluation/ood_input_recovery/capacity_7170695.json'
    capacity = json.loads(capacity_path.read_text())
    assert capacity['status'] == 'completed_fresh_global_Shared_capacity_scan' and capacity['capacity']['passed']
    # Keep the full original2.15GB reserve and add another64MB for this probe.
    bound = 64_000_000
    total = capacity['capacity']['used_bytes'] + capacity['capacity']['anticipated_bytes'] + bound
    assert total < 400_000_000_000
    sources = contract['sources'].copy()
    for path in BASE.iterdir():
        if path.suffix in ['.py', '.sbatch']:
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    value = dict(utc=now(), version='v105_wholeC0_actual_action_keys_zero_optimizer_updates',
        sources=sources, CPU_runtime_contract_sha256=contract['identity_sha256'],
        samples=original['samples'], action_parity_train_indices=original['gradient_train_indices'],
        selection='Exact priorv103 clean20train/20validation fixed windows; no new outcome-dependent selection',
        tests=['commoninitialFP32trainables and frozenkeys', 'actualkeys equal existingprojectionreplay exactly',
               'actual versus replay H17 gradient within prelockedBF16 tolerance; exactness reported', 'all3trainablegroup action/currentaux/futureaux/videoFM gradient norms',
               'loss-onlyteacher and native4steps physicalaction parity on twofixedcleaninputs',
               'new validation function all20cleanwindows/all8readers/bothviews',
               'strict in-RAM parameter-only restore; no optimizer moments or nextupdate claim',
               'alltrainables unchanged and emptyoptimizerstate at end'],
        old_C0_KL_absolute_tolerance=5e-5,
        H17_gradient_relative_L2_maximum=.01,
        H17_gradient_cosine_minimum=.9999,
        diagnostic_weight_only=0.0028814234069235284,
        diagnostic_weight_scope='Priorv103 H17feature5% diagnostic only, not adopted training recipe or allparameter gradient percentage',
        maximum_new_Shared_bytes=bound, capacity_source=str(capacity_path),
        capacity_source_sha256=sha(capacity_path), conservative_total_bytes=total,
        optimizer_updates=0, new_policy_checkpoints=0, new_rollouts=0,
        full_nonzero_optimizer_restore='not run', policy_training_admitted=False,
        decision='Only wholeC0 forward/gradient/parameter-restore integration while originalOODruns. No optimizer.step, no new policy training or automatic budget expansion.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    write(BASE / 'CPU_completed.json', dict(status='completed_zero_update_source_capacity_lock',
          CPU_job=os.environ['SLURM_JOB_ID'], utc=now(), plan_sha256=value['identity_sha256'],
          conservative_total_bytes=total, new_GPU_training_updates=0))
    print('LOCKED_WHOLE_C0_ZERO_UPDATE_ONLY', flush=True)


if __name__ == '__main__':
    main()

"""Audit terminal zero-action attempts before running unchanged missing shards."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v100_native_relation_evaluation.common import ASSETS, BASE, checked_plan
from v100_native_relation_evaluation.ood_execution.dispatch import checked_dispatch

HERE = BASE / 'ood_input_recovery'
INDICES = (2, 4, 6, 8, 10, 12, 14, 16)
OLD_JOBS = (7170053, 7170056, 7170058, 7170061, 7170062, 7170063, 7170064, 7170049)
SOURCE_NAMES = ('__init__.py', 'recovery.py', 'preflight.py', 'CPU.sbatch', 'GPU.sbatch')


def audit():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (HERE / 'CPU_completed.json').exists()
    execution, protocol = checked_plan()
    budget = json.loads((BASE / 'budget.json').read_text())
    rows = []
    for index, job in zip(INDICES, OLD_JOBS):
        task = checked_dispatch(index)
        arm, shard = task['arm'], task['shard']
        status_path = BASE / 'evaluation' / arm / f'shard{shard}' / 'status.json'
        status = json.loads(status_path.read_text())
        assert status['status'] == 'infrastructure_error'
        assert status['completed_trials'] == 0 and status['results'] == []
        assert int(status['GPU_job']) == job
        assert 'inference_contract' not in status and 'checkpoint_sha256' not in status
        assert 'Canonical renderer reset mismatch' in status['error']
        assert status['no_policy_failure_imputed'] is True
        assert not (BASE / 'evaluation_claims' / arm / f'shard{shard}').exists()
        old_budget = [r for r in list(budget['active'].values()) + budget['history'] if str(r['job']) == str(job)]
        assert not old_budget
        accounting = subprocess.run(['sacct', '-j', str(job), '--format=JobIDRaw,State,ExitCode,ElapsedRaw', '-n', '-P'], capture_output=True, text=True, check=True).stdout
        root_rows = [line.split('|') for line in accounting.splitlines() if line.split('|')[0] == str(job)]
        assert len(root_rows) == 1 and root_rows[0][1] == 'FAILED' and root_rows[0][2] == '1:0', accounting
        reset = ASSETS / 'reset_probes' / arm / f'GPU_{job}'
        progress = json.loads((reset / 'progress.json').read_text())
        assert progress['policy_actions'] == 0 and len(progress['rows']) == 1
        fields = progress['rows'][0]['fields_exact']
        assert not fields['image_sha256'] and not fields['wrist_sha256']
        assert fields['proprio_sha256'] and fields['post_warmup_simulator_state_sha256'] and fields['instruction']
        for case_id in task['case_ids']:
            trial = ASSETS / 'rollouts' / arm / 'plus' / case_id
            assert not trial.exists() or not any(trial.iterdir()), trial
        archive = HERE / 'failed_attempts' / str(job)
        archive.mkdir(parents=True, exist_ok=False)
        files = {'status.json': status_path, 'reset_progress.json': reset / 'progress.json',
                 'EGL_CUDA_binding.json': reset / 'binding/EGL_CUDA_binding.json'}
        logs = list((BASE / 'ood_execution').glob(f'evaluate-7170049_{index}.log'))
        assert len(logs) == 1
        files['GPU.log'] = logs[0]
        for name, path in files.items():
            shutil.copy2(path, archive / name)
            assert sha(path) == sha(archive / name)
        inputs = list(reset.glob('*.npz'))
        assert len(inputs) == 1
        rows.append(dict(index=index, arm=arm, shard=shard, old_GPU_job=job,
                         actual_terminal_accounting=accounting, completed_trials=0,
                         policy_actions=0, model_loaded=False, no_budget_or_claim=True,
                         input=str(inputs[0]), input_sha256=sha(inputs[0]),
                         old_status_sha256=sha(status_path),
                         archive_sources_sha256={name: sha(path) for name, path in files.items()},
                         original_case_ids=task['case_ids']))
    # A complete fresh Shared scan, retaining the original conservative reserve.
    safe_storage.BASE = HERE
    capacity = safe_storage.storage_check(2_150_000_000)
    assert capacity['passed']
    plan = dict(utc=now(), purpose='Recover only original160 OOD cases never reached by eight terminal zero-action qualification failures',
                execution_plan_sha256=execution['identity_sha256'], protocol_sha256=protocol['identity_sha256'],
                sources={str((HERE / n).relative_to(ROOT)): sha(HERE / n) for n in SOURCE_NAMES},
                rows=rows, indices=list(INDICES), original_cases_to_restore=160,
                repeated_valid_policy_trials=0, checkpoint_step=5000,
                unchanged_model_cases_sampler_seeds_guards=True, max_recovery_GPUs=2,
                selected_node='compute-node',
                placement_basis='Actual strict canonical resets passed on two distinct allocations on this node; input qualification, never outcome selection. No claim every GPU is fixed.',
                preflight='Original four canonical resets in an isolated process before staging C0; unchanged evaluator repeats its own qualification',
                capacity=capacity, no_training_updates=True, no_new_scientific_cases=True)
    plan['identity_sha256'] = digest(plan)
    write(HERE / 'plan.json', plan)
    for index in INDICES:
        checked(index)
    subprocess.run(['bash', '-n', str(HERE / 'GPU.sbatch')], check=True)
    write(HERE / 'CPU_completed.json', dict(status='completed_terminal_zero_action_recovery_audit',
          CPU_job=os.environ['SLURM_JOB_ID'], utc=now(), plan_sha256=plan['identity_sha256'],
          audited_shards=8, unchanged_cases=160, policy_actions_repeated=0, capacity=capacity))


def checked(index, require_receipt=False):
    plan = json.loads((HERE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    if require_receipt:
        receipt = json.loads((HERE / 'CPU_completed.json').read_text())
        assert receipt['status'] == 'completed_terminal_zero_action_recovery_audit'
        assert receipt['plan_sha256'] == plan['identity_sha256']
    assert index in INDICES
    task = checked_dispatch(index)
    row = next(r for r in plan['rows'] if r['index'] == index)
    assert task['case_ids'] == row['original_case_ids']
    status_path = BASE / 'evaluation' / task['arm'] / f"shard{task['shard']}" / 'status.json'
    assert sha(status_path) == row['old_status_sha256'], 'Attempt already changed; inspect instead of duplicate recovery'
    assert not (BASE / 'evaluation_claims' / task['arm'] / f"shard{task['shard']}").exists()
    return task


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--audit', action='store_true'); parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.audit:
        assert args.index is None
        audit()
    else:
        task = checked(args.index, require_receipt=True)
        print(task['arm'], task['shard'], flush=True)


if __name__ == '__main__':
    main()

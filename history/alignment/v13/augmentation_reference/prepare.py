"""CPU-verify an existing1000-update augmentation-only checkpoint; never retrain."""
import argparse
import ast
import datetime
import os
from pathlib import Path
import json
import subprocess
from v13.orchestration.common import ROOT, BASE as EXP, read, sha, digest, write_new, verify_plan

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--submit', action='store_true'); args = parser.parse_args()
    parent = verify_plan(EXP / 'evidence/plan.json')
    authorization = read(EXP / 'evidence/budget_authorization.json')
    assert authorization['explicit_user_approval'] and authorization['user_budget_policy'].startswith('No user-imposed GPU-hour budget')
    old_path = ROOT / 'alignment/v12/budget1000/evidence/control1000_plan.json'
    old = verify_plan(old_path)
    checkpoint = ROOT / 'alignment/v8/outputs/full_data2000_attempt0/augmentation_only/seed0/step_01000_validation_locked.pt'
    import torch
    torch.set_num_threads(1); assert not torch.cuda.is_initialized()
    value = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert value['step'] == 1000 and value['initialization'] == read(checkpoint.parent / 'initialization.json')
    assert value['initialization']['mode'] == 'augmentation_only'
    assert value['coverage'] == old['matched_coverage']
    for key, expected in old['matched_initialization'].items(): assert value['initialization'][key] == expected
    assert all(torch.isfinite(t).all() for t in value['parameters'].values())
    assert all(torch.isfinite(t).all() for state in value['optimizer']['state'].values()
               for t in state.values() if torch.is_tensor(t))
    validation = read(checkpoint.parent / 'validation_01000.json')
    assert [r['sample'] for r in validation['samples']] == old['validation_metadata']['memory_consistency']['fixed_validation_samples']
    assert len(value['parameters']) == 336 and value['coverage']['unique_episodes'] == 308
    sources = dict(verify_plan(EXP / 'orchestration/evidence/pipeline_plan.json')['sources'])
    for path in list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch')):
        if path.suffix == '.py': ast.parse(path.read_text(), filename=str(path))
        sources[str(path.relative_to(ROOT))] = sha(path)
    model = dict(mode='augmentation_only', training_seed=0, step=1000, checkpoint=str(checkpoint),
                 shared_checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint))
    proof = dict(status='completed_CPU_existing_checkpoint_verified',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), CPU_job=os.environ.get('SLURM_JOB_ID'),
        finite_parameters=True, finite_optimizer=True, tensors=336,
        coverage=value['coverage'], fixed_validation_samples=[r['sample'] for r in validation['samples']],
        new_training_updates=0, new_policy_results=0)
    write_new(BASE / 'evidence/checkpoint_CPU.json', proof)
    plan = dict(models=[model], cases=parent['cases'], trials_per_model=30, max_new_rollouts=30,
        matched_training_steps=1000, sources=sources,
        evidence_sha256={str(old_path.relative_to(ROOT)): sha(old_path),
                        str((BASE / 'evidence/checkpoint_CPU.json').relative_to(ROOT)): sha(BASE / 'evidence/checkpoint_CPU.json')},
        max_GPU_seconds=7200, user_total_GPU_hour_cap=None,
        role='new evaluation of existing augmentation-only1000 reference; no training or formal-case rerun',
        selection='same original pre-GPU30 cases and fixed1000 step; before any calibrated-policy control outcome',
        no_change_to_original_v13_30_new_candidate_trial_protocol=True)
    assert plan['cases'] == old['cases'] and not torch.cuda.is_initialized()
    plan['identity_sha256'] = digest(plan)
    write_new(BASE / 'evidence/reference_plan.json', plan)
    if args.submit:
        reply = subprocess.check_output(['sbatch', '--parsable', str(BASE / 'evaluate.sbatch')], cwd=ROOT, text=True, timeout=20).strip()
        job = reply.split(';')[0]; assert job.isdigit()
        write_new(BASE / 'evidence/evaluation_job.json', dict(job_id=job, state='submitted_not_completed', plan_sha256=plan['identity_sha256']))
        reply = subprocess.check_output(['sbatch', '--parsable', '--dependency=afterany:' + job, str(BASE / 'report.sbatch')], cwd=ROOT, text=True, timeout=20).strip()
        cpu = reply.split(';')[0]; assert cpu.isdigit()
        write_new(BASE / 'evidence/report_job.json', dict(job_id=cpu, GPU_parent=job))
        print(json.dumps(dict(GPU=job, CPU=cpu, existing_checkpoint_step=1000, new_training_updates=0, max_new_reference_rollouts=30)), flush=True)
    else: print(json.dumps(dict(status='CPU_verified_reference_plan_frozen', new_training_updates=0)), flush=True)


if __name__ == '__main__': main()

"""Pin a clean wrist-weighting comparison and account for active shared reservations."""
import os

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v117_wrist_spatial import production as uniform

from .runtime import BASE


ASSETS = SHARED/'assets/cosmos_visual_alignment/v119_wrist_change'
PLAN = BASE/'production_plan.json'
PROOF = BASE/'qualification_verified.json'
RESERVE = 325_000_000  # Two scored milestones and at most one additional resource-resume file.
FIELDS = ('initial_parameters_sha256', 'native_plan_sha256', 'evaluation_protocol', 'evaluation_protocol_sha256',
          'full_validation_steps', 'full_validation_indices', 'quick_validation_steps', 'quick_validation_indices',
          'calibration_indices', 'desired_H17_ratio', 'checkpoint_limit_bytes', 'runtime_guard_seconds',
          'expected_coverage', 'clean_train_only', 'input_interface', 'inference_teacher', 'updates')


def build():
    ref = uniform.checked_plan()
    summary = uniform.read(PROOF)
    assert summary['status'] == 'verified_existing_GPU_qualification'
    qualification = BASE/f"GPU_{summary['GPU_job']}/completed.json"
    assert sha(qualification) == summary['final_result_sha256']
    assert uniform.read(qualification)['C0'] == ref['initial_parameters_sha256']
    assert ref['updates'] == 20_000 and max(ref['save_steps']) == ref['updates']
    sources = dict(ref['sources'])
    probe = uniform.read(BASE/'qualification_plan.json')
    assert all(sha(ROOT/name) == expected for name, expected in probe['sources'].items())
    sources.update(probe['sources'])
    owned = ('production.py', 'fit.py', 'FIT_GPU.sbatch', 'verify_fit.py', 'dispatch_fit.py', 'FIT_CPU.sbatch')
    sources.update({str((BASE/name).relative_to(ROOT)): sha(BASE/name) for name in owned})
    return dict({key: ref[key] for key in FIELDS}, uniform_plan_sha256=ref['identity_sha256'],
                qualification_sha256=sha(PROOF), sources=sources, scored_steps=[5000, 20000],
                reserve_bytes=RESERVE, objective='v119 wrist local temporal change weighting on frozen clean teacher',
                checkpoint_selection='Compare exact same step; no selection from OOD outcomes.',
                validation_guard='Report finite action deviation at all fixed points; keep exact same update budget.')


def checked_plan():
    plan = uniform.read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    ref = uniform.checked_plan()
    assert plan['uniform_plan_sha256'] == ref['identity_sha256']
    assert all(plan[key] == ref[key] for key in FIELDS)
    assert plan['qualification_sha256'] == sha(PROOF) and plan['reserve_bytes'] == RESERVE
    assert all(sha(ROOT/name) == value for name, value in plan['sources'].items())
    return plan


def reserve(plan):
    previous = uniform.reserve(uniform.checked_plan())
    reservations = dict(previous['reservations'])
    reservations['weighted_wrist_fit'] = max(0, plan['reserve_bytes']-used_bytes(ASSETS))
    safe_storage.BASE = BASE
    return dict(safe_storage.storage_check(sum(reservations.values())), reservations=reservations)


def admit():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    plan = build()
    plan['identity_sha256'] = digest(plan)
    with storage_snapshot_lock():
        evidence = reserve(plan)
        write(PLAN, plan)
        checked_plan()
    write(BASE/'capacity_admission.json', dict(utc=now(), status='weighted_fit_capacity_admitted',
          CPU_job=os.environ['SLURM_JOB_ID'], CPU_step=os.environ.get('SLURM_STEP_ID'),
          capacity=evidence, plan_sha256=sha(PLAN), new_rollouts=0, retained_updates=0))


if __name__ == '__main__':
    admit()

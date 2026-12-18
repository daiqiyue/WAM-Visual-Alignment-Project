"""Use the fixed native comparison plan with distinct wrist-only artifacts."""
import os

from evaluation_exposure.install_heldout_scene_assets import reservations
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v114_dino_spatial_relation.production import ASSETS as UNIFORM_ASSETS, checked_plan as uniform_plan, read
from v115_replan4.common import ASSET_LIMIT as REPLAN_LIMIT, ASSETS as REPLAN_ASSETS, BASE as REPLAN_BASE

from .runtime import BASE

ASSETS = SHARED / 'assets/cosmos_visual_alignment/v117_wrist_spatial'
PLAN = BASE / 'production_plan.json'
PROOF = BASE / 'GPU_7187644/completed.json'
INTERVENTION = ROOT / 'alignment/v116_view_intervention/results/summary.json'
CONTROLLED_FIELDS = (
    'native_plan_sha256', 'initial_parameters_sha256', 'baseline_result', 'baseline_result_sha256',
    'evaluation_protocol', 'evaluation_protocol_sha256', 'clean_train_only', 'updates', 'save_steps',
    'full_validation_steps', 'full_validation_indices', 'quick_validation_steps', 'quick_validation_indices',
    'calibration_indices', 'desired_H17_ratio', 'checkpoint_limit_bytes', 'training_reserve_bytes',
    'evaluation_reserve_bytes', 'runtime_guard_seconds', 'predeclared_action_FM_guard', 'expected_coverage',
    'inference_teacher', 'input_interface',
)


def build():
    control = uniform_plan()
    proof = read(PROOF)
    assert proof['status'] == 'actual_C0_wrist_only_training_path_verified'
    assert proof['exact_optimizer_and_RNG_replay'] and proof['inference_teacher_removal_exact']
    assert proof['initial_parameters_sha256'] == control['initial_parameters_sha256']
    assert proof['gradient_evidence']['external_H17_aux_grad'] == 0
    assert proof['gradient_evidence']['shared_video_LoRA_aux_grad'] > 0
    assert all(sha(BASE / name) == h for name, h in proof['verified_sources'].items())
    findings = read(INTERVENTION)
    assert findings['exact_pairs'] == 120 and findings['optimizer_updates'] == 0
    assert findings['status'] == 'verified_single_view_first_action_intervention'
    new_files = ['production.py', 'train.py', 'verify_production.py', 'FIT_CPU.sbatch', 'TRAIN_GPU.sbatch']
    sources = dict(control['sources'])
    sources.update({str((BASE / name).relative_to(ROOT)): h for name, h in proof['verified_sources'].items()})
    sources.update({str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in new_files})
    sources[str(INTERVENTION.relative_to(ROOT))] = sha(INTERVENTION)
    values = {key: control[key] for key in CONTROLLED_FIELDS}
    return dict(values, sources=sources, uniform_production_sha256=control['identity_sha256'],
                qualification_sha256=sha(PROOF), teacher_scope='H17 wrist only; both native cameras read by policy',
                model_selection='Minimum full142 clean action FM across fixed four milestones')


def checked_plan():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    control = uniform_plan()
    assert p['uniform_production_sha256'] == control['identity_sha256']
    assert all(p[key] == control[key] for key in CONTROLLED_FIELDS)
    assert p['qualification_sha256'] == sha(PROOF)
    assert all(sha(ROOT / name) == value for name, value in p['sources'].items())
    return p


def reserve(p):
    remaining = reservations()
    remaining.pop('new_assets')
    target = p['training_reserve_bytes'] + p['evaluation_reserve_bytes']
    remaining['uniform_spatial'] = max(0, target - used_bytes(UNIFORM_ASSETS))
    remaining['wrist_spatial'] = max(0, target - used_bytes(ASSETS))
    if not (REPLAN_BASE / 'results/summary.json').is_file():
        remaining['replan_trial_videos'] = max(0, REPLAN_LIMIT - used_bytes(REPLAN_ASSETS))
    safe_storage.BASE = BASE
    return dict(safe_storage.storage_check(sum(remaining.values())), reservations=remaining)


if __name__ == '__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    p = build()
    p['identity_sha256'] = digest(p)
    with storage_snapshot_lock():
        measured = reserve(p)
        write(PLAN, p)
        assert checked_plan() == p
    write(BASE / 'capacity_admission.json', dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          status='wrist_fit_inputs_and_capacity_verified', plan_sha256=sha(PLAN), measurement=measured,
          actual_training_updates=0, new_rollouts=0))

"""Pinned clean-only run definition and capacity accounting."""
import json
from pathlib import Path

from v33.common import ROOT, SHARED, digest, sha, write
from v34 import safe_storage
from v107_action_key_main.common import BASE as NATIVE, plan as native_plan
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from evaluation_exposure.install_heldout_scene_assets import reservations

BASE = Path(__file__).resolve().parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v114_dino_spatial_relation'
PLAN = BASE / 'production_plan.json'


def read(path):
    return json.loads(Path(path).read_text())


def build():
    from v6.data import Windows
    native = native_plan()
    qualification = BASE / 'GPU_7186556/completed.json'
    proof = read(qualification)
    assert proof['status'] == 'native_H17_DINOv2_spatial_full_C0_GPU_verified'
    assert proof['exact_next_step_parameters_optimizer_rng'] and proof['teacher_removal_actions_exact']
    assert all(sha(ROOT / name) == value for name, value in proof['sources'].items())
    baseline = read(NATIVE / 'none_completed.json')
    assert sha(baseline['result']) == baseline['sha256']
    original = read(baseline['result'])
    initial = native['common_initial_trainables_sha256']
    assert original['common_initial_trainables_sha256'] == proof['matching_native_initialization_sha256'] == initial
    assert original['updates'] == native['updates'] == 20000
    protocol = ROOT / 'alignment/v110_key_selected_evaluation/evaluation_protocol.json'
    val_indices = native['full_validation_indices']
    assert len(val_indices) == 142
    data = Windows('train')
    lengths = {e['episode_index']: e['length'] for group in data.groups.values() for e in group}
    bins = {task: [] for task in range(10)}
    for i in range(1000):
        row = data.spec(i)
        task = row['task_index']
        if len(bins[task]) < 2 and row['frame'] + 8 < lengths[row['episode_index']]:
            bins[task].append(i)
        if all(len(group) == 2 for group in bins.values()):
            break
    calib = sorted(i for group in bins.values() for i in group)
    assert len(calib) == 20
    sources = dict(native['sources'])
    sources.update(proof['sources'])
    for path in (BASE/'production.py', BASE/'train.py', BASE/'TRAIN_GPU.sbatch',
                 ROOT/'alignment/v113_grouped_patch_alignment/teacher.py',
                 ROOT/'alignment/evaluation_exposure/install_heldout_scene_assets.py'):
        sources[str(path.relative_to(ROOT))] = sha(path)
    assert all(sha(ROOT/name)==value for name,value in sources.items())
    return dict(sources=sources, native_plan_sha256=native['identity_sha256'], qualification_sha256=sha(qualification),
                initial_parameters_sha256=initial, baseline_result=baseline['result'], baseline_result_sha256=baseline['sha256'],
                evaluation_protocol=str(protocol), evaluation_protocol_sha256=sha(protocol), clean_train_only=True,
                updates=20000, save_steps=native['save_steps'], full_validation_steps=native['full_validation_steps'],
                full_validation_indices=val_indices, quick_validation_steps=native['short_validation_steps'],
                quick_validation_indices=native['short_validation_indices'], calibration_indices=calib,
                desired_H17_ratio=.1, checkpoint_limit_bytes=104_000_000, training_reserve_bytes=550_000_000,
                evaluation_reserve_bytes=650_000_000, runtime_guard_seconds=900,
                predeclared_action_FM_guard=native['maximum_validation_degradation_ratio'],
                expected_coverage=native['planned_coverage'],
                inference_teacher=False, input_interface='unchanged native H17 and eight residual readers')


def checked_plan():
    plan = read(PLAN)
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert all(sha(ROOT / name) == value for name, value in plan['sources'].items())
    assert sha(plan['evaluation_protocol']) == plan['evaluation_protocol_sha256']
    assert sha(plan['baseline_result']) == plan['baseline_result_sha256']
    return plan


def reserve(plan):
    reserve = reservations()
    reserve.pop('new_assets')  # The locked scene closure is already installed.
    reserve['new_spatial_experiment'] = max(0, plan['training_reserve_bytes']+plan['evaluation_reserve_bytes']-used_bytes(ASSETS))
    safe_storage.BASE = BASE
    result = safe_storage.storage_check(sum(reserve.values()))
    return dict(result, all_reservations=reserve)


if __name__ == '__main__':
    import os
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not PLAN.exists()
    p = build()
    p['identity_sha256'] = digest(p)
    with storage_snapshot_lock():
        measured = reserve(p)
    write(PLAN, p)
    readback = checked_plan()
    assert readback == p
    write(BASE / f"production_CPU_{os.environ['SLURM_JOB_ID']}.json",
          dict(status='production_clean_plan_and_capacity_verified', plan_sha256=sha(PLAN),
               measurement=measured, actual_training_updates=0, new_rollouts=0))

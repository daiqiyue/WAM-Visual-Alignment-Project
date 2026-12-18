"""The fixed comparison uses old native 8-step records and new 4-step runs."""
from collections import defaultdict
from pathlib import Path
import json
import os

from v33.common import ROOT, SHARED, digest, now, sha, write
from v100_native_relation_evaluation.common import BASE as REFERENCE, checked_plan as baseline_protocol

BASE = Path(__file__).resolve().parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v115_replan4'
PLAN = BASE / 'plan.json'
SALT = 'v115 outcome-independent four-step paired pilot'
CATEGORY_COUNT = 4
CASE_BYTES = 64_000_000
ASSET_LIMIT = 350_000_000


def read(path):
    return json.loads(Path(path).read_text())


def seeds(chunk):
    anchor, inner = divmod(chunk, 2)
    video = 7 + anchor + (1_000_000 if inner else 0)
    return video, video + 1


def select(cases):
    groups = defaultdict(list)
    for row in cases:
        groups[(row['task_index'], row['category'])].append(row)
    assert len(groups) == 10 * CATEGORY_COUNT
    return [min(groups[key], key=lambda c: digest([SALT, c['case_id']])) for key in sorted(groups)]


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    execution, original = baseline_protocol()
    assert execution['identity_sha256'] == plan['baseline_execution_sha256']
    assert original['identity_sha256'] == plan['baseline_protocol_sha256']
    assert [r['case'] for r in plan['cases']] == select(original['cases'])
    return plan, original


def build():
    """Lock cases first, then read the corresponding incumbent outcomes."""
    import csv

    from v100_native_relation_evaluation.audit import check_trial
    from v100_native_relation_evaluation.inference import pinned_model

    execution, original = baseline_protocol()
    selected = select(original['cases'])
    assert len(selected) == 40 and {r['task_index'] for r in selected} == set(range(10))
    assert [seeds(2*i) for i in range(65)] == [(7+i, 8+i) for i in range(65)]
    assert len({seeds(i)[0] for i in range(130)}) == 130
    complete = read(REFERENCE / 'full_completed.json')
    assert sha(complete['summary']) == complete['sha256']
    assert read(complete['summary'])['valid_rollouts'] == 420
    _, model = pinned_model('none')
    known = REFERENCE / 'full_results/rollouts.csv'
    with known.open(newline='') as f:
        index = {row['case_id']: row for row in csv.DictReader(f) if row['arm'] == 'none'}
    proof = []
    for case in selected:
        old = index[case['case_id']]
        dest = Path(old['metadata']).parent
        paired = check_trial(dest, case, model, original['identity_sha256'])
        assert paired['metadata_sha256'] == old['metadata_sha256'] and paired['success'] == int(old['success'])
        trace = dest / 'action_trace.jsonl'
        with trace.open() as f:
            first = json.loads(f.readline())
        assert (first['video_seed'], first['action_seed']) == seeds(0)
        proof.append(dict(case=case, old_metadata=old['metadata'], old_metadata_sha256=old['metadata_sha256'],
                          old_trace_sha256=sha(trace), old_first_action_sha256=first['action_sha256']))
    source_paths = [BASE / name for name in ('common.py', 'renderer.py', 'evaluate.py', 'audit.py', 'GPU.sbatch', 'CPU.sbatch')]
    source_paths.extend(ROOT / name for name in ('phase1/scripts/run_diagnostic.py',
        'alignment/scripts/evaluate_plus.py', 'alignment/expanded_plus/environment.py',
        'alignment/v100_native_relation_evaluation/inference.py', 'alignment/v94_parallel_predictive_evaluation/reset_probe.py'))
    plan = dict(utc=now(), baseline_checkpoint_sha256=model['sha256'], baseline_step=5000,
                baseline_execution_sha256=execution['identity_sha256'], baseline_protocol_sha256=original['identity_sha256'],
                source_results_sha256=sha(known), sources={str(x.relative_to(ROOT)): sha(x) for x in source_paths},
                cases=proof, selection_rule=SALT, executed_action_intervals=[8, 4], predicted_horizon=8,
                same_seed_at_shared_time_steps=True, shared_storage_limit_bytes=ASSET_LIMIT,
                per_trial_reservation_bytes=CASE_BYTES, scope='Exposed LIBERO-10/Long dev, one case per task and category. No training updates.')
    plan['identity_sha256'] = digest(plan)
    return plan


def admit():
    from evaluation_exposure.install_heldout_scene_assets import reservations
    from v34 import safe_storage
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v112_fresh_head_evaluation.budget import used_bytes
    from v114_dino_spatial_relation.production import ASSETS as SPATIAL, checked_plan as spatial_plan

    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    plan = build()
    # This upper estimate sums the largest observed artifacts for each selected case.
    counts = defaultdict(list)
    historical = ROOT / 'alignment/v112_fresh_head_evaluation/historical_case_bytes.json'
    for row in read(historical)['measurements']:
        counts[row['case_id']].append(row['bytes'])
    estimate = sum(max(counts[r['case']['case_id']]) for r in plan['cases'])
    assert estimate + CASE_BYTES < ASSET_LIMIT
    other = spatial_plan()
    with storage_snapshot_lock():
        all_current = reservations()
        all_current.pop('new_assets')  # The locked official assets were installed.
        all_current['spatial'] = max(0, other['training_reserve_bytes'] + other['evaluation_reserve_bytes']-used_bytes(SPATIAL))
        all_current['four_step'] = ASSET_LIMIT
        safe_storage.BASE = BASE
        measurement = safe_storage.storage_check(sum(all_current.values()))
        write(PLAN, plan)
        assert checked()[0] == plan
        write(BASE / 'admission.json', dict(status='capacity_and_reference_verified', CPU_job=os.environ['SLURM_JOB_ID'],
              identity_sha256=plan['identity_sha256'], acquisition=measurement, all_reservations=all_current,
              estimated_existing_case_upper_sum_bytes=estimate))


if __name__ == '__main__':
    admit()

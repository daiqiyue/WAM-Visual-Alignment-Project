"""Audit first-action sensitivity on the completed 40-case native background set."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import now, sha, write
from v100_native_relation_evaluation.audit import check_trial
from v100_native_relation_evaluation.common import BASE as NATIVE, checked_plan

from .common import BASE

COMMON_HORIZON = 160


def read(path):
    return json.loads(path.read_text())


def command_changes(actions):
    return int(np.count_nonzero(np.diff(actions[:, 6])))


def summarize(rows):
    return dict(trials=len(rows), translation_RMS_median=median(row['first8_translation_RMS'] for row in rows),
                rotation_RMS_median=median(row['first8_rotation_RMS'] for row in rows),
                gripper_transitions_median=median(row['gripper_transitions'] for row in rows),
                common_horizon_gripper_transitions_median=median(row['common_horizon_gripper_transitions'] for row in rows))


def main():
    _, protocol = checked_plan()
    cases = {row['case_id']: row for row in protocol['cases']}
    source = NATIVE / 'full_results/rollouts.csv'
    with source.open(newline='') as stream:
        baseline = {row['case_id']: row for row in csv.DictReader(stream) if row['arm'] == 'none'}
    assert len(baseline) == 140
    done = read(NATIVE / 'full_completed.json')
    assert sha(done['summary']) == done['sha256'] and read(Path(done['summary']))['valid_rollouts'] == 420
    inputs = [case for case in cases.values() if case['category'] in ('Clean', 'Background Textures')]
    assert len(inputs) == 60
    actual = {}
    for case in inputs:
        key = case['case_id']
        old = baseline[key]
        directory = Path(old['metadata']).parent
        model = dict(arm='none', sha256=old['checkpoint_sha256'])
        audited = check_trial(directory, case, model, protocol['identity_sha256'])
        assert audited['metadata_sha256'] == old['metadata_sha256'] and audited['success'] == int(old['success'])
        actual[key] = (audited, read(directory / 'first_current_before_guard.json')['actual'],
                       np.load(directory / 'actions.npy', allow_pickle=False))
    rows = []
    for case in (case for case in inputs if case['category'] == 'Background Textures'):
        key, task, init = case['case_id'], case['task_index'], case['spec']['init_state_id']
        clean_key = f'clean_t{task:02d}_i{init:02d}'
        bg, bg_start, actions = actual[key]
        clean, clean_start, clean_actions = actual[clean_key]
        matched = {field: bg_start[field] == clean_start[field] for field in bg_start}
        assert clean['success'] and matched['proprio_sha256'] and matched['instruction']
        assert matched['post_warmup_simulator_state_sha256']
        assert not matched['image_sha256'] and not matched['wrist_sha256']
        assert min(len(actions), len(clean_actions)) >= COMMON_HORIZON
        change = actions[:8] - clean_actions[:8]
        rows.append(dict(case_id=key, task_index=task, clean_case=clean_key, success=bg['success'], steps=bg['steps'],
            first8_translation_RMS=float(np.sqrt(np.square(change[:, :3]).mean())),
            first8_rotation_RMS=float(np.sqrt(np.square(change[:, 3:6]).mean())),
            first8_gripper_different=int(np.count_nonzero(change[:, 6])),
            gripper_transitions=command_changes(actions), clean_gripper_transitions=command_changes(clean_actions),
            common_horizon_gripper_transitions=command_changes(actions[:COMMON_HORIZON]),
            same_initial_physics=True, independent_background_source_sha256=bg['metadata_sha256'],
            independent_clean_source_sha256=clean['metadata_sha256']))
    success = [row for row in rows if row['success']]
    failure = [row for row in rows if not row['success']]
    assert len(rows) == 40 and len(success) == 12
    measures = {}
    for field in ('first8_translation_RMS', 'first8_rotation_RMS'):
        # Direction predeclared as larger initial deviation predicting failure.
        all_pairs = [(b[field], a[field]) for b in failure for a in success]
        matched_task = [(b[field], a[field]) for b in failure for a in success if b['task_index'] == a['task_index']]
        measures[field] = dict(
            pooled_concordance=sum((x > y) + .5*(x == y) for x,y in all_pairs) / len(all_pairs),
            within_task_concordance=sum((x > y) + .5*(x == y) for x,y in matched_task) / len(matched_task),
            within_task_comparisons=len(matched_task))
    result = dict(utc=now(), baseline='native no alignment 5000 fixed', protocol_sha256=protocol['identity_sha256'],
        source_sha256=sha(source), all_40_exact_start_physics=True, success=summarize(success), failure=summarize(failure),
        common_horizon_steps=COMMON_HORIZON,
        tasks_with_both_outcomes=sorted({row['task_index'] for row in failure} & {row['task_index'] for row in success}),
        concordance=measures, rows=rows, new_rollouts=0,
        interpretation='Command magnitudes and gripper transitions, not measured grasps or post-start state equivalence. Exposed dev only.')
    write(BASE / 'native_background_readback.json', result)
    print({key: result[key] for key in ('success', 'failure', 'concordance')})


if __name__ == '__main__':
    main()

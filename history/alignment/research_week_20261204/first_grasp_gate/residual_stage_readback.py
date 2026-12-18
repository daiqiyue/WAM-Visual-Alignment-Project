"""Join exact physical replays for every common failure left after the first-grasp return."""

from collections import Counter
from pathlib import Path

from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
EXPOSURE = HERE/'residual_coverage.json'
SCORES = HERE/'direct_verified.json'
SHARED_FAILURES = HERE.parent/'layout_support_diagnostic/broad_stages_CPU_7601037/verified.json'
SWITCHES = HERE/'physical_CPU_7609209/verified.json'
DESTINATION = HERE/'residual_stage_readback.json'


def obligations(trace):
    assert trace['outcome'] == 0 and trace['steps'] == 520
    failures = []
    for row in trace['predicates']:
        if row['at_end']:
            continue
        operator, primary, *_ = row['goal']
        subject = trace['subjects'].get(primary)
        if row['first_true_step'] is not None or row['initially']:
            stage = 'lost_previous_goal'
        elif operator.lower() not in {'on','in'} or not subject or not subject['movable']:
            stage = 'fixture_or_other_goal'
        elif subject['sustained_bilateral_closed_step'] is None:
            stage = 'no_sustained_grasp'
        elif subject['moves_two_cm_step'] is None:
            stage = 'grasp_without_substantial_motion'
        else:
            stage = 'grasp_and_motion_without_goal'
        failures.append(dict(goal=row['goal'], stage=stage, first_true_step=row['first_true_step'],
            first_grasp_step=subject['sustained_bilateral_closed_step'] if subject else None,
            first_two_cm_step=subject['moves_two_cm_step'] if subject else None))
    assert failures
    return failures


def main():
    coverage, scores, original, returned = map(read,(EXPOSURE,SCORES,SHARED_FAILURES,SWITCHES))
    assert coverage['sources'][str(SCORES)] == sha(SCORES)
    assert original['new_policy_rollouts'] == returned['new_policy_rollouts'] == 0
    assert original['plus_training_inputs'] == returned['plus_training_inputs'] == 0
    before = {r['case']:r for r in original['rows']}
    changed = {r['case']:r for r in returned['rows']}
    actual = {r['case']:r for r in scores['rows']}
    assert len(before) == len(original['rows']) == 49 and len(changed) == len(returned['rows']) == 23
    rows = []
    for cid in sorted(coverage['unidentified_failures']):
        placed = before[cid]
        switch = changed.get(cid)
        assert placed['category'] == actual[cid]['category'] != 'Clean' and not actual[cid]['guarded']
        assert (switch is not None) == (actual[cid]['receipt'] is not None)
        if switch:
            assert switch['original'] == placed['actors']['router']
            active, active_label = switch['guarded'], 'returned_to_native'
        else:
            active, active_label = placed['actors']['router'], 'unchanged_router'
        trace = {key:obligations(r) for key,r in
                 dict(native=placed['actors']['native'],router=placed['actors']['router'],guarded=active).items()}
        rows.append(dict(case=cid,category=placed['category'],executed_guard=active_label, unresolved=trace))
    assert len(rows) == 45 and len({r['case'] for r in rows}) == 45
    metrics = {}
    for group in sorted({r['category'] for r in rows}) + ['All shared OOD failures']:
        subset = [r for r in rows if r['category'] == group or group == 'All shared OOD failures']
        by_arm = {}
        for arm in ('native','router','guarded'):
            stages = [[g['stage'] for g in r['unresolved'][arm]] for r in subset]
            by_arm[arm] = dict(unmet_goal_instances=dict(Counter(x for trial in stages for x in trial)),
                               cases_with_stage=dict(Counter(x for trial in stages for x in set(trial))),
                               cases_with_only_stage=dict(Counter(trial[0] for trial in stages if len(set(trial)) == 1)))
        metrics[group] = dict(cases=len(subset), by_arm=by_arm)
    write(DESTINATION, dict(sources={str(p):sha(p) for p in (EXPOSURE,SCORES,SHARED_FAILURES,SWITCHES,Path(__file__))},
                            metrics=metrics,rows=rows,new_policy_rollouts=0,plus_training_inputs=0))
    print(metrics['All shared OOD failures'],flush=True)


if __name__ == '__main__':
    main()

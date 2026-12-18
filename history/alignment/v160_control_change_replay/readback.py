"""Compare the first movable object and individual goal predicates across replays."""

import numpy as np

from v33.common import now, sha, write
from .replay_pairs import BASE, FAMILIES, checked, read


def first_clean_object(telemetry):
    candidates = [(row['movement_over_2cm'], name) for name,row in telemetry['subjects'].items()
                  if row['movable'] and row['movement_over_2cm'] is not None]
    return min(candidates)[1] if candidates else None


def milestones(trace, subject):
    physical = trace['telemetry']
    position = physical['subjects'].get(subject)
    return dict(success=trace['success'], steps=trace['steps'], first_contact=None if position is None else position['first_finger_contact'],
                first_bilateral=None if position is None else position['first_bilateral_contact'],
                first_move_2cm=None if position is None else position['movement_over_2cm'],
                max_rise_m=None if position is None else position['max_vertical_rise_metres'],
                goals=[dict(predicate=label, initial=initial, first_true=at, final=end) for label,initial,at,end in
                       zip(physical['goals'],physical['initial_goals'],physical['first_true'],physical['final_goals'],strict=True)])


def result():
    plan = checked()
    source = BASE / 'verified.json'
    verified = read(source)
    assert verified['new_scored_rollouts'] == verified['training_updates'] == 0
    assert verified['paired_clean'] == plan['paired_clean'] and len(verified['results']) == 4
    output = {}
    for family,(_, left, right, _) in FAMILIES.items():
        a,b = (verified['results'][f'{family}/{arm}']['results'] for arm in (left,right))
        result_rows = []
        for case,clean in plan['paired_clean'].items():
            clean_start = a[clean]['telemetry']
            traces = (a[case], b[case], a[clean], b[clean])
            physical = [r['telemetry'] for r in traces]
            assert all(r['goals'] == clean_start['goals'] and r['initial_goals'] == clean_start['initial_goals'] for r in physical)
            assert all(r['subject_bodies'] == clean_start['subject_bodies'] for r in physical)
            assert all(np.allclose(r['initial_subject_xyz'], clean_start['initial_subject_xyz'], rtol=0, atol=1e-10) for r in physical)
            subject=first_clean_object(clean_start)
            left_result,right_result,left_clean,right_clean=(milestones(r,subject) for r in traces)
            outcome='same' if left_result['success']==right_result['success'] else 'gain' if right_result['success'] else 'loss'
            signal = None
            if outcome!='same' and subject is not None:
                failure,success=(left_result,right_result) if outcome=='gain' else (right_result,left_result)
                signal = dict(first_move_missing_in_failed_trajectory=failure['first_move_2cm'] is None and success['first_move_2cm'] is not None,
                              failed_goal_predicates_never_reached=[r['predicate'] for r in failure['goals'] if not r['initial'] and r['first_true'] is None],
                              failed_goal_predicates_lost=[r['predicate'] for r in failure['goals'] if r['first_true'] is not None and not r['final']])
            result_rows.append(dict(case=case, clean=clean, comparison=outcome, first_required_object_moved_in_clean=subject,
                               control=left_result, candidate=right_result, control_clean=left_clean,candidate_clean=right_clean,
                               observation_based_signal=signal))
        output[family] = result_rows
    path = BASE / 'milestone_pairs.json'
    assert not path.exists()
    write(path, dict(utc=now(), source_sha256=sha(source), groups=output, new_scored_rollouts=0,
                     scope='selected discrepancies in exposed background cases and their exact clean starts; physical states diverge after different actions'))
    print({k:[(r['case'],r['comparison'],r['observation_based_signal']) for r in v] for k,v in output.items()},flush=True)


if __name__ == '__main__':
    result()

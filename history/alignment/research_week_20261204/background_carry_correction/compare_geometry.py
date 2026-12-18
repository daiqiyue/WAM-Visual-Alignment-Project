"""Read actual gripper transitions and pre-opening geometry in each carry arm."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .run import PLAN, RESULT


def index(placement):
    return {(tuple(r['goal']),x['action_index']): x for r in placement for x in r.get('openings',[])}


def analyse(source):
    original=read(RESULT)
    comparison=read(source)
    assert comparison['plan']==sha(PLAN) and comparison['new_policy_rollouts']==0
    baseline={(r['case'],r['order']):r['result'] for r in original['rows']}
    grouped=defaultdict(list)
    rows=[]
    for trial in comparison['rows']:
        key=(trial['case'],trial['order'])
        original_index=index(baseline[key]['placement'])
        other_indices={arm:index(result['placement']) if 'placement' in result else original_index
                       for arm,result in trial['compared'].items()}
        for event in trial['eligible_windows']:
            identifier=(tuple(event['goal']),event['opening'])
            original_measure=original_index[identifier]
            estimates={arm:by_event.get(identifier) for arm,by_event in other_indices.items()}
            row=dict(case=trial['case'],order=trial['order'],category=trial['category'],
                     goal=event['goal'],opening=event['opening'],original=original_measure,**estimates)
            grouped[trial['category']].append(row)
            rows.append(row)
    metrics={}
    for group,cases in sorted(grouped.items()):
        matched=[r for r in cases if all(r[x] is not None for x in ('late','earlier'))]
        means={}
        for arm in ('original','late','earlier'):
            measurements=[r[arm] for r in matched]
            means[arm]=dict(horizontal_cm=mean(r['xy_error_cm'] for r in measurements),
                            vertical_cm=mean(r['height_error_cm'] for r in measurements),
                            both_inside=sum(r['within_xy'] and r['within_height'] for r in measurements)
                            ) if measurements else None
        deltas=[r['earlier']['xy_error_cm']-r['late']['xy_error_cm'] for r in matched]
        metrics[group]=dict(all_original_events=len(cases),matched_all_arms_events=len(matched),
                            still_held_at_original_opening={k:sum(r[k] is not None for r in cases)
                                                           for k in ('original','late','earlier')},
                            matched_mean_errors=means,
                            median_earlier_minus_late_horizontal_cm=median(deltas) if deltas else None)
    output=source.with_name('matched_openings.json')
    write(output,dict(comparison=sha(source),original_replay=sha(RESULT),metrics=metrics,rows=rows,
                      diagnostic_only=True,plus_training_inputs=0,new_policy_rollouts=0))
    print(metrics,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    analyse(parser.parse_args().source)

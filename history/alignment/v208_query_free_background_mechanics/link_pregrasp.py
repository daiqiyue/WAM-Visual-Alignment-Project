"""Compare existing same-state diagnostics across observed physical failure phases."""

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median


BASE = Path(__file__).resolve().parent
INPUTS = {
    'mechanics': BASE / 'all_goal_subjects_20261122.json',
    'time': BASE.parent / 'v325_temporal_background_causality/verified.json',
    'space': BASE.parent / 'v330_current_background_components/verified.json',
    'location': BASE.parent / 'v321_grasp_background_transfer/verified.json',
}


def task_interval(rows, first, second):
    differences = defaultdict(list)
    for row in rows:
        differences[row['task']].append(row[first] - row[second])
    by_task = [mean(group) for _, group in sorted(differences.items())]
    rng = Random(223)
    samples = sorted(mean(rng.choices(by_task, k=len(by_task))) for _ in range(10000))
    return dict(tasks=len(by_task), task_equal_diff=mean(by_task), descriptive_percentile95=[samples[250], samples[9749]])


def main():
    data, hashes = {}, {}
    for name, path in INPUTS.items():
        raw = path.read_bytes()
        data[name], hashes[str(path)] = json.loads(raw), sha256(raw).hexdigest()
    physical = {row['case']: row for row in data['mechanics']['rows']}
    space = {(r['case'], r['lead']): r for r in data['space']['rows'].values()}
    time = {(r['case'], r['lead']): r for r in data['time']['rows']}
    assert len(physical) == len(data['location']['rows']) == 40
    assert set(space) == set(time) == {(case, lead) for case in physical for lead in (16, 32)}
    rows = []
    for (case, lead), a in sorted(time.items()):
        b, movement = space[case, lead], physical[case]
        assert a['task'] == b['task'] == movement['task']
        assert all(a['errors'][key] == b['errors'][key] for key in ('ood', 'current_both', 'all'))
        episode = movement['background']['v184']
        stage = ('success' if episode['success'] else 'moved_but_failed' if episode['moved_subjects']
                 else 'no_goal_subject_moved')
        scores = {name: a['errors'][name] for name in ('ood', 'current_both', 'future_both', 'current_external', 'current_wrist')}
        scores.update({name: b['errors'][name] for name in ('mean_both', 'spatial_both')})
        if lead == 16:
            loc = data['location']['rows'][case]
            assert loc['clean_case'] == movement['clean']
            for camera, regions in loc['scores'].items():
                for model, value in regions['background'].items():
                    scores[f'{camera}_{model}_pixels'] = value
        rows.append(dict(case=case, task=a['task'], lead=lead, observed_stage=stage, **scores))
    summary = {}
    for lead in (16, 32):
        for stage, count in (('no_goal_subject_moved', 21), ('moved_but_failed', 6), ('success', 13)):
            group = [r for r in rows if r['lead'] == lead and r['observed_stage'] == stage]
            assert len(group) == count
            metrics = ('ood', 'current_both', 'future_both', 'mean_both', 'spatial_both', 'current_external', 'current_wrist')
            comparisons = [('future_both', 'current_both'), ('mean_both', 'spatial_both')]
            if lead == 16:
                metrics += tuple(k for k in group[0] if k.endswith('_pixels'))
                comparisons.extend((f'{camera}_dino_pixels', f'{camera}_proprio_time_pixels')
                                   for camera in ('agentview', 'robot0_eye_in_hand'))
            summary[f'{stage}_{lead}'] = dict(cases=count, medians={k: median(r[k] for r in group) for k in metrics},
                    diagnostic_task_grouped_differences={f'{a}_minus_{b}': task_interval(group, a, b) for a, b in comparisons})
    result = dict(utc=datetime.now(timezone.utc).isoformat(), sources=hashes, pairs=len(rows),
                  development_only=True, no_policy_updates=True, no_new_rollouts=True,
                  physical_grouping='v184 observed rollout outcome',
                  diagnostic_state='matched controlled states on archived clean trajectories, not the failed states themselves',
                  goal_subject_movement_threshold_m=.02, summary=summary, rows=rows)
    with (BASE / 'failure_phase_pregrasp_20261122.json').open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    for name, section in summary.items():
        print(name, section)


if __name__ == '__main__':
    main()

"""Check what the gripper commanded before and during contact in archived rollouts."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from all_goal_subjects import BASE, RESULT, hashed_json


CLOSE_STEPS = 4
DELAY_LIMIT = 30


def first_run(flags, count):
    duration = 0
    for step, active in enumerate(flags):
        duration = duration + 1 if active else 0
        if duration == count:
            return step - count + 1
    return None


def gripper(entry):
    data, _ = hashed_json(Path(entry['trace']), entry['trace_sha256'])
    samples = data['samples']
    assert len(samples) == entry['steps'] + 1 and samples[0][0] is None
    movable = [i for i, value in enumerate(data['movable']) if value]
    fixed = [i for i, value in enumerate(data['movable']) if not value]
    close = [bool(s[0]) for s in samples]
    close_goal = [is_closed and any(samples[t][1][i] for i in movable) for t, is_closed in enumerate(close)]
    close_fixture = [is_closed and any(samples[t][1][i] for i in fixed) for t, is_closed in enumerate(close)]
    close_both = [is_closed and any(samples[t][1][i] == 3 for i in movable) for t, is_closed in enumerate(close)]
    stable_goal_subjects = [name for name, event in entry['events'].items()
                            if event['sustained_closed_bilateral'] is not None]
    first = first_run(close, CLOSE_STEPS)
    first_goal = first_run(close_goal, 1)
    first_both = first_run(close_both, 1)
    if first is None:
        stage = 'no_sustained_close_command'
    elif first_goal is None:
        stage = 'no_closed_finger_contact_on_movable_goal'
    elif first_both is None:
        stage = 'no_closed_bilateral_contact_on_movable_goal'
    elif not stable_goal_subjects:
        stage = 'closed_bilateral_contact_not_sustained'
    else:
        stage = 'sustained_closed_bilateral_contact'
    return dict(stage=stage, first_sustained_close=first, first_closed_goal_contact=first_goal,
                first_closed_goal_bilateral=first_both, first_closed_fixture_contact=first_run(close_fixture, 1),
                closed_command_steps=sum(close), closed_goal_contact_steps=sum(close_goal),
                stable_goal_subjects=stable_goal_subjects, moved_subjects=entry['moved_subjects'],
                new_goals_ever=entry['new_goals_ever'], trace_sha256=entry['trace_sha256'])


def summarize(rows, model):
    pairs = [r['models'][model] for r in rows]
    stages = Counter(d['background']['stage'] for d in pairs)
    assert sum(stages.values()) == len(rows)
    both = [d['first_sustained_close_delta_steps'] for d in pairs if d['first_sustained_close_delta_steps'] is not None]
    return dict(cases=len(rows), stage_counts=dict(stages),
                sustained_close_ontime=sum(d['timing'] == 'no_more_than_30_steps_later_than_clean' for d in pairs),
                sustained_close_late=sum(d['timing'] == 'more_than_30_steps_later_than_clean' for d in pairs),
                sustained_close_missing=sum(d['timing'] == 'missing_in_background' for d in pairs),
                clean_close_missing=sum(d['timing'] == 'missing_in_clean' for d in pairs),
                median_delta_steps_when_defined=median(both) if both else None,
                close_fixture_without_any_closed_movable_goal_contact=sum(
                    d['background']['first_closed_fixture_contact'] is not None and
                    d['background']['first_closed_goal_contact'] is None for d in pairs),
                timely_converted_to_sustained_contact=sum(d['timing'] == 'no_more_than_30_steps_later_than_clean'
                    and bool(d['background']['stable_goal_subjects']) for d in pairs))


def main():
    mechanics, source_hash = hashed_json(RESULT)
    assert mechanics['fixed_background_cases'] == 40 and mechanics['inspected_replays'] == 120
    rows, cached_clean = [], {}
    for row in mechanics['rows']:
        models = {}
        for model in ('v184', 'matched_native_10k'):
            key = model, row['clean']
            if key not in cached_clean:
                raw_clean = row['clean_replay'][model]
                assert raw_clean['success']
                cached_clean[key] = gripper(raw_clean)
            clean = cached_clean[key]
            raw = row['background'][model]
            ood = gripper(raw)
            a, b = clean['first_sustained_close'], ood['first_sustained_close']
            delta = b - a if a is not None and b is not None else None
            timing = ('missing_in_clean' if a is None else 'missing_in_background' if b is None else
                      'more_than_30_steps_later_than_clean' if delta > DELAY_LIMIT else
                      'no_more_than_30_steps_later_than_clean')
            models[model] = dict(success=raw['success'], clean=clean, background=ood,
                                 first_sustained_close_delta_steps=delta, timing=timing)
        rows.append(dict(case=row['case'], clean=row['clean'], task=row['task'], models=models))
    assert len(rows) == len({row['case'] for row in rows}) == 40 and len(cached_clean) == 40
    summary = {}
    for model in ('v184', 'matched_native_10k'):
        success = [r for r in rows if r['models'][model]['success']]
        failures = [r for r in rows if not r['models'][model]['success']]
        no_move = [r for r in failures if not r['models'][model]['background']['moved_subjects']]
        moved = [r for r in failures if r['models'][model]['background']['moved_subjects']]
        summary[model] = {k: summarize(v, model) for k, v in (('success', success), ('all_failures', failures),
                            ('no_target_moved', no_move), ('target_moved_but_failed', moved))}
    result = dict(utc=datetime.now(timezone.utc).isoformat(), source=str(RESULT), source_sha256=source_hash,
                  no_policy_updates=True, no_new_rollouts=True, samples_per_second=20,
                  sustained_close_steps=CLOSE_STEPS, late_timing_threshold_steps=DELAY_LIMIT,
                  scope='Entire archived rollout; first sustained close may be for a different object or fixture.',
                  stage_semantics='Ordered summaries of observed commands and contacts, not causal failure labels.',
                  groups=summary, rows=rows)
    with (BASE / 'closure_and_contact_20261122.json').open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

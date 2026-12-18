"""Summarize matched archive-physics replays after all discordances finish."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from .official_failure_replay import HERE, LOCK, read, write
from .paired_routing_analysis import file_digest


def failure_summary(record):
    assert record['outcome'] == 0 and record['simultaneous_goal_step'] is None
    unmet_at_start = [row for row in record['predicates'] if not row['initially']]
    reached = [row for row in unmet_at_start if row['first_true_step'] is not None]
    mobile = [row for row in record['subjects'].values() if row['movable']]
    return {
        'no_initially_unmet_predicate_reached': not reached,
        'at_least_one_reached_predicate_later_lost': any(not row['at_end'] for row in reached),
        'all_initially_unmet_predicates_reached_individually': bool(unmet_at_start) and len(reached) == len(unmet_at_start),
        'has_movable_goal_subject': bool(mobile),
        'any_movable_goal_subject_moved_two_cm': any(row['moves_two_cm_step'] is not None for row in mobile),
        'any_movable_goal_subject_three_bilateral_closed_samples': any(
            row['sustained_bilateral_closed_step'] is not None for row in mobile),
    }


def main(smoke_path, remaining_path):
    plan = read(LOCK)
    lock = file_digest(LOCK)
    expected = {item['case']['case_id']: item for item in plan['rows']}
    reports = {'smoke': smoke_path, 'remaining': remaining_path}
    groups = defaultdict(Counter)
    seen = set()
    cases = []
    for mode, source in reports.items():
        payload = read(source)
        assert payload['mode'] == mode and payload['lock'] == lock
        assert payload['new_policy_rollouts'] == payload['new_training_examples'] == 0
        for row in payload['rows']:
            cid = row['case']
            assert cid not in seen and (cid in plan['smoke']) == (mode == 'smoke')
            assert read(source.with_name(cid + '.json')) == row
            planned = expected[cid]
            assert (row['task'], row['category']) == (planned['case']['task_index'], planned['case']['category'])
            actors = row['actors']
            assert set(actors) == set(planned['actors']) == {'native', 'router'}
            for name, actor in actors.items():
                receipt = read(planned['actors'][name]['receipt'])
                assert actor['outcome'] == receipt['success'] and actor['steps'] == receipt['steps']
            assert {actor['outcome'] for actor in actors.values()} == {0, 1}
            failed = 'native' if actors['router']['outcome'] else 'router'
            group = 'router_gain' if failed == 'native' else 'router_loss'
            progress = failure_summary(actors[failed])
            for key in ((group, 'All OOD'), (group, row['category'])):
                groups[key]['cases'] += 1
                for label, observed in progress.items():
                    groups[key][label] += observed
            cases.append(dict(case=cid, category=row['category'], failed=failed, failure_observations=progress))
            seen.add(cid)
    assert seen == set(expected)
    assert [groups[(name, 'All OOD')]['cases'] for name in ('router_gain', 'router_loss')] == [36, 14]
    grouped = {name: {label: counts for (group, label), counts in groups.items() if group == name}
               for name in ('router_gain', 'router_loss')}
    write(HERE / 'official_failure_replay_analysis.json', dict(
        lock=lock, sources={mode: file_digest(path) for mode, path in reports.items()}, cases=cases, groups=grouped,
        scope='All native/router discordances in the completed OOD subset. Descriptive predicates and contacts from archived actions.',
        new_policy_rollouts=0,
    ))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('smoke', type=Path)
    parser.add_argument('remaining', type=Path)
    arguments = parser.parse_args()
    main(arguments.smoke, arguments.remaining)

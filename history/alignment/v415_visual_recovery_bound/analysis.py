"""Summarize the completed counterfactual branches on identical original failures."""

from collections import Counter
from pathlib import Path

from v33.common import now, sha, write

from . import probe


def run():
    base = Path(__file__).resolve().parent
    outcome_path = base / 'verified.json'
    paths = (outcome_path, base.parent / 'v412_phase_physical_replay/paired_physical.json', probe.PLAN)
    verified, milestones, lock = map(probe.read, paths)
    assert verified['privileged_diagnostic'] and not verified['pilot']
    assert verified['plan'] == lock['identity_sha256'] and verified['actual_continuations'] == 72
    assert verified['new_scored_evaluation_trials'] == 0
    states = {row['case']: row['native'] for row in milestones['rows']}
    grouped = {key: {} for key in lock['cases']}
    for row in verified['rows']:
        assert row['condition'] not in grouped[row['case']]
        grouped[row['case']][row['condition']] = row
    equal_window = probe.HORIZON - 192
    rows = []
    for key, choices in grouped.items():
        assert set(choices) == {'wrist_64', 'both_64', 'both_192'} and not states[key]['success']
        matches = {condition: r['success'] for condition, r in choices.items()}
        matches['both_64_equal_time'] = choices['both_64']['success'] and choices['both_64']['final_step'] <= 64 + equal_window
        matches['wrist_64_equal_time'] = choices['wrist_64']['success'] and choices['wrist_64']['final_step'] <= 64 + equal_window
        rows.append(dict(case=key, task=lock['cases'][key]['case']['task_index'], original_first_contact=states[key]['first_contact'],
                         original_first_movement_2cm=states[key]['first_move_2cm'], outcomes=matches,
                         completed_step={tag: r['final_step'] for tag, r in choices.items()}))

    def contrast(preceding, following):
        wins = [r['case'] for r in rows if r['outcomes'][following] and not r['outcomes'][preceding]]
        losses = [r['case'] for r in rows if r['outcomes'][preceding] and not r['outcomes'][following]]
        return dict(gains=wins, losses=losses, net=len(wins) - len(losses))

    targets = ('wrist_64', 'both_64', 'both_192', 'wrist_64_equal_time', 'both_64_equal_time')
    contrasts = {f'{b}_versus_{a}': contrast(a, b) for a, b in (('wrist_64', 'both_64'), ('both_64', 'both_192'),
                                                              ('both_64_equal_time', 'both_192'))}
    movement = Counter()
    for row in rows:
        move = row['original_first_movement_2cm']
        state = 'moved_by_192' if move is not None and move <= 192 else 'not_moved_by_192'
        movement[f'{state}_cases'] += 1
        movement[f'{state}_late_success'] += row['outcomes']['both_192']
    summary = {tag: sum(row['outcomes'][tag] for row in rows) for tag in targets}
    write(base / 'comparison.json', dict(utc=now(), cases=len(rows), original_successes=0,
          privilege='matched clean camera views, no benchmark scores', common_post_switch_steps=equal_window,
          successful=summary, contrasts=contrasts, original_movement_groups=dict(movement), rows=rows,
          input_sha256={str(path): sha(path) for path in paths}))
    print('VISUAL_RECOVERY_COMPARISON', summary, contrasts, dict(movement), flush=True)


if __name__ == '__main__':
    run()

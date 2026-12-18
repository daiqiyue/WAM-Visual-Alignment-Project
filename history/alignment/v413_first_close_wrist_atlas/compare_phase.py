"""Compare the one-way switch with the archived reopening gate on matched cases."""

import json
from pathlib import Path

import numpy as np

from v33.common import now, sha, write

from . import development as study


def trajectory(root, arm, suite, case):
    folder = root / arm / 'private_rollouts/rollouts' / suite / case
    actions = np.load(folder / 'actions.npy', allow_pickle=False)
    events = [json.loads(line) for line in (folder / 'actual_video_noise_seed.jsonl').read_text().splitlines()]
    assert len(events) == (len(actions) + 7) // 8
    return actions, events, sha(folder / 'actions.npy')


def run():
    source = study.BASE / 'verified_latch.json'
    if not source.is_file():
        source = max(study.BASE.glob('verified_prefix_*.json'))
    verified = study.read(source)
    old_source = study.PRIOR_BASE / 'verified_direct.json'
    old = {r['case']: r for r in study.read(old_source)['rows']}
    rows = []
    for row in verified['rows']:
        case = row['case']
        suite = 'clean' if row['category'] == 'Clean' else 'plus'
        actual, actual_events, sha_actual = trajectory(study.OUT, study.ARM, suite, case)
        original, prior_events, sha_original = trajectory(study.PRIOR_OUT, study.PRIOR_ARM, suite, case)
        assert sha_actual == row['actions_sha256'] and sha_original == old[case]['actions_sha256']
        limit = min(len(actual), len(original))
        earliest_change = next((step for step in range(limit) if not np.array_equal(actual[step], original[step])), None)
        first_removed = next((8 * i for i, (a, b) in enumerate(zip(actual_events, prior_events))
                              if a['previous_sustained_closed'] and b['wrist_pixels_changed'] > 0), None)
        if earliest_change is None:
            assert np.array_equal(actual, original) and row['success'] == old[case]['success']
        else:
            assert first_removed is not None and earliest_change >= first_removed
        if first_removed is not None:
            assert np.array_equal(actual[:first_removed], original[:first_removed])
        rows.append(dict(case=case, category=row['category'], task=row['task'], v184=bool(row['native_success']),
                         reopening_gate=bool(old[case]['success']), one_way=bool(row['success']),
                         first_removed_edit_replan_step=first_removed, first_changed_execution_step=earliest_change,
                         power_to_change_observed=first_removed is not None,
                         full_actions_equal=earliest_change is None))
    outcomes = (('v184', 'one_way'), ('reopening_gate', 'one_way'))
    lookup = {row['case']: dict(task=row['task'], category=row['category']) for row in rows}
    metrics = {b: study.readback.paired({r['case']: r[b] for r in rows}, {r['case']: r[c] for r in rows}, lookup)
               for b, c in outcomes}
    path = Path(study.BASE) / f"paired_reopening_prefix_{len(rows):03d}.json"
    if not path.exists():
        write(path, dict(utc=now(), scopes='actual starts paired; before the first removed edit the actions match',
                         completed=len(rows), complete_development=len(rows) == 140,
                         metrics=metrics, rows=rows, source_sha256={str(f): sha(f) for f in (source, old_source)}))
    print('LATCH_PHASE_PAIRED', len(rows), sum(r['power_to_change_observed'] for r in rows), metrics, flush=True)


if __name__ == '__main__':
    run()

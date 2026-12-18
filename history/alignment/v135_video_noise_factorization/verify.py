"""Independently aggregate the locked clean-only diagnostic from raw rows."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
from subprocess import check_output

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read


BASE = Path(__file__).resolve().parent
NAMES = ('anchor', 'joint', 'future_only', 'observation_only')
MAE = ('full', 'first_four')


def main():
    submission = read(BASE / 'submission.json')
    job = submission['GPU_job']
    state = check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobIDRaw,State,ExitCode'], text=True)
    exact = [line.split('|')[1:] for line in state.splitlines() if line.split('|', 1)[0] == job]
    assert len(exact) == 1
    if exact[0] != ['COMPLETED', '0:0']:
        write(BASE / f'GPU_{job}_failure.json', dict(utc=now(), job=job, state=exact[0], status='GPU_result_unavailable'))
        return
    plan_path = BASE / 'plan.json'
    plan = read(plan_path)
    assert sha(plan_path) == submission['plan_sha256']
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    path = BASE / f'GPU_{job}/completed.json'
    raw = read(path)
    assert raw['job'] == job and raw['plan_sha256'] == plan['identity_sha256']
    assert raw['new_updates'] == raw['new_rollouts'] == 0 and raw['tuned_weights_unchanged']
    assert raw['all_joint_historical_window_metrics_exact'] and raw['historical_replays'] == 2
    rows = raw['rows']
    assert [row['index'] for row in rows] == plan['indices'] and len(rows) == 142
    episodes = defaultdict(list)
    for row in rows:
        assert set(row['results']) == set(NAMES)
        episodes[row['episode_index']].append(row['results'])
        for name in NAMES[1:]:
            arm = row['results'][name]
            scores = arm['costs']
            assert len(scores) == 3 and arm['picked'] == min(range(3), key=scores.__getitem__)
            if arm['picked'] == 0:
                assert all(arm[key] == row['results']['anchor'][key] for key in MAE)
                assert not arm['action_changed'] and not arm['gripper_changed']
    assert len(episodes) == 71 and all(len(windows) == 2 for windows in episodes.values())
    metrics = {}
    for name in NAMES:
        metrics[name] = {key: mean(row['results'][name][key] for row in rows) for key in MAE}
        assert all(metrics[name][key] == raw['metrics'][name][key] for key in MAE)
        if name != 'anchor':
            metrics[name]['episodes_with_lower_full_MAE'] = sum(
                mean(v[name]['full'] for v in windows) < mean(v['anchor']['full'] for v in windows)
                for windows in episodes.values())
            metrics[name]['changed_action_windows'] = sum(row['results'][name]['action_changed'] for row in rows)
    eligible = [name for name in NAMES[2:] if all(metrics[name][key] < metrics['anchor'][key] for key in MAE)]
    winner = min(eligible, key=lambda name: (metrics[name]['full'], metrics[name]['first_four'], name), default=None)
    assert winner == raw['candidate_for_fixed_development']
    write(BASE / 'verified_clean_factorization.json', dict(utc=now(), job=job, receipt_sha256=sha(path),
          status='completed_verified_clean', holdout_episodes=len(episodes), windows=len(rows),
          metrics=metrics, candidate_for_fixed_development=winner, new_rollouts=0))


if __name__ == '__main__':
    main()

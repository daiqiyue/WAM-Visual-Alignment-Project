"""Independently verify clean split provenance, coverage and track controls."""

from collections import Counter
import json
from math import isfinite
import subprocess
import sys

from v33.common import ROOT, digest, now, sha, write

from .mine import BASE, OFFSETS, self_test


def read(path):
    return json.loads(path.read_text())


def audit(job):
    fields = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode,ElapsedRaw'],
                                     text=True).strip().split('|')
    assert fields[:3] == [job, 'COMPLETED', '0:0']
    run = BASE / f'CPU_{job}'
    plan, done = [read(run / filename) for filename in ('plan.json', 'completed.json')]
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['source_sha256'].items())
    assert done['job'] == job and done['plan'] == plan['identity_sha256']
    assert plan['offsets'] == list(OFFSETS) and plan['self_test'] == self_test()
    assert plan['original_clean_only'] and done['original_clean_only']
    assert done['known_robot_hand_filtered'] and not done['ground_truth_object_identity_available']
    assert not done['new_policy_updates'] and not done['new_rollouts']
    split_rows = read(ROOT / 'dataset_split_v3.json')['episodes']
    allowed = {e['episode_index']: e for e in split_rows}
    counts, seen = {}, set()
    for split in ('train', 'validation'):
        records = done['rows'][split]
        assert [[r['episode'], r['anchor']] for r in records] == plan['cases'][split]
        for row in records:
            episode = allowed[row['episode']]
            assert row['episode'] not in seen and row['split'] == episode['split'] == split
            seen.add(row['episode'])
            assert row['task'] == episode['task_index']
            assert 0 <= row['anchor'] == row['close'] - 8 < row['close'] + 16 < episode['length']
            assert bool(row['points']) == (row['reason'] is None)
            assert len(row['points']) == row.get('tracked_back_and_still', 0)
            assert len(row['points']) <= row.get('hand_clear', 0) <= row.get('rigid_midpoint', 0) <= row.get('tracked', 0)
            for point in row['points']:
                assert len(point['anchor_px']) == 2 and all(isfinite(v) and 3 <= v <= 252 for v in point['anchor_px'])
                assert len(point['carry_start_px']) == 2 and all(isfinite(v) and 0 <= v < 256 for v in point['carry_start_px'])
                assert 0 <= point['midpoint_error_px'] <= 2
        verified = Counter(str(r['task']) for r in records if r['points'])
        metrics = dict(eligible_episodes=len(records), labelled_episodes=sum(verified.values()),
                       counts_by_task=dict(sorted(verified.items())), points=sum(len(r['points']) for r in records),
                       rigid=sum(r.get('rigid_midpoint', 0) for r in records),
                       permuted=sum(r.get('permuted_midpoint', 0) for r in records))
        assert metrics == done['stats'][split]
        counts[split] = metrics
    path = BASE / 'verified.json'
    assert not path.exists()
    write(path, dict(utc=now(), cpu_job=job, elapsed_seconds=int(fields[3]), counts=counts, policy_updates=0,
                     rollout_results=0, receipt_sha256=sha(run / 'completed.json'), clean_splits_disjoint=True,
                     labels_are_grasp_associated_motion_proxies=True))
    print(counts, flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])

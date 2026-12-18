"""Independently verify exactly the locked cases and compare reset signatures."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import os

from v33.common import now, sha, write
from .protocol import BASE, checked, read


def aggregate(probe_job, array):
    plan = checked()
    index = {r['case_id']: r for r in plan['cases']}
    results = BASE / 'readiness'
    probe = results / probe_job / 'result.json'
    sources, rows = {}, {}
    checked_shards = set()
    expected_counts = Counter(plan['category_counts'])
    for path in sorted(results.glob('[0-9]*/result.json')):
        r = read(path)
        if path != probe and r['array'] != array:
            continue
        assert r['status'] == 'completed' and r['protocol_sha256'] == plan['identity_sha256']
        assert r['GPU_job'] == path.parent.name and not r['loaded_policy'] and r['policy_actions'] == 0
        shard = r['shard']
        assert shard not in checked_shards
        checked_shards.add(shard)
        expected = plan['probe'] if path == probe else plan['shards'][shard]
        assert [row['case_id'] for row in r['cases']] == expected
        assert len(expected) == r['planned'] == r['passed']
        for row in r['cases']:
            key = row['case_id']
            case = index[key]
            assert key not in rows and row['status'] == 'passed' and row['repeated_exact']
            assert row['first'] == row['repeated'] and row['raw_float64_sha256'] == case['raw_float64_sha256']
            warm = row['first']['post_warmup_simulator_state_sha256']
            assert row['cpu_warm_physics_exact'] == (warm == case['CPU_warm_physics_sha256'])
            rows[key] = dict(row, GPU_job=r['GPU_job'], node=r['node'])
        sources[str(path)] = sha(path)
    assert checked_shards == {None, 0, 1, 2, 3} and rows.keys() == index.keys()
    assert Counter(r['category'] for r in rows.values()) == expected_counts
    clean = {(case['task_index'], case['init_state_id']): rows[key]
             for key, case in index.items() if case['category'] == 'Clean'}
    checks = defaultdict(Counter)
    fields = ('instruction', 'image_sha256', 'wrist_sha256', 'post_warmup_simulator_state_sha256')
    for key, row in rows.items():
        case = index[key]
        label = row['category']
        checks[label]['repeat_passed'] += 1
        checks[label]['matches_prior_CPU_warm_physics'] += row['cpu_warm_physics_exact']
        checks[label]['goal_before_action'] += row['first']['goal_before_policy']
        anchor = clean.get((case['task_index'], case['init_state_id']))
        if label == 'Clean' or anchor is None:
            continue
        checks[label]['has_clean_anchor'] += 1
        checks[label]['same_renderer_node_as_clean'] += row['node'] == anchor['node']
        for field in fields:
            checks[label][field + '_changed_from_clean'] += row['first'][field] != anchor['first'][field]
    dst = BASE / 'readiness_proven.json'
    assert not dst.exists()
    write(dst, dict(utc=now(), status='all_locked_cases_rendered_and_repeated_exactly', CPU_job=os.environ['SLURM_JOB_ID'],
          protocol_sha256=plan['identity_sha256'], case_count=len(rows), counts=dict(checks), sources=sources,
          rows=rows, new_policy_rollouts=0, optimizer_updates=0,
          scope='Verification within each actual GPU allocation. A future paired rollout must match both starts again.'))
    print(sha(dst), checks, flush=True)


if __name__ == '__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    parser = ArgumentParser()
    parser.add_argument('probe_job')
    parser.add_argument('array')
    args = parser.parse_args()
    assert args.probe_job.isdecimal() and args.array.isdecimal()
    aggregate(args.probe_job, args.array)

"""Check saved qualification results, episode isolation and the locked decision."""

from collections import Counter
from statistics import mean

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v110_key_selected_evaluation.dispatch_ood import observe
from v137_event_waypoint.mine import OUT as TARGETS
from v138_waypoint_rerank.screen import BASE, NAMES, PLAN


def main():
    job = read(BASE / 'submission.json')['GPU_job']
    assert observe(str(job)) == ('COMPLETED', '0:0')
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['source'].items())
    root = BASE / f'GPU_{job}'
    source = root/'completed.json'
    proof = read(source)
    assert all(proof[k] == v for k, v in dict(job=str(job), plan_sha256=plan['identity_sha256'],
               weights_identical=True, policy_updates=0, Plus_cases=0).items())
    assert sha(root/'clean_readout.npz') == proof['artifact_sha256']
    with np.load(root/'clean_readout.npz', allow_pickle=False) as coefficients:
        assert float(coefficients['threshold']) == proof['threshold']
        assert all(np.isfinite(array).all() for array in coefficients.values())
    target = read(TARGETS)
    train = {row['index']:row for row in target['full_train']}
    assert len({train[index]['episode_index'] for index in plan['training']}) == 308
    selected_episodes = {train[index]['episode_index'] for index in plan['training']}
    rows = proof['report']
    assert len(rows) == len({r['index'] for r in rows}) == 142
    assert len({r['episode_index'] for r in rows}) == 71
    assert not selected_episodes & {r['episode_index'] for r in rows}
    assert [r['index'] for r in rows] == plan['validation']
    for row, reference in zip(rows, target['full_validation'], strict=True):
        assert (row['index'],row['episode_index']) == (reference['index'],reference['episode_index'])
        assert row['actual_event'] == (reference['waypoint'] is not None)
        assert row['active'] == (row['confidence'] >= proof['threshold'])
        assert set(row['picks']) == set(row['errors']) == set(NAMES)
        assert row['picks']['single'] == 0 and all(i in (0,1,2) for i in row['picks'].values())
        if not row['active']:
            assert row['picks']['pose_guidance'] == row['picks']['waypoint_guidance'] == row['picks']['medoid']
        assert all(np.isfinite(e).all() and len(e) == 2 for e in row['errors'].values())
    metrics = {name:dict(full=mean(r['errors'][name][0] for r in rows),
                         first4=mean(r['errors'][name][1] for r in rows),
                         changed_from_medoid=sum(r['picks'][name]!=r['picks']['medoid'] for r in rows)) for name in NAMES}
    eligible = all(metrics['waypoint_guidance'][m] < metrics[ref][m]
                   for m in ('full','first4') for ref in ('medoid','pose_guidance'))
    assert metrics == proof['metrics'] and eligible == proof['eligible_for_direct_comparison']
    assert dict(Counter(str((r['active'],r['actual_event'])) for r in rows)) == proof['gate_counts']
    output = BASE / 'verified_clean_rerank.json'
    assert not output.exists()
    verified = dict(utc=now(), GPU_job=str(job), status='independently_recomputed_clean_qualification',
                    report_sha256=sha(source), selection_plan_sha256=sha(PLAN), metrics=metrics,
                    training_examples=len(plan['training']), validation_windows=142, holdout_episodes=71,
                    episode_splits_disjoint=True, eligible=eligible, new_policy_updates=0, new_rollouts=0,
                    scope='Recomputed saved decisions, accuracy and source provenance on CPU; candidate actions were not regenerated.')
    write(output, verified)
    print(verified, flush=True)


if __name__ == '__main__':
    main()

"""Recompute saved clean action metrics and the fixed filter admission decision."""

from math import isfinite
from statistics import mean, median

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v110_key_selected_evaluation.dispatch_ood import observe

from .screen import ARMS, BASE, HISTORICAL, PLAN


def main():
    job = read(BASE/'submission.json')['GPU_job']
    assert observe(job) == ('COMPLETED','0:0')
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path) == checksum for path, checksum in plan['source'].items())
    source = BASE/f'GPU_{job}'/'completed.json'
    result = read(source)
    assert result['job']==job and result['plan_sha256']==plan['identity_sha256']
    assert result['status']=='complete_frozen_clean_screen' and result['weights_unchanged']
    assert result['model_updates']==result['new_rollouts']==result['Plus_cases']==0
    assert result['native_window_replays']==142 and result['native_fixture_replays']==2
    old = read(HISTORICAL)['rows']
    rows = result['rows']
    assert len(rows)==len({r['index'] for r in rows})==142
    assert len({r['episode'] for r in rows})==71
    assert [r['index'] for r in rows]==plan['validation']
    for r, expected in zip(rows, old, strict=True):
        assert (r['index'],r['sample'],r['episode'])==(expected['index'],expected['sample'],expected['episode_index'])
        assert r['results']['native']['full']==expected['original_full_MAE']
        assert r['results']['native']['first_four']==expected['original_first_four_MAE']
        assert set(r['results'])==set(ARMS)
        for arm in ARMS:
            entry=r['results'][arm]
            assert all(isfinite(entry[k]) and entry[k]>=0 for k in ('full','first_four','elapsed'))
            assert len(entry['action_sha256'])==64 and len(entry['gripper'])==8
    metrics, differences = {}, {}
    anchors = [r['results']['native'] for r in rows]
    for arm in ARMS:
        current = [r['results'][arm] for r in rows]
        pairs = list(zip(current, anchors, strict=True))
        metrics[arm] = dict(full=mean(r['full'] for r in current), first_four=mean(r['first_four'] for r in current),
                median_planning_seconds=median(r['elapsed'] for r in current),
                changed_actions=sum(a['action_sha256']!=b['action_sha256'] for a,b in pairs),
                changed_gripper_chunks=sum(a['gripper']!=b['gripper'] for a,b in pairs))
        differences[arm]={field:dict(worse_windows=sum(a[field]>b[field] for a,b in pairs),
                                     better_windows=sum(a[field]<b[field] for a,b in pairs),
                                     relative_change=metrics[arm][field]/result['metrics']['native'][field]-1)
                          for field in ('full','first_four')}
    assert metrics == result['metrics']
    eligible = all(metrics['wrist'][k] <= plan['clean_limit']*metrics['native'][k] for k in ('full','first_four'))
    assert eligible == result['eligible_for_direct_comparison']
    out = BASE/'verified_clean_filter.json'
    assert not out.exists()
    proof = dict(utc=now(), status='independent_CPU_readback_complete', GPU_job=job,
                 source_sha256=sha(source), plan_sha256=sha(PLAN), historical_sha256=sha(HISTORICAL),
                 validation_windows=142, validation_episodes=71, exact_replay_both_MAEs_all142=True,
                 metrics=metrics, paired_clean=differences, eligible_for_Plus=eligible, new_model_updates=0,
                 new_rollouts=0, scope='Source and aggregate check of the saved output, without rerunning the model.')
    write(out,proof)
    print(proof)


if __name__ == '__main__':
    main()

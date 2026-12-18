"""Recompute paired outcomes and first-packet sensitivity for the camera study."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .qualify import HERE, read, sha, write


LOCK = HERE/'landmark_repair_camera_lock.json'
RESULT = HERE/'landmark_repair_camera_verified.json'
OUT = HERE/'landmark_repair_camera_paired.json'
ARMS = ('native','retrieval','repair')
VIEWS = 'Camera Viewpoints'


def paired(rows, draws):
    task_delta = []
    for task in range(10):
        task_rows = [r for r in rows if r['task']==task]
        assert task_rows
        task_delta.append(np.mean([r['repair']-r['retrieval'] for r in task_rows]))
    difference = np.asarray(task_delta)
    return dict(n=len(rows),successes={a:sum(r[a] for r in rows) for a in ARMS},
                wins=[r['case'] for r in rows if r['repair']>r['retrieval']],
                losses=[r['case'] for r in rows if r['repair']<r['retrieval']],
                net_points=float(100*difference.mean()),
                task_cluster_interval=np.quantile(100*difference[draws].mean(1),[.025,.975]).tolist(),
                activated=sum(r['activated'] for r in rows))


def read_case(summary, witness, execution, sources):
    old, new = Path(witness['references']['retrieval']),Path(summary['receipt'])
    assert sha(old)==sources[str(old)]
    source, repaired = read(old),read(new)
    assert repaired['execution']==execution and source['first']==repaired['first']==witness['first']
    assert int(source['success'])==summary['retrieval'] and int(repaired['success'])==summary['repair']
    assert repaired['repair']==summary['decision']
    activation = bool(repaired['repair']['altered'])
    tapes = []
    for path, record in ((old,source),(new,repaired)):
        actions = path.with_name('actions.npy')
        assert sha(actions)==record['assets']['actions.npy']
        x = np.load(actions,allow_pickle=False)
        assert x.shape==(record['steps'],7) and len(x)>=8 and np.isfinite(x).all()
        tapes.append(x)
    if not activation:
        np.testing.assert_array_equal(tapes[0],tapes[1])
        assert source['success']==repaired['success']
    return dict(case=summary['case'],category=summary['category'],task=summary['task'],activated=activation,
                **{a:summary[a] for a in ARMS}), dict(zip(ARMS[1:],tapes,strict=True))


def main():
    plan, result = read(LOCK),read(RESULT)
    lock = sha(LOCK)
    assert result['lock']==lock and result['new_rollouts']==plan['planned_rollouts']==60 and result['plus_training_inputs']==0
    rows, tapes = [], {}
    for summary in result['rows']:
        cid = summary['case']
        assert cid not in tapes
        row,tape = read_case(summary,plan['cases'][cid],lock,plan['sources'])
        rows.append(row)
        tapes[cid] = tape
    assert set(tapes)==set(plan['cases'])
    cohorts = defaultdict(dict)
    for row in rows:
        case = plan['cases'][row['case']]['case']
        key = case['task_index'],case['init_state_id'],case['raw_float64_sha256']
        cohorts[key].setdefault(row['category'],[]).append(row)
    assert len(cohorts)==20
    differences = []
    complete = {a:0 for a in ARMS}
    retained = {a:0 for a in ARMS}
    common_clean = 0
    for pair in cohorts.values():
        clean, = pair['Clean']
        views = pair[VIEWS]
        assert len(views)==2
        common_clean += bool(clean['retrieval'] and clean['repair'])
        for arm in ARMS:
            total = sum(v[arm] for v in views)
            retained[arm] += clean[arm]*total
            complete[arm] += bool(clean[arm] and total==2)
        for view in views:
            delta = {a:float(np.abs(tapes[clean['case']][a][:8,:3]-tapes[view['case']][a][:8,:3]).mean())
                     for a in ARMS[1:]}
            differences.append(dict(case=view['case'],clean=clean['case'],applied=view['activated'],xyz_mae=delta))
    draws = np.random.default_rng(46).integers(0,10,(20000,10))
    groups = {k:paired([r for r in rows if r['category']==k],draws) for k in ('Clean',VIEWS)}
    for name,group in groups.items():
        assert group['successes']==result['groups'][name]['successes']
        assert group['wins']==result['groups'][name]['wins'] and group['losses']==result['groups'][name]['losses']
    medians = {a:float(np.median([r['xyz_mae'][a] for r in differences])) for a in ARMS[1:]}
    write(OUT,dict(lock=lock,primary=sha(RESULT),new_rollouts=0,groups=groups,
                   common_clean_success=common_clean,camera_success_after_own_clean=retained,
                   clean_and_both_camera_succeeded=complete,median_xyz_first_packet_mae=medians,
                   first_packet_differences=differences))
    print('Verified 60 camera-study receipts',groups,'Camera first packet XYZ MAE',medians,flush=True)


if __name__=='__main__':
    main()

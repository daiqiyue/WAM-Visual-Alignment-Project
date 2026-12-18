"""Read matched visual perturbations from archived order-zero action tapes."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE/'order_replication_lock.json'
RESULT = HERE/'route_matched_stability.json'
CATEGORIES = ('Background Textures','Camera Viewpoints','Light Conditions','Sensor Noise')
ARMS = ('native','router')


def compare(a,b):
    first_a, first_b = a['actions'][:8],b['actions'][:8]
    assert first_a.shape==first_b.shape==(8,7)
    delta = np.abs(first_a-first_b)
    return dict(same_first_packet=bool(np.array_equal(first_a,first_b)),
                same_trajectory=bool(np.array_equal(a['actions'],b['actions'])),
                first_xyz_mae=float(delta[:,:3].mean()),first_rotation_mae=float(delta[:,3:6].mean()),
                first_jaw_changes=int(np.count_nonzero(delta[:,6])),
                clean_success=a['success'],ood_success=b['success'])


def aggregate(rows):
    grouped = dict(pairs=len(rows),physical_starts=len({r['clean'] for r in rows}))
    for arm in ARMS:
        data = [r['arms'][arm] for r in rows]
        grouped[arm] = dict(same_first_packet=sum(r['same_first_packet'] for r in data),
                            same_trajectory=sum(r['same_trajectory'] for r in data),
                            median_first_xyz_mae=float(np.median([r['first_xyz_mae'] for r in data])),
                            median_first_rotation_mae=float(np.median([r['first_rotation_mae'] for r in data])),
                            pairs_with_a_jaw_change=sum(r['first_jaw_changes']>0 for r in data),
                            clean_success=sum(r['clean_success'] for r in data),ood_success=sum(r['ood_success'] for r in data),
                            loses_clean_success=sum(r['clean_success'] and not r['ood_success'] for r in data))
    return grouped


def main():
    content = SOURCE.read_bytes()
    board = json.loads(content)
    memo = {}

    def load(cid):
        if cid not in memo:
            data = {}
            for arm, path in board['references'][cid]['files'].items():
                source = Path(path)
                body = source.read_bytes()
                assert sha256(body).hexdigest()==board['sources'][path]
                receipt = json.loads(body)
                assert receipt['execution']==board['parent'] and receipt['case']==cid and receipt['condition']==arm
                assert receipt['first']==board['references'][cid]['first']
                npy = source.with_name('actions.npy')
                assert sha256(npy.read_bytes()).hexdigest()==receipt['assets']['actions.npy']
                data[arm] = dict(actions=np.load(npy,allow_pickle=False),success=receipt['success'])
            memo[cid] = data
        return memo[cid]

    def key(cid, spec):
        first = board['references'][cid]['first']
        return spec['task_index'],first['post_warmup_simulator_state_sha256'],first['instruction']

    clean = {key(cid,row['case']):cid for cid,row in board['cases'].items() if row['case']['category']=='Clean'}
    assert len(clean)==20
    rows, unmatched = [], []
    for cid, entry in sorted(board['cases'].items()):
        case = entry['case']
        category = case['category']
        if category not in CATEGORIES:
            continue
        k = key(cid,case)
        ref = clean.get(k)
        if ref is None:
            unmatched.append(cid)
            continue
        control, shifted = load(ref),load(cid)
        actors = [board['references'][c]['router_actor'] for c in (ref,cid)]
        rows.append(dict(case=cid,clean=ref,category=category,task=case['task_index'],
                         physics=k[1],actors=actors,
                         arms={arm:compare(control[arm],shifted[arm]) for arm in ARMS}))
    assert len(rows)+len(unmatched)==80
    groups = {category:aggregate([r for r in rows if r['category']==category]) for category in CATEGORIES}
    categories = {category:{' -> '.join(r['actors']):aggregate([a for a in rows if a['category']==category and a['actors']==r['actors']])
                            for r in rows if r['category']==category} for category in CATEGORIES}
    by_actor = {}
    for actors in sorted({tuple(r['actors']) for r in rows}):
        by_actor[' -> '.join(actors)] = aggregate([r for r in rows if tuple(r['actors'])==actors])
    with RESULT.open('x') as handle:
        json.dump(dict(source=sha256(content).hexdigest(),code=sha256(Path(__file__).read_bytes()).hexdigest(),
                       scope='exposed order-zero observations, exact warm state and task instruction paired',
                       new_trajectories=0,groups=groups,by_category_and_actor=categories,by_actor=by_actor,
                       unmatched=unmatched,rows=rows),handle,indent=2)
        handle.write('\n')
    print('Matched',len(rows),'visual conditions across',len({r['clean'] for r in rows}),'clean states')
    for k,v in by_actor.items():
        print(k,v['pairs'],v['physical_starts'],{a:(v[a]['median_first_xyz_mae'],v[a]['loses_clean_success']) for a in ARMS})


if __name__=='__main__':
    main()

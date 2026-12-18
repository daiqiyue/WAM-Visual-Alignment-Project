"""Compare causal demonstration alignment with single-window retrieval on original clean LIBERO-10."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v33.common import digest,sha,write
from v128_clean_motion_prior import retrieval
from v463_clean_grasp_target_prior import probe as prior


ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'plan.json'
SPLIT=prior.prior.SPLIT
SOURCE=prior.PLAN
ARMS=('local_window','causal_path')
STRIDE=8
MAX_OFFSET=12
INITIAL_MAX=24
HISTORY_WEIGHT=.75
read=prior.read


def reachable(cost,max_offset):
    supported=cost.copy()
    for lag in range(1,max_offset+1):
        np.minimum(supported[:,lag:],cost[:,:-lag],out=supported[:,lag:])
    return supported


def choose(cost,bank):
    minima=cost.min(axis=1)
    selected=np.argsort(minima,kind='stable')[:retrieval.NEIGHBORS]
    assert len(selected)==retrieval.NEIGHBORS and np.isfinite(minima[selected]).all()
    offsets=np.argmin(cost[selected],axis=1)
    flat=bank.segments[selected]+offsets
    weight=1/(.05+minima[selected])
    return np.average(bank.actions[flat],axis=0,weights=weight),selected,offsets


class CausalPath:
    def __init__(self,bank):
        self.bank=bank
        sizes=np.diff(bank.segments)
        indices=bank.segments[:-1,None]+np.arange(int(sizes.max()))
        self.valid=indices<bank.segments[1:,None]
        self.index=np.where(self.valid,indices,0)
        self.cost=None

    def predict(self,current,previous):
        assert (self.cost is None)==(previous is None)
        b=self.bank
        pos=retrieval.pose(current[None])[0]/b.pose_scale
        error=np.mean((b.poses-pos)**2,axis=-1)
        if previous is None:
            match=np.where(self.valid & (np.arange(self.index.shape[1])<=INITIAL_MAX),error[self.index],np.inf)
        else:
            delta=retrieval.motion(current[None],previous[None])[0]/b.motion_scale
            error += .5*np.mean((b.motion-delta)**2,axis=-1)
            observation=np.where(b.histories[self.index],error[self.index],np.inf)
            match=(observation+HISTORY_WEIGHT*reachable(self.cost,MAX_OFFSET))/(1+HISTORY_WEIGHT)
            match=np.where(self.valid,match,np.inf)
        self.cost=match
        return choose(match,b)


def test():
    tiny=np.asarray([[99.,3.,2.,4.,5.],[0.,3.,7.,1.,9.]])
    result=reachable(tiny,2)
    expected=np.asarray([[min(row[max(0,j-2):j+1]) for j in range(len(row))] for row in tiny])
    np.testing.assert_array_equal(result,expected)
    # A good late target stays unreachable if the matching path hasn't advanced far enough.
    sparse=np.asarray([[0.,2.,np.inf,np.inf,np.inf]])
    assert np.isinf(reachable(sparse,1)[0,-1])
    retrieval.self_test()


def freeze():
    assert not PLAN.exists()
    test()
    proof,split=read(SOURCE),read(SPLIT)
    assert proof['plus_inputs']==proof['optimizer_updates']==0
    result={row['episode_index']:row for row in split['episodes'] if row['split'] in ('train','validation')}
    assert len(result)==len(proof['roster'])==379
    for item in proof['roster']:
        r=result[item['episode']]
        assert (r['split'],r['task_index'],r['length'])==(item['split'],item['task'],item['length'])
    source_files=(Path(__file__),Path(retrieval.__file__),Path(prior.__file__),SPLIT,SOURCE,ROOT/'CPU.sbatch')
    plan=dict(sources={str(f):sha(f) for f in source_files},arms=ARMS,stride=STRIDE,initial_max=INITIAL_MAX,
              max_offset=MAX_OFFSET,history_weight=HISTORY_WEIGHT,fit_episodes=308,held_episodes=71,
              observations='Current and previous observed proprioception only. Registry task selects the same clean reference bank.',
              future_boundary='Reference actions come from other original clean training episodes. Held actions are used for scoring only.',
              diagnostics='Full held episodes, equal episode weight, fixed 8-demonstration-frame stride. No environment execution.',
              optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0)
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('CAUSAL_DEMO_PHASE_LOCKED',plan['identity_sha256'],flush=True)


def original_data():
    old,split=read(SOURCE),read(SPLIT)
    details={row['episode_index']:row for row in split['episodes']}
    groups,held,roots={},[],set()
    for item in old['roster']:
        path=Path(item['parquet'])
        assert sha(path)==item['sha256']
        spec=details[item['episode']]
        assert spec['split']==item['split'] and path.name==f"episode_{item['episode']:06d}.parquet"
        roots.add(path.parents[2])
        if item['split']=='train':
            groups.setdefault(spec['task_index'],[]).append(spec)
        else:
            assert item['split']=='validation'
            held.append(spec)
    assert len(roots)==1 and len(held)==71 and sum(map(len,groups.values()))==308
    data=SimpleNamespace(root=roots.pop(),split='train',groups=groups)
    return data,held


def scores(value,truth):
    assert value.shape==truth.shape==(8,7)
    return dict(xyz_mae=float(np.mean(abs(value[:4,:3]-truth[:4,:3]))),
                rot_mae=float(np.mean(abs(value[:4,3:6]-truth[:4,3:6]))),
                grip_disagreement=int(np.count_nonzero((value[:4,6]>=.5)!=(truth[:4,6]>=.5))))


def summarize(rows):
    roles={}
    for taskset in ('all','first_close_nearby','other'):
        values=[r for r in rows if taskset=='all' or ((taskset=='first_close_nearby')==r['first_close_nearby'])]
        groups={i:[r for r in values if r['episode']==i] for i in sorted({r['episode'] for r in values})}
        assert groups
        stats={arm:{field:float(np.mean([np.mean([r[arm][field] for r in group]) for group in groups.values()]))
                    for field in ('xyz_mae','rot_mae','grip_disagreement')} for arm in ARMS}
        pair=np.asarray([np.mean([r['causal_path']['xyz_mae']-r['local_window']['xyz_mae'] for r in group])
                         for group in groups.values()])
        rng=np.random.default_rng(476)
        draws=pair[rng.integers(0,len(pair),(5000,len(pair)))].mean(axis=1)
        roles[taskset]=dict(windows=len(values),episodes=len(groups),scores=stats,
                            path_xyz_difference_interval=np.quantile(draws,[.025,.975]).tolist(),
                            episodes_with_lower_path_xyz=int(np.count_nonzero(pair<0)))
    return roles


def run():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    data,held=original_data()
    banks=retrieval.fit(data)
    rows=[]
    missing=[]
    for spec in held:
        episode=spec['episode_index']
        bank=banks[spec['instruction'].strip().lower()]
        assert episode not in bank.episodes
        track=CausalPath(bank)
        states,command=retrieval.read_episode(data,spec)
        first=prior.first_approach(command)
        if first is None:
            missing.append(episode)
        for frame in range(0,len(command)-7,STRIDE):
            current,previous=states[frame],states[frame-STRIDE] if frame else None
            local,info=bank.predict(current,previous)
            path,neighbors,offset=track.predict(current,previous)
            truth=command[frame:frame+8]
            rows.append(dict(episode=episode,task=spec['task_index'],frame=frame,
                             first_close_nearby=first is not None and abs(first-frame)<=8,
                             local_window=scores(local,truth),causal_path=scores(path,truth),
                             local_neighbors=info['nearest_episodes'], path_neighbors=[bank.episodes[i] for i in neighbors],
                             path_offsets=offset.tolist()))
    assert len({r['episode'] for r in rows})==71
    groups=summarize(rows)
    path=ROOT/'verified.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],groups=groups,rows=rows,without_first_close_label=missing,
                    optimizer_updates=0,fit_inputs_from_plus=0,new_rollouts=0))
    print('CAUSAL_DEMO_PHASE_VERIFIED',groups,flush=True)


if __name__=='__main__':
    c=ArgumentParser(description=__doc__)
    c.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[c.parse_args().stage]()

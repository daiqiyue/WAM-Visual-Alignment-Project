"""Paired timing changes and task deletion. Keep all treatments and splits tied by physical state."""
import csv,io,json
import numpy as np
from collections import Counter
from anchors import rows,ROOT
from estimates import CATS,ARMS,TASKS
GROUPS={'clean':CATS[:1],'light':CATS[2:],'texture':CATS[1:2],'edited':CATS[1:]}
def sample(pairs,seed=15122407):
    starts=sorted(set((int(x['task']),x['state'])for x in pairs))
    assert Counter(t for t,s in starts)=={t:4 for t in TASKS}
    rng=np.random.default_rng(seed)
    ids=(rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4).reshape(20000,24)
    W=np.stack([(ids==i).sum(1)for i in range(24)],axis=1).astype(float)
    return starts,W
def timing():
    p=rows('all_pairs.csv');old={r['case']:r for r in rows('third_all_pairs.csv')}
    starts,W=sample(p);recs=[];deltas=[];loo=[];trans=[]
    pairs=sorted(p,key=lambda r:(int(r['task']),r['state'],CATS.index(r['view'])))
    assert len(pairs)==72
    for i,r in enumerate(pairs):
        q=old[r['case']]
        assert starts[i//3]==(int(r['task']),r['state'])and CATS[i%3]==r['view']
        assert all(q[k]==r[k]for k in ['N','task','view','clock','state','first_k'])
        z={k:r[k]for k in ['case','state','view','task','first_k']}
        for a in ARMS:
            z['old_'+a]=int(q[a]);z['new_'+a]=int(r[a]);z['change_'+a]=int(r[a])-int(q[a])
        for x in 'LCAN':
            for period in ['old','new','change']:
                z[period+'_B-'+x]=z[period+'_B']-z[period+'_'+x]
        deltas.append(z)
    for label in [*(f'change_{a}' for a in 'ALCB'),*(f'{s}_B-{a}'for s in ['old','new','change']for a in 'LCAN')]:
        mat=np.array([r[label]for r in deltas]).reshape(24,3)
        for view,ix in [('clean',[0]),('texture',[1]),('light',[2]),('edited',[1,2]),('extra',[1,2])]:
            subset=mat[:,ix];score=subset.mean(1)
            if view=='extra':score-=mat[:,0]
            lo,hi=np.quantile(100*(W@score)/24,[.025,.975])
            bits={f'count_{v}':int((subset==v).sum()) if view!='extra'else '' for v in range(-2,3)}
            recs.append(dict(view=view,contrast=label,pp=score.mean()*100,lo=lo,hi=hi,**bits))
            for task in TASKS:
                keep=np.array([t!=task for t,s in starts])
                loo.append(dict(omit=task,view=view,contrast=label,pp=score[keep].mean()*100))
        if label=='change_B':
            for view in ('edited','clean'):
                for r in deltas:
                    if r['view'] in GROUPS[view]and r[label]:trans.append(r)
    return deltas,recs,loo
def stages():
    roles=json.loads((ROOT/'roles.json').read_text())['cases']
    out=[];detail=[]
    for tag,pre in [('third','third_'),('fourth','')]:
        for g,view in GROUPS.items():
            for a in ARMS:
                rr=[r for r in rows(pre+'all_trials.csv')if r['arm']==a and r['view'] in view]
                dist=Counter();times=[];goals=Counter()
                for r in rr:
                    c=r['case'];s=r['state']
                    n=int(r['first_close'])
                    if n>=0:times.append(n)
                    y=int(r['success']);go=r['goals']if a!='N'else ''.join(map(str,roles[c]['goals']))
                    assert len(go)in (2,3)and y==int('0'not in go)
                    goals[go]+=1
                    dist['both']+=int(go[:2]=='11')
                    dist['one']+=int(go[:2]in ['10','01']);dist['none']+=int(go[:2]=='00')
                    dist['touch']+=int(r['touch']);dist['lift']+=int(r['lift']);dist['success']+=y
                    dist['lift_no_success']+=int(int(r['lift'])and not y)
                    dist['lift_absent_success']+=int(not int(r['lift'])and y)
                    if g!='edited':
                        detail.append(dict(case=c,state=s,task=r['task'],view=g,stage=tag,arm=a,first_close=n,touch=r['touch'],lift=r['lift'],goals=go,success=y))
                out.append(dict(stage=tag,view=g,arm=a,n=len(rr),closed=len(times),median_close=np.median(times) if times else '',**dist,predicates=json.dumps(dict(sorted(goals.items())),sort_keys=True)))
    return out,detail
def main():
    import joint as j
    j.check();j.confirm('results.json');j.confirm('roles.json');j.confirm('previous.json')
    ns=['effects_timing.py','roles.json','previous.json','results.json']
    for name,rr in zip(['paired','timing','deletions','events_summary','event_details'],[*timing(),*stages()]):
        j.table(name+'.csv',rr);ns.append(name+'.csv')
    j.put('timing.json',dict(job=j.job(),files=j.keys(ns)))
    print('PASS paired contrasts and task exclusions')
if __name__=='__main__':main()

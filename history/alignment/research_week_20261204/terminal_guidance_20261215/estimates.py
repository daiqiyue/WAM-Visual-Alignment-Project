"""Aggregate the prespecified contrasts. One physical start is the resampling unit."""
import sys,csv,io
import numpy as np
from collections import Counter
from pathlib import Path
CATS=['Clean','Background Textures','Light Conditions']
ARMS='NALCB'
TASKS=[0,1,4,5,6,7]
def compute(rows):
    starts=sorted(set((int(x['task']),x['state'])for x in rows))
    assert Counter(t for t,s in starts)=={t:4 for t in TASKS}
    records={(int(x['task']),x['state'],x['view']):x for x in rows}
    assert len(rows)==len({r['case']for r in rows})==len(records)==72
    Y=np.array([[[int(records[t,s,v][a])for a in ARMS]for v in CATS]for t,s in starts])
    assert Y.shape==(24,3,5) and set(np.unique(Y)).issubset({0,1})
    rng=np.random.default_rng(15122407)
    ids=(rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4).reshape(20000,24)
    counts=[];effects=[];swaps=[]
    for scope in ['all',*TASKS]:
        pick=np.array([scope=='all'or t==scope for t,s in starts])
        for view,mask in [('clean',[0]),('texture',[1]),('light',[2]),('edited',[1,2]),('extra',[1,2])]:
            val=Y[:,mask,:];score=val.mean(1)
            if view=='extra':score-=Y[:,0,:]
            else:
                counts.append(dict(task=scope,view=view,n=pick.sum()*len(mask),**dict(zip(ARMS,val[pick].sum((0,1))))))
            for b in 'LCAN':
                j=ARMS.index(b)
                u=score[:,-1]-score[:,j]
                d=val[pick,:,-1]-val[pick,:,j]
                win=loss=''
                if view!='extra':
                    win=int(np.sum(d>0));loss=int(np.sum(d<0))
                    assert np.isclose(u[pick].mean(),(win-loss)/d.size)
                if scope=='all':
                    bt=u[ids].mean(1)
                    lo,hi=100*np.quantile(bt,[.025,.975])
                    if view in ('edited','clean'):
                        for i,(t,s) in enumerate(starts):
                            for k in mask:
                                r=records[t,s,CATS[k]]
                                delta=int(r['B'])-int(r[b])
                                if delta:swaps.append(dict(case=r['case'],task=t,view=r['view'],contrast='B-'+b,delta=delta))
                else:lo=hi=''
                effects.append(dict(task=scope,view=view,contrast='B-'+b,pp=100*u[pick].mean(),lo=lo,hi=hi,wins=win,losses=loss))
    return counts,effects,swaps
def report(pairs,trials,blocks):
    rows=[];loc=[]
    for g,mask in [('edited',CATS[1:]),('clean',CATS[:1]),('all',CATS)]:
        group=[r for r in pairs if r['view']in mask]
        eligible=[x for x in group if x['old_mm']!=''and x['BA_mm']!='']
        def avg(v,k):return float(np.mean([float(r[k])for r in v if r[k]!='']))
        loc.append(dict(view=g,n=len(group),clock=len(eligible),earlier_insertion=avg(eligible,'old_mm'),final_insertion=avg(eligible,'BA_mm'),median=float(np.median([float(r['BA_mm'])for r in eligible])),transverse=avg(eligible,'BL_mm'),relative_to_N=avg(eligible,'BN_mm'),first_edit=avg(group,'BA_early')))
        for a in ARMS:
            runs=[r for r in trials if r['arm']==a and r['view']in mask]
            ids={r['case']for r in runs}
            sub=[z for z in blocks if z['arm']==a and z['case']in ids and int(z['active'])]
            act={}
            if a!='N':
                def total(k):return sum(float(z[k])for z in sub)
                act=dict(guided=len(sub),entered=int(total('moved')),capped=int(total('capped')),preclip_mm=avg(sub,'preclip_mm'),clipped=int(total('clipped')),raw_clipped=int(total('raw_clipped')),requested_mm=avg(sub,'request_mm'),output_mm=avg(sub,'output_mm'),same=int(total('same')),grip_flips=int(total('grip_flips')),projection=total('cossum')/total('sqnorm'),cosine=total('cossum')/(total('sqnorm')*total('outnorm'))**.5)
            rows.append(dict(arm=a,view=g,n=len(runs),success=sum(int(r['success'])for r in runs),closed=sum(int(r['first_close'])>=0 for r in runs),touch=sum(int(r['touch'])for r in runs),lift=sum(int(r['lift'])for r in runs),diverged=sum(r['divergence']!=''for r in runs),blocks=sum(int(r['blocks'])for r in runs),**act))
    fields=list(rows[1])
    return [{k:z.get(k,'')for k in fields}for z in rows],loc
def main():
    import joint as j
    j.check();q=j.confirm('all_checks.json')
    assert q['executions']==288
    r=j.data('all_pairs.csv')
    counts,effects,swaps=compute(r)
    stats,loc=report(r,j.data('all_trials.csv'),j.data('all_blocks.csv'))
    names=['estimates.py','all_checks.json']
    for n,items in zip(['counts','effects','discordant','process','separation'],[counts,effects,swaps,stats,loc]):
        name=n+'.csv';j.table(name,items);names.append(name)
    j.put('results.json',dict(job=j.job(),files=j.keys(names),primary=[r for r in effects if r['task']=='all'and r['view']=='edited' and r['contrast']in ['B-L','B-N']]))
    print('PASS',q['executions'],q['steps'],q['blocks'])
if __name__=='__main__':main()
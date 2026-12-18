"""Main analysis. Require signed evidence of all 18432 executions."""
from estimand import *
from collections import Counter
def key(r):return tuple(r[k]for k in ('task','seed','fold','view','arm'))
def score():
    cpu()
    assert read('verification.json')['trials']==18432
    for name,digest in read('launch_receipt.json')['locked'].items():assert hashfile(name)==digest
    for name,digest in read('verification.json')['files'].items():assert hashfile(name)==digest
    raw=rows('rollouts.csv.gz');loc={key(d):d for d in rows('localization.csv.gz')}
    assert len(raw)==len(loc)==18432
    fields=['success','goal1','goal2','steps']
    x=ordered(raw,fields)
    assert np.array_equal(np.unique(x[...,0]),[0,1])
    summary=by_arm(x,fields,'control')
    full=[r for r in summary if r['metric']=='success']
    table('success.csv',full)
    counts=Counter();stops=Counter()
    for d in raw:
        a=loc[key(d)];assert d['donor']==a['donor']
        for v in [d['view']]+(['edited']if d['view']!='clean'else []):
            if d['success']=='0':
                counts[v,int(d['task']),d['arm'],d['goals']]+=1
            stops[v,d['arm'],d['stop']]+=1
    table('failed_goals.csv',[dict(part=v,task=t,arm=h,final_bits='bits_'+b,count=n) for (v,t,h,b),n in sorted(counts.items())])
    table('terminations.csv',[dict(part=v,arm=m,reason=r,n=stops[v,m,r])for v in V[:5]for m in A for r in ('success','limit','environment_stop')])
    clean=x[:,:,:,0:1,:,0];edit=x[:,:,:,1:,:,0]
    recovery=(1-clean)*edit;broken=clean*(1-edit)
    assert np.array_equal(edit-clean,recovery-broken)
    movement=ordered(list(loc.values()),['changed_motion'])[...,0].astype(bool)
    assert np.all(movement==movement[...,0:1])and not np.any(movement[:,:,:,0])
    moved=movement[:,:,:,1:,0]
    transitions=[]
    maskstats=[];paircheck={}
    for i,j in PAIRS:
        d=edit[...,i]-edit[...,j]
        c=clean[...,i]-clean[...,j];recover=recovery[...,i]-recovery[...,j];br=broken[...,i]-broken[...,j]
        assert np.array_equal(d-c,recover-br)
        a,b=A[i],A[j]
        masks={'all':np.ones_like(d,dtype=bool),'same_motion':~moved,'different_motion':moved}
        for first in (0,1):
            for second in (0,1):
                masks[f'clean_{first}{second}']=np.broadcast_to((clean[...,i]==first)&(clean[...,j]==second),d.shape)
        for label,mask in masks.items():
            count=int(mask.sum())
            dv=d[mask];w=int((dv>0).sum());l=int((dv<0).sum())
            sa=int(edit[...,i][mask].sum());sb=int(edit[...,j][mask].sum())
            assert sa-sb==w-l
            maskstats.append(dict(first=a,second=b,group=label,n=count,ok1=sa,ok2=sb,gains=w,losses=l,net=w-l,contribution_pp=100*(w-l)/d.size))
        for name,z in [('add_recovery',recover),('add_breaks',br),('gap_change',d-c),('edit_diff',d)]:
            q=z.mean((2,3));avg,l,h=intervals(q)
            transitions.append(dict(first=a,second=b,measure=name,net=int(z.sum()),pp=100*avg,lo=100*l,hi=100*h))
        for a_id in (i,j):
            if A[a_id]in paircheck:continue
            paircheck[A[a_id]]=dict(clean_repeated=int(3*clean[...,a_id].sum()),edited_ok=int(edit[...,a_id].sum()),breaks=int(broken[...,a_id].sum()),
               recoveries=int(recovery[...,a_id].sum()),ok_all_views=int(np.min(x[...,a_id,0],axis=3).sum()),ok_all_views_both_folds=int(np.min(x[...,a_id,0],axis=(2,3)).sum()),edited_all=int(np.min(edit[...,a_id],axis=3).sum()),
               worst_view_averaged_over_folds=float(x[...,a_id,0].mean(2).min(2).mean()))
    table('joint_strata.csv',maskstats);put('clean_to_edited.json',paircheck);table('decomposition.csv',transitions)
    def find(part,a,b):return next(r for r in full if r['part']==part and r['first']==a and r['second']==b)
    primary=find('edited','continuous','equal')
    kg=find('edited','continuous','kernel');delta=find('edited_minus_clean','continuous','equal')
    for d in full:print(d['part'],d['first'],d['second'],d['ok1'],d['ok2'],d['gains'],d['losses'],*[round(100*d[k],3)for k in ['diff','lo','hi']])
    put('main.json',dict(primary=primary,interaction=delta,increment=kg,primary_supported=bool(primary['lo']>0),
        incremental_supported=bool(kg['lo']>0),specific_supported=bool(primary['lo']>0 and delta['lo']>0),
        jobs=sorted({d['job']for d in raw}),records=len(raw),physical_starts=len({d['initial']for d in raw})))
    assert len({d['initial']for d in raw})==768
    print('PASS reconciled exact recovery and break identities, full matched panel')
if __name__=='__main__':score()

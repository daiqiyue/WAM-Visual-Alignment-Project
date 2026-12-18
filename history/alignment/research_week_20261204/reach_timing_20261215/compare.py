from tools0 import *
from route import arms
from itertools import combinations
def rate(x):
    w=np.sum(x,axis=0)
    return (w[:,0]/w[:,1]+1-w[:,2]/w[:,3])/2
def auc(g,a,split):
    bins=defaultdict(list)
    for r in g:bins[(r['task'],r['group']if split else '')].append(r)
    vals=[]
    for rs in bins.values():
        t=[float(r[a+'_norm'])for r in rs if r['fail']]
        f=[float(r[a+'_norm'])for r in rs if not r['fail']]
        if t and f:
            v=np.subtract.outer(t,f);vals.append((np.sum(v>0)+.5*np.sum(v==0),v.size))
    return sum(i for i,j in vals)/sum(j for i,j in vals)if vals else '',sum(j for i,j in vals),len(vals)
def main():
    check();verify('route_read.json');verify('support.json')
    key0={r['case']:r for r in csv0('support.csv')}
    a=csv0('route_cases.csv');val=[r for r in a if r['group']=='Clean demos'];evals=[r for r in a if r['group']!='Clean demos']
    assert len(val)==42 and len(evals)==72
    for r in evals:
        b=key0[r['case']];assert b['initial']==r['initial']and b['group']==r['group']
        r['fail']=1-int(b['N'])
    summary=[];pairs=[];bytask=[];masks=[]
    for label in ['Edits',*CATS,'All']:
        g=[r for r in evals if label=='All'or label==r['group']or label=='Edits'and r['group']!=CATS[0]]
        by=defaultdict(list)
        for r in g:
            w=r['fail']
            data=[]
            for m in arms:
                t=int(bool(r[m]))
                data.append([t*w,w,t*(1-w),1-w])
            by[int(r['task']),r['initial']].append(data)
        ids=sorted(by)
        q=np.array([np.sum(by[k],axis=0)for k in ids])
        assert q.shape==(24,5,4)
        base=rate(q);counts=q.sum(0)
        rng=np.random.default_rng(121516)
        ix=rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4
        times=(ix.reshape(20000,-1,1)==np.arange(24)).sum(1)
        s=(times@q.reshape(24,-1)).reshape(20000,len(arms),4)
        s=s[(s[:,0,1]>0)&(s[:,0,3]>0)]
        acc=.5*(s[:,:,0]/s[:,:,1]+1-s[:,:,2]/s[:,:,3])
        for i,k in enumerate(arms):
            tp,n,fp,p=map(int,counts[i]);a1,n1,z1=auc(g,k,False);a2,n2,z2=auc(g,k,True)
            bad=sum(r['fail']and bool(r[k])and not r['motor']for r in g)
            more=sum(not r['fail']and bool(r[k])and not r['motor']for r in g)
            summary.append(dict(group=label,arm=k,n=len(g),failures=n,hits=tp,successes=p,false_alarm=fp,precision=tp/(tp+fp)if tp+fp else '',ba=base[i],within_task=a1,task_pairs=n1,task_cells=z1,within_task_kind=a2,kind_pairs=n2,kind_cells=z2,other_fail=bad,other_success=more,validation_alerts=sum(bool(r[k])for r in val)))
            if k!='B':
                b=arms.index('B');d=100*(acc[:,b]-acc[:,i]);l,h=np.quantile(d,[.025,.975])
                extra=lambda y,test:sum(r['fail']==y and bool(r['B'])==test and bool(r[k])!=test for r in g)
                pairs.append(dict(group=label,contrast='B-'+k,pp=100*(base[b]-base[i]),lo=l,hi=h,valid=len(d),failure_B_only=extra(1,True),failure_other_only=extra(1,False),success_B_only=extra(0,True),success_other_only=extra(0,False)))
    for t in T:
        for group in ['Edits',*CATS]:
            s=[r for r in evals if int(r['task'])==t and (group==r['group']or group=='Edits'and r['group']!=CATS[0])]
            for k in arms:
                bytask.append(dict(task=t,group=group,arm=k,n=len(s),failures=sum(r['fail']for r in s),hit=sum(bool(r[k])and r['fail']for r in s),false_alarm=sum(bool(r[k])and not r['fail']for r in s)))
    for r in evals:masks.append(dict(case=r['case'],group=r['group'],task=r['task'],initial=r['initial'],failure=r['fail'],motor=r['motor'],**{k:r[k]for k in arms}))
    table('route_scores.csv',summary);table('route_pairs.csv',pairs);table('route_tasks.csv',bytask);table('route_alerts.csv',masks)
    put('route_result.json',dict(job=job(),files=take([F/n for n in ['compare.py','support.json','route_read.json','route_scores.csv','route_pairs.csv','route_tasks.csv','route_alerts.csv']])))
    print('PASS compared',len(summary),len(pairs))
if __name__=='__main__':main()
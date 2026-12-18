from tools0 import *
from compare import arms,rate,auc
from detector import stream
def report():
    check();verify('second_locked.json');m=get0('cohort.json')
    parent=m['source'];first=m['old']
    for path in [parent,first]:assert m['files'][path]==sha(path)
    sources={r['case_id']:r for r in read(parent)['rows']if r['arm']=='query_free_wrist_alignment'}
    history=read(first)['rows']
    rows0=csv0('second_cases.csv')
    cuts=[];summary=[];pairs=[]
    for r in rows0:
        c=r['case'];origin=sources[c];h=history[c]
        assert origin['checkpoint_sha256']==CK and origin['success']==h['native_success']
        r['fail']=int(not origin['success'])
        r['v496']=''if h['first_warning']is None else str(h['first_warning'])
        cuts.append(dict(case=c,task=r['task'],initial=r['initial'],group=r['group'],failure=r['fail'],**{a:r[a]for a in ['motor','v496',*arms]}))
    for name in ['Edits','All edits',*CATS,'Sensor Noise','All']:
        cohort=[r for r in rows0 if name=='All'or name==r['group']or name=='Edits'and r['group']in CATS[1:] or name=='All edits' and r['group']!='Clean']
        groups=defaultdict(list);names=[*arms,'motor','v496']
        for r in cohort:
            y=r['fail']
            groups[int(r['task']),r['initial']].append([[int(bool(r[a]))*y,y,int(bool(r[a]))*(1-y),1-y] for a in names])
        assert len(groups)==12
        count=np.array([np.sum(groups[id0],axis=0)for id0 in sorted(groups)])
        count0=count.sum(0)
        defined=min(count0[0,[1,3]])>0
        rng=np.random.default_rng(121516)
        idx=rng.integers(0,2,(20000,6,2))+np.arange(6)[None,:,None]*2
        z=count[idx].sum((1,2));z=z[(z[:,0,1]>0)&(z[:,0,3]>0)]
        acc=.5*(z[:,:,0]/z[:,:,1]+1-z[:,:,2]/z[:,:,3])
        for i,k in enumerate(names):
            tp,n,fp,p=map(int,count0[i])
            ba=rate(count)[i]if defined else ''
            auc1,n1,m1=auc(cohort,k,False)if k in arms else ('',0,0)
            auc2,n2,m2=auc(cohort,k,True)if k in arms else ('',0,0)
            summary.append(dict(group=name,arm=k,n=len(cohort),failures=n,hits=tp,successes=p,false_alarm=fp,precision=tp/(tp+fp)if tp+fp else '',ba=ba,within_task=auc1,task_pairs=n1,task_cells=m1,within_task_kind=auc2,kind_pairs=n2,kind_cells=m2))
            if k!='B'and defined:
                j=arms.index('B')
                b=100*(acc[:,j]-acc[:,i])
                lo,hi=np.quantile(b,[.025,.975])if len(b)else ('','')
                diff=lambda y,arm:sum(r['fail']==y and bool(r['B'])==arm and bool(r[k])!=arm for r in cohort)
                delays=[int(r['B'])-int(r[k])for r in cohort if r['B']and r[k]]
                pairs.append(dict(group=name,contrast='B-'+k,pp=100*(rate(count)[j]-ba),lo=lo,hi=hi,valid=len(b),failure_B_only=diff(1,True),failure_other_only=diff(1,False),success_B_only=diff(0,True),success_other_only=diff(0,False),both=len(delays),B_first=sum(v<0 for v in delays),B_later=sum(v>0 for v in delays)))
    for v in summary:
        if v['group']in ['Edits','All edits']:print(*(v[k]for k in ['group','arm','hits','failures','false_alarm','successes','ba','within_task_kind']))
    table('second_alarms.csv',cuts);table('second_scores.csv',summary);table('second_pairs.csv',pairs)
    put('second_receipt.json',dict(job=job(),files=take([F/n for n in ['second_locked.json','second_alarms.csv','second_scores.csv','second_pairs.csv','replicate.py','compare.py']])))
    print('PASS transfer metrics')
if __name__=='__main__':report()
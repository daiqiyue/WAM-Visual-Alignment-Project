from tools0 import *
def abc(episodes,frames,arm):
    intervals=[];r0=[]
    for row in episodes:
        scores=[float(r[arm])for r in frames[row['case']]]
        k=row['cl'];earlymax=None;late=None;reachable=0
        if k:
            assert len(scores)==int(k)//8
            if scores:
                late=scores[-1];earlymax=max(scores[:-1],default=-np.inf)
                if late>earlymax:
                    reachable=1;intervals.append((earlymax,late))
        r0.append(dict(case=row['case'],arm=arm,can_rank=reachable,eligible=int(bool(k)),previous_max=earlymax if earlymax is not None and np.isfinite(earlymax)else None,final=late,exact=int(row[arm+'_mark']=='exact')))
    # Endpoint sweep is an impossibility diagnostic. Never export the optimizer or threshold.
    best=max((sum(int(l<x<=h)for l,h in intervals)for x in {h for l,h in intervals}),default=0)
    withclose=sum(r['eligible']for r in r0)
    observed=sum(r['exact']for r in r0)
    assert observed<=best<=len(intervals)<=withclose
    return r0,dict(n=len(r0),with_close=withclose,measured=observed,individual_ceiling=len(intervals),common_ceiling=best,blocked_by_order=withclose-len(intervals))
def run():
    check();guard();verify('valid.json');verify('native.json')
    tables=[];details=[];capacity=[];groups=[]
    cases={r['case']:r for r in csvin('cases.csv')}
    for mode in ['valid','native']:
        episodes=csv0(mode+'_episodes.csv');frames=defaultdict(list)
        for z in csv0(mode+'_frames.csv'):frames[z['case']].append(z)
        names=['Clean demos']if mode=='valid'else [*CATS,'Edits','All']
        for label in names:
            rows0=[r for r in episodes if r['group']==label or label=='All'or label=='Edits'and r['group']!='Clean']
            for method,feature in [('learned','prob'),('speed','speed')]:
                rr,got=abc([dict(r,prob_mark=r['learned_mark'])for r in rows0],frames,feature)
                tables.append(dict(group=label,method=method,**got))
                if label not in ['Edits','All']:details+=[dict(group=label,**r)for r in rr]
            if mode=='valid':continue
            for branch in ['N','CB']:
                treated=lambda r:r['learned']!=''
                has=lambda r:r['learned_mark']=='exact'
                hit=lambda r:int(cases[r['case']][branch])
                w=sum(treated(r)for r in rows0)
                current=sum(hit(r)for r in rows0)
                n=len(rows0);can=sum(treated(r)*(1-hit(r))for r in rows0)
                record=dict(group=label,fallback=branch,n=n,baseline=current,failures=n-current,alerts=w,exposed_successes=w-can,addressable_failures=can,exact_failures=sum(has(r)*(1-hit(r))for r in rows0),missed_failures=n-current-can,perfect_upper=current+can)
                capacity.append(record)
                if branch=='N'and label not in ['Edits','All']:
                    for r in rows0:groups.append(dict(case=r['case'],group=label,initial=r['initial'],task=r['task'],mark=r['learned_mark'],N=hit(r),CB=int(cases[r['case']]['CB']),can_change=int(treated(r))))
    table('ranking.csv',tables);table('eligibility.csv',details);table('opportunity.csv',capacity);table('support.csv',groups)
    put('support.json',dict(job=job(),files=take([F/f for f in ['bound.py','ranking.csv','eligibility.csv','opportunity.csv','support.csv','valid.json','native.json']]+[R/'cases.csv'])))
    print('PASS exploratory support check')
if __name__=='__main__':run()
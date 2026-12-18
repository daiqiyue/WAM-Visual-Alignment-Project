"""Audit the complete set of paired recovery and regression cases, including unchanged failures."""
import json
from anchors import rows,ROOT
def compute():
    trials={(r['stage'],r['case'],r['arm']):r for r in rows('event_details.csv')}
    nxt={(r['case'],r['arm']):r for r in rows('all_trials.csv')}
    pairs=rows('paired.csv')
    detail=[];summary=[]
    for p in pairs:
        c=p['case'];n=int(nxt[c,'N']['first_close']);k=int(p['first_k'])if p['first_k'] else None
        for a in 'NLCAH':
            current=trials['fourth',c,'B'];ctrl=trials['third'if a=='H'else 'fourth',c,'B'if a=='H'else a]
            u=int(current['success']);v=int(ctrl['success'])
            assert u==int(p['new_B'])and v==int(p['old_B'if a=='H'else 'new_'+a])
            def evt(r):return ''.join(r[key] for key in ['touch','lift'])
            pred=lambda r:sum(map(int,r['goals'][:2]))
            if k is None:assert u==v
            detail.append(dict(case=c,task=p['task'],state=p['state'],view=current['view'],control=a,delta=u-v,first=k,native_close=n,
                by_native_close=int(k is not None and 0<=k<=n),B=u,other=v,B_close=current['first_close'],other_close=ctrl['first_close'],
                B_touch_lift=evt(current),other_touch_lift=evt(ctrl),B_goals=current['goals'],other_goals=ctrl['goals'],
                B_placements=pred(current),other_placements=pred(ctrl)))
    assert len(detail)==360
    for name in ('clean','light','texture','edited'):
        for a in 'NLCAH':
            group=[r for r in detail if r['control']==a and (r['view']==name or name=='edited'and r['view']!='clean')]
            assert len(group)==(48 if name=='edited'else 24)
            fail=[r for r in group if r['other']==0]
            remaining=[r for r in fail if r['B']==0]
            gain=[r for r in group if r['delta']>0];loss=[r for r in group if r['delta']<0]
            summary.append(dict(view=name,control=a,n=len(group),control_fail=len(fail),rescued=len(gain),lost=len(loss),
                both_failed=len(remaining),no_request=sum(r['first']is None for r in remaining),changed_goal_string=sum(r['B_goals']!=r['other_goals']for r in remaining),
                B_no_placement=sum(r['B_placements']==0 for r in remaining),B_one_placement=sum(r['B_placements']==1 for r in remaining),B_both_placements=sum(r['B_placements']==2 for r in remaining),
                rescues=' '.join(r['case']for r in gain),regressions=' '.join(r['case']for r in loss)))
    return detail,summary
if __name__=='__main__':
    import joint as j
    j.check();j.confirm('timing.json')
    detail,summary=compute()
    j.table('paired_events.csv',detail);j.table('failure_summary.csv',summary)
    j.put('cases_check.json',dict(job=j.job(),files=j.keys(['failure_cases.py','paired_events.csv','failure_summary.csv','timing.json'])))
    print('PASS complete case accounting',len(detail))

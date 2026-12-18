from joint import *
from core import linesof
from rebuild import verify_trial,close
from physics import events
def audit(j,control,roster,geo,oldpos,original,motion):
    path=F/f'actions_{j}.bin'
    ticket=confirm(f'done_{j}.json')
    phys=confirm(f'physics_{j}.json')
    rec={(r['case'],r['arm']):r for r in data(f'physics_{j}.csv')}
    inputs=control['pilot']if j=='pilot'else control['groups'][int(j)]
    cal=load0('calibration.json')
    assert phys['cases']==ticket['completed']==4*len(inputs)
    groups=defaultdict(dict);blocks=[];summary=[];pairs=[]
    for v,x in linesof(path):
        c=v['case'];a=v['arm']
        assert c in inputs and a not in groups[c] and rec[c,a]['cmd']==v['executed']==digest(x)
        assert v['geometry']=={n:geo[c][n]for n in v['geometry']}
        groups[c][a]=(v,x)
    for c in inputs:
        h,s,native,_=tape(roster[c]);r=original[c];t=int(r['t'])
        assert r['state']==digest(s)and r['actions']==digest(native)
        state=r['state'];g=groups[c]
        assert len(g)==4 and set(g)==set('ALCB')
        active=[];tr={}
        for a,(v,x)in g.items():
            assert v['initial']==state and t==v['task'] and v['lock']==hh('frozen.json')
            b,k=verify_trial(cal,v,x,native)
            blocks+=b;active.append(k)
            tr[a]=np.asarray(v['wrist'])
            info=rec[c,a]
            assert int(info['success'])==v['success']==('0'not in info['goals'])
            summary.append(dict(case=c,task=t,arm=a,view=r['view'],state=state,success=int(v['success']),steps=len(x),reason=v['reason'],first_close=int(info['first_close']),touch=int(info['touch']),lift=int(info['lift']),first_edit=k,divergence=v['diverged'],active=sum(u['active']for u in b),moved=sum(u['moved']for u in b),blocks=len(b),seconds=v['seconds'],vision=v['vision_s'],job=v['job'],goals=info['goals']))
        assert len(set(active))==1
        k=active[0]
        if k is not None:
            b=g['B'][0]['packets'][k//8]
            for a,(v,x)in g.items():
                close(x[:k],native[:k],0.)
                e=v['packets'][k//8]
                for key in ['p','raw','proposal']:close(e[key],b[key],0.)
        tr['N']=oldpos[c+'_wrist']
        n,touch,lift=events(native,oldpos[c+'_bits'],oldpos[c+'_positions'])
        summary.append(dict(case=c,task=t,arm='N',view=r['view'],state=state,success=int(h['success']),steps=len(native),reason='success'if h['success']else'step_limit'if len(native)==520 else'simulator_done',first_close=n,touch=touch,lift=lift,first_edit=None,divergence=None,active=0,moved=0,blocks=(len(native)+7)//8,seconds='',vision='',job='',goals=''))
        z=dict(case=c,task=t,view=r['view'],state=state,clock=n,first_k=k,old_mm=motion[c]['BA_mm']if n>=0 else '',**{a:int(g[a][0]['success'])for a in 'ALCB'},N=int(h['success']))
        for arm in 'ALCN':
            def sep(j):return 1000*np.linalg.norm(tr['B'][j,:2]-tr[arm][j,:2])if j is not None and 0<=j<min(len(tr['B']),len(tr[arm]))else ''
            z['B'+arm+'_mm']=sep(n)
            z['B'+arm+'_early']=sep(k+8 if k is not None else None)
        pairs.append(z)
    return summary,pairs,blocks
def main():
    check();which=sys.argv[1]
    plan=confirm('frozen.json')
    assert which=='all' and confirm('physics_complete.json')['n']==288
    roster={r['case_id']:r for r in read('panel.json')['cases']}
    geo=read('named_sites.json')['cases']
    oldpos=npget('verified_starts.npz')
    motion={r['case']:r for r in data(PRE/'all_pairs.csv')}
    assert read('baseline.json')['trace']==sha('verified_starts.npz')
    original={r['case']:r for r in data('original.csv')}
    out0=[];pairs=[];blocks=[];src=['rebuild.py','analyze.py','protocol.md','frozen.json',PRE/'all_pairs.csv',G/'verified_starts.npz',G/'baseline.json']
    tags=['pilot']if which=='pilot'else ['pilot']+[str(j)for j in range(len(plan['groups']))]
    for j in tags:
        a,b,d=audit(j,plan,roster,geo,oldpos,original,motion)
        print('verified',j,len(b),len(d))
        out0+=a;pairs+=b;blocks+=d
        src+=[f'physics_{j}.json',f'done_{j}.json']
    assert len(set(r['case']for r in pairs))==len(pairs)==(1 if which=='pilot'else 72)
    for suffix,rs in [('trials',out0),('pairs',pairs),('blocks',blocks)]:
        name=which+'_'+suffix+'.csv'
        table(name,rs);src.append(name)
    put(which+'_checks.json',dict(job=job(),cases=len(pairs),executions=len(pairs)*4,steps=sum(r['steps']for r in out0 if r['arm']!='N'),blocks=len(blocks),files=keys(src)))
    print('PASS reconstruction',len(blocks))
if __name__=='__main__':main()
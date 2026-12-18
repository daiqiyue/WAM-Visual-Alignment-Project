"""Independent count directly from the binary record stream and plot the first point of disagreement."""
from joint import *
from axes import streams
def main():
    check()
    config=confirm('frozen.json')
    frozen=hh('frozen.json')
    orig={p['case']:p for p in data('original.csv')}
    own=db('reference.npz')
    full={}
    for tag in ['pilot',*map(str,range(12))]:
        report=confirm('done_'+tag+'.json')
        for r,x in streams(tag):
            c,a=r['case'],r['arm']
            assert report['plan']==r['lock']==frozen
            assert digest(x)==r['executed'] and orig[c]['state']==r['initial']
            assert (c,a)not in full and r['steps']==len(x) and 0<len(x)<=520
            assert r['success']==(r['reason']=='success')
            assert r['reason']!='step_limit'or len(x)==520
            full[c,a]=r,x
    assert len(full)==288
    details=[]
    for c,p in orig.items():
        native=own[c+'_commands']
        arms={k:full[c,k][1] for k in 'ALCB'};arms['N']=native
        def score(k):return int(p['success'])if k=='N'else int(full[c,k][0]['success'])
        for a in 'LCAN':
            u=arms['B'];v=arms[a];n=min(len(u),len(v))
            steps=np.flatnonzero(np.any(u[:n]!=v[:n],axis=1))
            start=int(steps[0])if len(steps)else None
            if start is None:assert len(u)==len(v) and score(a)==score('B')
            k=(start//8)*8 if start is not None else 0
            psi=full[c,'B'][0]['packets'][k//8]
            if a!='N':
                other=full[c,a][0]['packets'][k//8]
                assert psi['seed']==other['seed']and psi['p']==other['p']and psi['raw']==other['raw']
            b=k+min(8,n-k)
            diff=u[k:b]-v[k:b]
            m=dict(case=c,task=p['t'],view=p['view'],contrast='B-'+a,object_success=score('B'),other_success=score(a),delta=score('B')-score(a),identical=int(start is None),first_changed_step=start,first_block_start=k if start is not None else None,changed_in_first_block=int(np.any(diff!=0,axis=1).sum()),grip_changes_first_block=int((diff[:,6]!=0).sum()),xy_command_rms=float(np.mean(diff[:,:2]**2)**.5),z_rot_command_rms=float(np.mean(diff[:,2:6]**2)**.5),object_reason=full[c,'B'][0]['reason'])
            details.append(m)
    out=[]
    for g in ['Clean','Light Conditions','Background Textures','edited']:
        for a in 'LCAN':
            sub=[d for d in details if d['contrast']=='B-'+a and (d['view']!='Clean'if g=='edited'else d['view']==g)]
            out.append(dict(view=g,comparison='B-'+a,n=len(sub),B=sum(x['object_success']for x in sub),control=sum(x['other_success']for x in sub),wins=sum(x['delta']==1 for x in sub),losses=sum(x['delta']==-1 for x in sub),identical=sum(x['identical']for x in sub)))
    table('first_change.csv',details)
    table('actor_readback.csv',out)
    put('actor_readback.json',dict(job=job(),records=len(full),files=keys([Path(__file__).name,'actor_readback.csv','first_change.csv','frozen.json','reference.npz',*['done_'+t+'.json'for t in ['pilot',*map(str,range(12))]]])))
    print('PASS independent actor records')
if __name__=='__main__':main()
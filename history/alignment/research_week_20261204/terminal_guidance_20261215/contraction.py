"""Post hoc contraction bound at the first shared active state. Offline records only."""
import numpy as np
from effects_timing import *
from anchors import streams
def compute():
    h=np.cumsum(json.loads((ROOT/'calibration.json').read_text())['w'])[::-1]
    radius=.12*(h@h)/np.max(np.abs(h))*1000
    anc={(r['case'],r['contrast']):r for r in rows('anchors.csv')}
    p={r['case']:r for r in rows('all_pairs.csv')}
    draws,W=sample(list(p.values()),15122411)
    rows0=[]
    for tag in ['pilot',*map(str,range(71))]:
        rec={v['arm']:v for v,x in streams(tag)}
        c=rec['B']['case'];r=p[c]
        if not r['first_k']:continue
        k=int(r['first_k']);d={key:v['packets'][k//8]for key,v in rec.items()}
        for a in 'LAC':
            key='B-'+a;row=anc[c,key]
            b=d['B']['info'];q=d[a]['info']
            for attr in ['forecast','slot','strength']:assert b[attr]==q[attr]
            s=float(b['strength'])
            assert 0<s<=.5
            v=1000*(np.array(b['point'])-np.array(q['point']))
            def project(arm):
                g=d[arm]['info'];w0=1000*s*(np.array(g['point'])-g['forecast'][:2])
                y=w0*min(1.,radius/max(np.linalg.norm(w0),1.e-15))
                res=h@np.array(d[arm]['requested'])*1000
                np.testing.assert_allclose(y,res,atol=1.e-10,rtol=0)
                return y
            after=project('B')-project(a)
            def take(k):return np.array([float(row[k+'_'+i])for i in 'xy'])
            np.testing.assert_allclose(after,take('requested'),atol=1.e-10,rtol=0)
            norm=np.linalg.norm
            assert norm(after)<=s*norm(v)+1.e-10
            rows0.append(dict(case=c,task=r['task'],state=r['state'],view=r['view'],contrast=key,k=k,slot=b['slot'],s=s,radius_mm=radius,
                clipped=int(max(q['peak'],b['peak'])>.12),site_mm=norm(v),gate_mm=s*norm(v),request_mm=norm(after),
                command_mm=norm(take('fourth_command')),wrist_mm=norm(take('fourth_wrist'))))
    out=[]
    for name,vs in GROUPS.items():
        for a in 'LAC':
            group=[r for r in rows0 if r['view']in vs and r['contrast']=='B-'+a]
            M=np.eye(24)[[draws.index((int(r['task']),r['state']))for r in group]]
            names=('site_mm','gate_mm','request_mm','command_mm','wrist_mm')
            V=np.array([[r[k]for k in names]for r in group])
            Z=W@(M.T@V)
            res=Z[:,2]/Z[:,0]
            lo,hi=np.quantile(res,[.025,.975])
            out.append(dict(view=name,contrast='B-'+a,n=len(group),capped=sum(r['clipped']for r in group),radius_mm=radius,mean_s=np.mean([r['s']for r in group]),
                **dict(zip(names,V.mean(0))),retention=V[:,2].sum()/V[:,0].sum(),lo=lo,hi=hi))
    return rows0,out
if __name__=='__main__':
    import joint as j
    j.check();j.confirm('mechanism.json')
    r,z=compute()
    j.table('gate_cases.csv',r);j.table('gate_summary.csv',z)
    j.put('gate.json',dict(job=j.job(),files=j.keys(['contraction.py','gate_cases.csv','gate_summary.csv','mechanism.json'])))
    print('PASS disk projection and contraction',len(r))

"""Squared-distance identity for a frozen reference site at the common trigger."""
import numpy as np
from effects_timing import *
from anchors import streams
def compute():
    d={r['case']:r for r in rows('endpoints.csv')};ss,W=sample(list(d.values()),15122410)
    wrist={};base={}
    with np.load(ROOT/'reference.npz',allow_pickle=False)as z:
        for c,p in d.items():
            if not int(p['available']):continue
            k=int(p['k'])
            base[c]=z[c+'_wrist'][k+8,:2]
    for prefix,n in [('third_',12),('',71)]:
        for tag in ['pilot',*map(str,range(n))]:
            for v,x in streams(tag,prefix):
                c=v['case'];a=v['arm']
                if c in base:wrist[c,a,prefix]=np.asarray(v['wrist'])[int(d[c]['k'])+8,:2]
    detail=[];out=[]
    for c,p in d.items():
        if c not in base:continue
        t=np.array([float(p[k])for k in 'xy'])
        for step,prefix in [('third','third_'),('fourth','')]:
            b=wrist[c,'B',prefix]
            for a in 'LNAC':
                x=base[c] if a=='N'else wrist[c,a,prefix]
                h=(b-x)*1000.;u=(t-x)*1000.
                gain=2*h@u;cost=h@h;net=gain-cost
                before=float(p['native'if a=='N'else step+'_'+a])
                after=float(p[step+'_B'])
                assert abs(net-(before**2-after**2))<1.e-7
                detail.append(dict(case=c,view=p['view'],state=p['state'],task=p['task'],stage=step,contrast='B-'+a,alignment=gain,size=cost,reduction=net,improved=int(net>1.e-10),worse=int(net< -1.e-10)))
    for view,vs in GROUPS.items():
        for stage in ['third','fourth']:
            for a in 'LNAC':
                sub=[r for r in detail if r['view']in vs and r['stage']==stage and r['contrast']=='B-'+a]
                u=np.array([[r[k]for k in ['alignment','size','reduction']]for r in sub])
                mat=np.eye(24)[[ss.index((int(r['task']),r['state']))for r in sub]]
                vals=W@(mat.T@u)/(W@mat.sum(0))[:,None]
                lo,hi=np.quantile(vals,[.025,.975],axis=0)
                row=dict(view=view,stage=stage,contrast='B-'+a,n=len(sub),improved=sum(r['improved']for r in sub),worse=sum(r['worse']for r in sub))
                for i,k in enumerate(('alignment','size','reduction')):
                    row[k]=u[:,i].mean();row[k+'_lo']=lo[i];row[k+'_hi']=hi[i]
                out.append(row)
    return detail,out
if __name__=='__main__':
    import joint as j
    j.check();j.confirm('sites.json')
    d,r=compute()
    j.table('vectors.csv',d);j.table('decomposition.csv',r)
    j.put('decomposition.json',dict(job=j.job(),files=j.keys(['vectors.csv','decomposition.csv','vectors.py','sites.json'])))
    print('PASS exact decomposition',len(d))

"""Shadow requests on B's own saved histories. Never score them as L executions."""
import numpy as np
from effects_timing import *
from anchors import streams
from grasp_field import params
def compute():
    cfg=json.loads((ROOT/'calibration.json').read_text())
    h=np.cumsum(cfg['w'])[::-1];cap=.12*(h@h)/np.max(np.abs(h))*1000
    keys={r['case']:r for r in rows('all_pairs.csv')}
    gate={r['case']:r for r in rows('gate_cases.csv') if r['contrast']=='B-L'}
    blocks=[];means=[]
    for tag in ['pilot',*map(str,range(71))]:
        for v,x in streams(tag):
            if v['arm']!='B':continue
            c=v['case'];p=keys[c]
            if p['view']=='Clean':continue
            mu,pts,w=params(cfg,v['task'],v['geometry']['sites'])
            local=[]
            for index,y in enumerate(v['packets']):
                d=y['info'];i=d['slot'];s=d['strength']
                if not s:continue
                lb=pts[[1,3],i,:]
                np.testing.assert_array_equal(lb[1],d['point'])
                gap=np.linalg.norm(lb[1]-lb[0])*1000
                q=(lb-d['forecast'][:2])*1000*s
                req=q*np.minimum(1,cap/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1.e-14))
                np.testing.assert_allclose(req[1],1000*h@np.array(y['requested']),atol=1.e-10,rtol=0)
                z=np.linalg.norm(req[0]-req[1]);assert z<=gap*s+1.e-10
                if not local:
                    assert 8*index==int(p['first_k'])
                    np.testing.assert_allclose(z,float(gate[c]['request_mm']),atol=1.e-10)
                local.append(dict(case=c,view=p['view'],state=p['state'],task=p['task'],k=8*index,first=int(len(local)==0),slot=i,s=s,gap_mm=gap,weighted_mm=gap*s,requested_mm=z))
            blocks+=local
    assert len(blocks)==int(next(r for r in rows('process.csv')if r['arm']=='B'and r['view']=='edited')['guided'])
    for scope in ('first','subsequent','all'):
        rr=[r for r in blocks if scope=='all'or (scope=='first')==bool(r['first'])]
        total=lambda k:sum(z[k]for z in rr)
        means.append(dict(group=scope,n=len(rr),inputs=len(set(z['case']for z in rr)),strength=total('s')/len(rr),gap_mm=total('gap_mm')/len(rr),weighted_mm=total('weighted_mm')/len(rr),requested_mm=total('requested_mm')/len(rr),fraction=total('requested_mm')/total('gap_mm')))
    return blocks,means
if __name__=='__main__':
    import joint as j
    j.check();j.confirm('gate.json');b,m=compute()
    j.table('shadow.csv',b);j.table('shadow_summary.csv',m)
    j.put('shadow.json',dict(job=j.job(),files=j.keys(['shadow.py','shadow.csv','shadow_summary.csv','gate.json'])))
    print('PASS shadow',len(b))

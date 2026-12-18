"""Offline-only reference sites. No model or simulator import in this analysis."""
from effects_timing import *
from anchors import streams
from grasp_field import params
def compare():
    plan=json.loads((ROOT/'roles.json').read_text())
    config=json.loads((ROOT/'calibration.json').read_text())
    pairs=rows('third_all_pairs.csv')
    keys={p['case']:p for p in pairs}
    out={};audit=[];eq=np.testing.assert_array_equal
    with np.load(ROOT/'reference.npz',allow_pickle=False)as f:
        for p in pairs:
            c=p['case'];r=plan['cases'][c];cfg=plan['bytask'][str(r['task'])]
            assert str(r['task'])==p['task']
            pos=f[c+'_positions'][0,r['slots'],:2]
            target=pos+np.asarray(cfg['offset'])
            out[c]=dict(case=c,task=p['task'],state=p['state'],view=p['view'],available=int(p['first_k']!=''),k=p['first_k'],slot='',subject='',x='',y='',truth=target)
        for prefix,n in [('third_',12),('',71)]:
            for tag in ['pilot',*map(str,range(n))]:
                for v,x in streams(tag,prefix):
                    c=v['case'];a=v['arm'];p=out[c];r=plan['cases'][c];t=r['task']
                    truth=p['truth']
                    mu,vs,w=params(config,t,v['geometry']['sites'])
                    b=vs[-1]-mu[:,:2];z=vs[2]-mu[:,:2]
                    gap=np.abs(np.linalg.norm(z,axis=1)-np.linalg.norm(b,axis=1))
                    assert gap.max()<1.e-12
                    if prefix and a=='B':
                        for i,h in enumerate(r['slots']):
                            d=dict(case=c,task=t,state=p['state'],view=p['view'],slot=i,subject=r['subjects'][h],trace_index=h,x=truth[i,0],y=truth[i,1],norm_gap_mm=gap[i]*1000)
                            for name,point in zip('MALCB',np.concatenate([mu[None,:,:2],vs])):
                                d[name+'_x']=point[i,0];d[name+'_y']=point[i,1];d[name+'_err']=1000*np.linalg.norm(point[i]-truth[i])
                            audit.append(d)
                        for name,point in zip('MALCB',np.concatenate([mu[None,:,:2],vs])):
                            p['site_'+name]=1000*np.linalg.norm(point-truth,axis=1).mean()
                    key=('third_'if prefix else 'fourth_')+a
                    p[key]=''
                    p['selected_'+a]=''
                    if not p['available']:
                        p['native']=''
                        continue
                    k=int(p['k']);d=v['packets'][k//8]['info']
                    i=d['slot'];point=truth[i]
                    if p['slot']!='':assert i==p['slot']
                    p['slot']=i;p['subject']=r['subjects'][r['slots'][i]]
                    p['x'],p['y']=point
                    eq(vs['ALCB'.index(a),i],d['point'])
                    p['selected_'+a]=1000*np.linalg.norm(np.array(d['point'])-point)
                    p[key]=1000*np.linalg.norm(np.asarray(v['wrist'])[k+8,:2]-point)
                    p['native']=1000*np.linalg.norm(f[c+'_wrist'][k+8,:2]-point)
    for c,p in out.items():del p['truth']
    assert len(audit)==144 and len(out)==72
    return sorted(audit,key=lambda r:(r['case'],r['slot'])),list(out.values())
def summary(rr):
    starts,W=sample(rr,15122410)
    out=[]
    for view,vs in GROUPS.items():
        for mode in ('site','selected','third','fourth'):
            sub=[r for r in rr if r['view']in vs and (mode=='site'or r['available'])]
            use=np.eye(24)[[starts.index((int(r['task']),r['state']))for r in sub]]
            count=W@use.sum(0)
            assert np.min(count)>0
            def col(a):return np.array([float(r[mode+'_'+a if a!='N'else 'native'])for r in sub])
            b=col('B')
            for a in dict(site='MALCB',selected='ALCB',third=ARMS,fourth=ARMS)[mode]:
                x=col(a);diff=x-b
                vals=(W@(use.T@np.stack([x,diff],1)))/count[:,None]
                lo,hi=np.quantile(vals,[.025,.975],axis=0)
                out.append(dict(view=view,stage=mode,arm=a,n=len(sub),dist_mm=x.mean(),lo=lo[0],hi=hi[0],less_by_B_mm=diff.mean(),delta_lo=lo[1],delta_hi=hi[1],closer_B=int((diff>0).sum()),further_B=int((diff<0).sum())))
    return out
if __name__=='__main__':
    import joint as j
    j.check();j.confirm('roles.json');j.confirm('mechanism.json')
    audit,rr=compare()
    names=['site_errors.py','roles.json','mechanism.json','effects_timing.py']
    for n,rs in zip(['sites','endpoints','distances'],[audit,rr,summary(rr)]):
        j.table(n+'.csv',rs);names.append(n+'.csv')
    j.put('sites.json',dict(job=j.job(),files=j.keys(names)))
    print('PASS paired sites',len(audit))

"""Independent reconstruction of every trajectory from the recorded block outputs and wrist history."""
import numpy as np
def close(x,y,tol=2.e-11):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def tocmd(v):
    z=np.asarray(v,float).copy()
    z[:,6]=np.where(z[:,6]>=.5,-1.,1.)
    return z
def verify_trial(cal,v,x,source):
    reset=v['reset']
    assert reset['counter']==reset['reference_cache_entries_after']==0
    assert len(v['wrist'])==len(x)+1 and len(v['packets'])==(len(x)+7)//8
    arm=v['arm']
    task=v['task'];sites=np.array(v['geometry']['sites'])
    mu=np.asarray(cal['params'][str(task)]['xyz'])[::2]
    w=np.asarray(cal['w'])
    response=np.tri(8)@w
    response=response[::-1]
    first=None;active=None;block=[]
    for l,d in enumerate(v['packets']):
        k=8*l
        assert d['seed']==7+l
        end=min(len(x)-k,8)
        pose=np.asarray(d['p'])
        close(np.array(v['wrist'][k]).astype('float32'),pose[:3])
        cmd=tocmd(d['output']);raw=tocmd(d['raw'])
        close(cmd[:end],x[k:k+end],0.)
        if first is None:
            close(raw[:min(len(source)-k,8)],source[k:k+8],0.)
            if not np.array_equal(cmd,raw):first=k
        proposal=np.vstack([x[:k,:3],np.array(d['proposal'])])
        endpoint=pose[:3].copy()
        for t in range(k,k+8):
            for j in range(min(t+1,8)):endpoint+=proposal[t-j]*w[j]
        q=d['info']
        close(endpoint,q['forecast'])
        dist=np.linalg.norm(mu-endpoint,axis=1)
        i=int(dist.argmin())
        assert i==q['slot']
        if k==0 or x[k-1,-1]<0:weight=.5*max(0.,1.-(dist[i]*10)**2)**2
        else:weight=0.
        close(weight,q['strength'])
        if weight>0 and active is None:active=k
        a,b=sites[:,2*i];origin=mu[i,:2]
        line=a-origin
        if np.linalg.norm(line)<=1.e-12:line=np.array([1.,0.])
        project=(b-origin).dot(line)
        pick=dict(A=a,B=b,L=origin+line*project/(line@line),C=origin+np.copysign(1.,1 if project==0 else project)*line*np.linalg.norm(b-origin)/np.linalg.norm(line))[arm]
        close(pick,q['point'])
        step=weight*(pick-endpoint[:2])
        request=response[:,None]*step/(response@response)
        peak=np.linalg.norm(request,axis=1).max();close(peak,q['peak'])
        if peak>.12:request*=.12/peak
        close(request,d['requested'])
        effective=np.asarray(d['effective']);entered=np.asarray(d['entered'])
        out=cmd[:,:2]-raw[:,:2]
        if not np.any(request):
            assert not np.any(effective) and not np.any(entered)
            close(cmd,raw,0.)
        def rms(z):return float(np.mean(z*z)**.5)
        def length(z):return float(np.linalg.norm(response@z)*1000.)
        block.append(dict(case=v['case'],arm=arm,k=k,slot=i,weight=weight,requested=rms(request),effective=rms(effective),entered=rms(entered),output=rms(out),request_mm=length(request),entered_mm=length(entered),output_mm=length(out),grip_flips=int((cmd[:end,6]!=raw[:end,6]).sum()),n=end,other=rms(cmd[:end,2:6]-raw[:end,2:6]),same=int(np.array_equal(cmd[:end],raw[:end])),active=int(weight>0),capped=int(peak>.12),moved=int(np.any(entered)),cossum=float(np.sum(request*out)),sqnorm=float(np.sum(request**2)),outnorm=float(np.sum(out**2))))
    assert first==v['diverged']
    return block,active

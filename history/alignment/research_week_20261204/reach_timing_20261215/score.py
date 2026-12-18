from detector import *
methods=['learned','clock','speed']
def mark(when,cl):
    if when is None:return 'miss' if cl is not None else 'silent'
    if cl is None:return 'no_close'
    assert when//8<cl//8
    return 'exact' if when//8+1==cl//8 else 'early'
def one(m,t,e,g,i,u):
    first,periods=stream(u,t,m,True)
    inds=np.flatnonzero(u[:,6]>0);cl=int(inds[0])if len(inds)else None
    z=dict(case=e,task=t,group=g,initial=i,cl=cl,cmd=digest(u))
    for a,k in first.items():
        if k is not None:
            assert stream(u[:k+8],t,m)[0][a]==k
            fake=u.copy();fake[k+8:]=0.;fake[k+8:,6]=1.
            assert stream(fake,t,m)[0][a]==k
        z[a]=k;z[a+'_mark']=mark(k,cl)
    return z,[dict(case=e,k=k,prob=p,speed=d) for k,p,d in periods]
def items(g,rs):
    good=np.array([[int(r[a+'_mark']=='exact') for a in methods]for r in rs])
    sums=defaultdict(list)
    for i,r in enumerate(rs):sums[r['task'],r['initial']].append(good[i])
    rng=np.random.default_rng(121516)
    draw=0
    for t in T:
        x=np.array([np.sum(sums[t,z],axis=0)for z in sorted([i for k,i in sums if k==t])])
        draw=draw+x[rng.integers(len(x),size=(20000,len(x)))].sum(1)
    out=[]
    for j,a in enumerate(methods):
        z=Counter(r[a+'_mark']for r in rs);n=len(rs);w=z['exact']+z['early']+z['no_close']
        d=good[:,j]-good[:,1]
        lo,hi=np.quantile((draw[:,j]-draw[:,1])*100/n,[.025,.975])
        out.append(dict(group=g,method=a,n=n,warn=w,exact=z['exact'],early=z['early'],miss=z['miss'],no_close=z['no_close'],silent=z['silent'],precision=z['exact']/w if w else 0.,vs_clock=int(d.sum()),wins=int((d>0).sum()),losses=int((d<0).sum()),lo=lo,hi=hi))
    return out
def main():
    check();m=verify('frozen.json');verify('input.json')
    mode=sys.argv[1];assert mode in ['valid','native']
    obs=[];tr=[]
    if mode=='valid':
        val=clean('validation');assert not set(m['train'])&{r['e']for r in val}
        for r in val:
            z,q=one(m,r['t'],r['e'],'Clean demos',r['e'],r['u']);obs.append(z);tr+=q
        groups=['Clean demos']
    else:
        verify('valid.json');guard()
        ref=read('baseline.json')['records']
        for r in read('panel.json')['cases']:
            c=r['case_id'];b,s,u,trace=tape(r)
            assert digest(u)==ref[c]['cmd'] and digest(s)==ref[c]['initial']
            z,q=one(m,r['train_id'],c,r['category'],digest(s),u)
            obs.append(z);tr+=q
        groups=[*CATS,'Edits','All']
    summary=[]
    for g in groups:
        rs=[r for r in obs if g=='All'or r['group']==g or g=='Edits'and r['group']!='Clean']
        summary.extend(items(g,rs))
    for r in summary:print(r['group'],r['method'],r['exact'],r['warn'],r['n'],r['early'],round(r['precision'],3))
    top=summary[0];passed=(3*top['exact']>=2*top['warn'] and (top['exact']>=21 and top['vs_clock']>=4 if mode=='valid'else top['exact']>=12))
    files=[F/'frozen.json']
    for k,v in [('episodes',obs),('frames',tr),('counts',summary)]:
        n=mode+'_'+k+'.csv';table(n,v);files.append(F/n)
    put(mode+'.json',dict(files=take(files),job=job(),eligible=bool(passed)))
    print('PASS check',mode,'gate',bool(passed))
if __name__=='__main__':main()
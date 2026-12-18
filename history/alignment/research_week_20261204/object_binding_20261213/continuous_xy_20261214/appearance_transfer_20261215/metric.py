"""Separate the shared registration metric from the interaction with donor-specific wrist weights."""
from geometry import *
def run():
    cpu()
    agg=rows('swap/matching.csv')
    assert len(agg)==1536
    orig=read('routes.json.gz');sw=read('swap/proposals.json.gz');labels=read('labels.json.gz')
    records=[];freq={};peak=0.;site_peak=0.
    # Every transferred vector and its donor are checked before use.
    for g in agg:
        t=T.index(int(g['task']));b=int(g['block']);f=int(g['fold']);v=V.index(g['view']);j=f*4+v
        block=[]
        for u in range(4):
            k=t*128+4*b+u
            s=orig[k];p=sw[k];Y=labels[k]
            assert s['seed']==p['seed']==Y['seed']
            co,ke=s['routes'][3*j+1:3*j+3];other=p['routes'][j]
            ref=co['donor'];assert ref==ke['donor']==other['donor']
            w,_,cap=weights(ref);w=w[:cap:8,1:]
            G=w.T@w/len(w)
            xy=lambda z:np.asarray(z['xyz'])[:,:2]*1000
            e=np.array(Y['truth'])[:,:2]*1000-xy(ke)
            r=xy(co)-xy(ke);h=xy(other)-xy(ke)
            block.append((G,e,r,h,ref,w))
        vals=[]
        for u in (0,2):
            a,e,r,h,i,w=block[u];c,z,p,q,k,m=block[u+1]
            assert np.max(abs(r-q))<1.e-8 and np.max(abs(p-h))<1.e-8
            delta=r-p
            inner=lambda x,y:np.sum(x*y)
            common=inner(((a+c)/2)@(e-z),delta)
            variant=inner(((a-c)/2)@(e+z-r-p),delta)
            err=lambda w,v:np.square(w@v).sum()/len(w)
            direct=(err(w,e-h)-err(w,e-r)+err(m,z-q)-err(m,z-p))/2
            peak=max(peak,abs(common+variant-direct))
            if i==k:assert abs(variant)<1.e-12
            records.append(dict(task=T[t],block=b,fold=f,view=V[v],slots=f'{u}-{u+1}',ref_i=i,ref_j=k,same=int(i==k),path_gap=direct,common=common,varying=variant))
            vals.append(direct)
        site_peak=max(site_peak,abs(np.mean(vals)-(float(g['path_exchanged'])-float(g['path_continuous']))))
    assert len(records)==3072 and max(peak,site_peak)<1e-7
    table('wrist_metric.csv',records)
    by=[]
    for part in V[:5]:
        sub=[x for x in records if x['view']==part or (part=='edited'and x['view']!='clean')]
        for match in ['all','same','different']:
            sel=[x for x in sub if match=='all' or x['same']==(match=='same')]
            if sel:
                by.append(dict(view=part,refs=match,n=len(sel),**{key:np.mean([r[key]for r in sel])for key in ['path_gap','common','varying']}))
    table('wrist_summary.csv',by)
    put('wrist_check.json',dict(pairs=len(records),max_identity_error_mm2=peak,max_crosscheck_mm2=site_peak))
    print('PASS all paired metric identities',len(records),peak,site_peak)
if __name__=='__main__':run()

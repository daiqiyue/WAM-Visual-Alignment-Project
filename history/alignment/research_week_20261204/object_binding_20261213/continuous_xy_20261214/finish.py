"""Unified comparisons on exactly paired physical starts. No tuning."""
from estimand import *
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
AR=A+('excluded','projected')
names=['Equal','Continuous','Kernel','Leave-out','Projected']
conds=['Clean','Light','Texture','Sensor','All edits','Edits − clean']
def extract():
    for z in ('transfer','projection'):
        proof=read(z+'/audit.json')
        assert proof['trials']==6144 and proof['repeats']==6 and proof['max_command_error']<1e-8
        for k,h in proof['sources'].items():assert hashfile(k)==h
    data=rows('rollouts.csv.gz')+rows('transfer/trials.csv.gz')+rows('projection/trials.csv.gz')
    x=np.full((6,N,2,4,5),np.nan)
    layout={};seen=set()
    for q in data:
        i=int(q['seed']);t=int(q['task']);fold=int(q['fold']);view=q['view'];arm=q['arm']
        idx=i-1201521000-t*1000
        assert 0<=idx<N and int(q['success'])==int(set(q['goals'])=={'1'})
        key=i,fold,view
        cond=(t,q['initial'],q['donor'],q['cap'])
        assert layout.setdefault(key,cond)==cond and (key,arm)not in seen
        seen.add((key,arm))
        x[T.index(t),idx,fold,V.index(view),AR.index(arm)]=int(q['success'])
    assert len(layout)==6144 and len(seen)==30720 and np.isfinite(x).all()
    matrix=[];pairs=[];taskrows=[]
    for j,v in enumerate(V[:5]):
        vals=x[:,:,:,j:j+1]if j<4 else x[:,:,:,1:]
        matrix.append(dict(part=v,n=vals[...,0].size,**{a:int(vals[...,i].sum())for i,a in enumerate(AR)}))
    table('five_arms.csv',matrix)
    e=extended(x)
    for a,b in [(1,0),(1,2),(2,0),(3,2),(3,1),(1,4),(4,2),(4,0)]:
        diff=e[...,a]-e[...,b]
        p,l,h=intervals(diff.mean(2))
        for j,v in enumerate(V):
            o=dict(first=AR[a],second=AR[b],part=v,pp=p[j]*100,lo=l[j]*100,hi=h[j]*100,
                 task_lo=0.,task_hi=0.,fold0=diff[:,:,0,j].mean()*100,fold1=diff[:,:,1,j].mean()*100,
                 n='',gain='',loss='',same='',up='',down='',tie='')
            by=diff[...,j].mean((1,2))
            o['task_lo'],o['task_hi']=np.quantile(100*by[tasks()].mean(1),[.025,.975])
            for t in range(6):
                taskrows.append(dict(first=AR[a],second=AR[b],part=v,t=T[t],pp=100*by[t]))
            if j<5:
                vv=x[:,:,:,j:j+1]if j<4 else x[:,:,:,1:];raw=vv[...,a]-vv[...,b]
                starts=raw.sum((2,3))
                o.update(n=raw.size,gain=int((raw>0).sum()),loss=int((raw<0).sum()),same=int((raw==0).sum()),up=int((starts>0).sum()),down=int((starts<0).sum()),tie=int((starts==0).sum()))
                assert o['gain']-o['loss']==matrix[j][AR[a]]-matrix[j][AR[b]]
            pairs.append(o)
    table('five_contrasts.csv',pairs);table('five_tasks.csv',taskrows)
    compare={(r['first'],r['second'],r['part']):r for r in pairs}
    for prefix,tag in [('transfer','excluded'),('projection','projected')]:
        for r in rows(prefix+'/results.csv'):
            if (tag,r['against'],r['part'])in compare:
                u=compare[tag,r['against'],r['part']];ref=[u['pp'],u['lo'],u['hi']]
            elif (r['against'],tag,r['part'])in compare:
                u=compare[r['against'],tag,r['part']];ref=[-u['pp'],-u['hi'],-u['lo']]
            else: continue
            np.testing.assert_allclose(ref,[100*float(r[f])for f in ['diff','lo','hi']],rtol=0,atol=1e-10)
    z=rows('blend_geometry.csv.gz')
    counts=[]
    for k in (0,1):
        verdict=[]
        for u in z:
            if u['view']=='clean'or int(u['beats_all'])!=k:continue
            score=x[T.index(int(u['task'])),int(u['seed'])%1000,int(u['fold']),V.index(u['view'])]
            verdict.append(score[1]-score[4])
        counts.append(dict(beats_all=k,n=len(verdict),gain=verdict.count(1),loss=verdict.count(-1),net=int(sum(verdict))))
    assert sum(q['net']for q in counts)==matrix[4]['continuous']-matrix[4]['projected']
    table('projection_strata.csv',counts)
    return matrix,compare,counts
def draw(rep):
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.2),gridspec_kw={'width_ratios':[.92,1.08]})
    ia=[('excluded','kernel'),('continuous','projected')]
    for u,(a,b),c,title in zip(axes,ia,['#146b60','#3564a1'],['Leave-out minus Kernel','Continuous minus Projected']):
        u.set_title(title,loc='left',fontweight='bold',fontsize=12,color='#183647',pad=11)
        u.axvline(0,lw=1.1,color='#799098')
        u.grid(axis='x',color='#d5dfe4',alpha=.6)
        u.set_axisbelow(True)
        for j,v in enumerate(V):
            y=5-j;r=rep[a,b,v]
            if j==4:u.axhspan(.56,1.44,color='#edf5f5',zorder=-1)
            u.plot([r['lo'],r['hi']],[y,y],lw=2.3,color=c,solid_capstyle='round')
            u.scatter([r['pp']],[y],s=62,edgecolor='white',c=c,zorder=3)
            u.text(1.02,y,f"{r['pp']:+.2f}",transform=u.get_yaxis_transform(),va='center',color=c,fontsize=10,fontweight='bold',clip_on=False)
        u.set_ylim(-.48,5.48);u.set_yticks(range(5,-1,-1),conds,fontsize=9)
        u.tick_params(axis='both',length=0,pad=6,colors='#304c5e')
        for sp in u.spines.values():sp.set_visible(False)
        u.set_xlabel('Change in success (percentage points)',fontsize=9.5,color='#304c5e')
    left=min(-2,np.floor(min(rep[a,b,v]['lo']for a,b in ia for v in V)))
    right=max(6,np.ceil(max(rep[a,b,v]['hi']for a,b in ia for v in V)))
    for u in axes:u.set_xlim(left,right)
    fig.subplots_adjust(left=.106,right=.93,bottom=.2,top=.86,wspace=.62)
    fig.savefig(D/'additional.png',dpi=185,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
if __name__=='__main__':
    cpu()
    matrix,compare,groups=extract()
    draw(compare)
    print('PASS paired 30720',matrix[-1],groups)

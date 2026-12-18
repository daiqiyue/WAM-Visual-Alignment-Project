from estimand import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ink='#142f3e';green='#007b70';orange='#b75229';blue='#3c63a2';ash='#657e88';grid='#d6e1e4'
labels=['Clean','Lighting','Texture','Sensor','All edits']
tasknames=['T0   Two mugs','T1   Mug + pudding','T4   Soup + cheese','T5   Soup + sauce','T6   Two moka pots','T7   Cheese + butter']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ash,'ytick.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.edgecolor':grid,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':12})
def finish(fig,name):
    b=io.BytesIO();fig.savefig(b,format='png',dpi=185,facecolor='white')
    plt.close(fig);store(name+'.png',b.getvalue())
def first():
    a=[r for r in rows('success.csv')if r['first']=='continuous'and r['part']in V[:5]]
    fig,xx=plt.subplots(1,2,figsize=(10.1,3.96))
    fig.subplots_adjust(left=.134,right=.935,top=.82,bottom=.19,wspace=.34)
    pl=min(0,min(float(x['lo'])*100 for x in a));ph=max(0,max(float(x['hi'])*100 for x in a));pad=(ph-pl)*.055
    for ax,b,c in zip(xx,('equal','kernel'),(green,blue)):
        ax.set_title('Continuous vs '+b.capitalize())
        ax.axhspan(-.50,.48,color='#edf4f4',zorder=-3)
        ax.set_xlim(pl-pad,ph+pad);ax.set_ylim(-.53,4.54)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.7);ax.axvline(0,color=ash,lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_yticks([]);ax.set_xlabel('Success difference (points)',labelpad=8,fontsize=10.5)
        for j,v in enumerate(V[:5]):
            q,=[r for r in a if r['part']==v and r['second']==b]
            est,l,h=[float(q[k])*100 for k in ('diff','lo','hi')]
            y=4-j;ax.plot([l,h],[y,y],color=c,lw=2.3,solid_capstyle='round')
            ax.plot(est,y,'o',color=c,ms=8,markeredgecolor='white')
            ax.text(1.025,y,f'{est:+.2f}',va='center',ha='left',transform=ax.get_yaxis_transform(),color=c,weight='bold',fontsize=10.8)
    xx[0].set_yticks(range(4,-1,-1),labels);finish(fig,'contrasts')
def second():
    val=rows('geometry_arm.csv');fig,xx=plt.subplots(1,2,figsize=(10.1,3.98))
    fig.subplots_adjust(left=.136,right=.91,top=.78,bottom=.15,wspace=.38)
    for ix,(ax,name,label)in enumerate(zip(xx,['site_mm','path_mm'],['Object location error (mm)','Planned wrist error (mm)'])):
        ax.set_title(label,pad=10)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.7);ax.set_yticks([])
        ax.set_ylim(-.55,4.56);ax.axhspan(-.50,.48,color='#edf4f4',zorder=-3)
        numbers={ (r['part'],r['model']):float(r['mean']) for r in val if r['metric']==name}
        ax.set_xlim(0,max(numbers.values())*1.07)
        for j,v in enumerate(V[:5]):
            u=[numbers[v,k]for k in A];y=4-j
            ax.plot([min(u),max(u)],[y,y],color='#a6b8c1',lw=2)
            for h,c,s in zip([0,2,1],[orange,blue,green],['s','D','o']):
                ax.plot(u[h],y,s,color=c,ms=6.5 if h!=1 else 8,label=A[h].capitalize()if ix+j==0 else None,markeredgecolor='white',mew=.65)
            ax.text(1.01,y,f'{u[1]-u[0]:+.2f}',transform=ax.get_yaxis_transform(),va='center',color=green,weight='bold',fontsize=10.2)
    xx[0].set_yticks(range(4,-1,-1),labels)
    fig.legend(ncol=3,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.02))
    finish(fig,'location')
def third():
    data=rows('rollouts.csv.gz')
    results={(int(r['task']),r['seed'],r['fold'],r['view'],r['arm']):int(r['success'])for r in data}
    fig,ax=plt.subplots(figsize=(10.1,4.3));fig.subplots_adjust(left=.236,right=.89,top=.80,bottom=.145)
    x=[]
    for t in T:
        vals=[s-results[t,q,f,v,'equal']for (i,q,f,v,a),s in results.items()if t==i and a=='continuous'and v!='clean']
        assert len(vals)==768;x.append([vals.count(-1),vals.count(1)])
    z=max(max(pair)for pair in x)*1.26
    ax.set_xlim(-z,z);ax.set_ylim(-.55,5.5);ax.set_yticks(range(5,-1,-1),tasknames);ax.set_axisbelow(True)
    ax.grid(axis='x',color=grid,lw=.65);ax.axvline(0,color=ink,lw=.85)
    ax.set_xlabel('Paired changes across 768 edited inputs per task',fontsize=10,labelpad=9)
    for j,(l,h) in enumerate(x):
        y=5-j
        for v,c,sg in [(l,orange,-1),(h,green,1)]:
            ax.barh(y,sg*v,color=c,height=.49)
            ax.text(sg*(v+.02*z),y,str(v),va='center',ha='left' if sg==1 else 'right',color=c,fontsize=10.5,weight='bold')
        ax.text(1.02,y,f'{h-l:+d}',transform=ax.get_yaxis_transform(),va='center',weight='bold')
    for x,n,c in [(.24,'Equal only',orange),(.75,'Continuous only',green),(1.04,'Net',ink)]:
        ax.text(x,1.06,n,ha='center',transform=ax.transAxes,color=c,weight='bold')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True,symmetric=True))
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v,i:str(int(abs(v)))))
    finish(fig,'tasks')
def fourth():
    from verify import loadblock
    import zipfile
    case=rows('geometry_and_action.csv.gz')
    selected={}
    for k,v in [('gain','1'),('loss','-1')]:
        pool=[r for r in case if r['first']=='continuous'and r['second']=='equal' and r['view']!='clean' and r['effect']==v]
        if not pool:return
        selected[k]=min(pool,key=lambda r:(int(r['seed']),int(r['fold']),V.index(r['view'])))
    put('illustrations.json',selected)
    fig,xx=plt.subplots(2,3,figsize=(10.1,4.42),gridspec_kw={'width_ratios':[1,1,3.3]})
    fig.subplots_adjust(left=.025,right=.962,top=.865,bottom=.09,wspace=.22,hspace=.32)
    for q,r in enumerate(selected.values()):
        seed=int(r['seed']);t=int(r['task']);idx=4*int(r['fold'])+V.index(r['view'])
        with zipfile.ZipFile(D/f'xy_frames{t}.zip')as z:
            with np.load(io.BytesIO(z.read(str(seed)+'.npz')))as file:imgs=file['rgb'][idx%4]
        for j in range(2):xx[q,j].imshow(imgs[j],interpolation='nearest');xx[q,j].set_axis_off()
        chunk,cmd,poses=loadblock('batch%03d.npz'%(seed%1000));start=0;ax=xx[q,2]
        got=0
        for trial in chunk['rows']:
            for j,hit in enumerate(trial['runs']):
                n=(hit['steps']+7)//8
                if trial['seed']==seed and trial['index']==idx and j<2:
                    a=poses[start:start+n,2]*100
                    ax.plot(np.arange(n)*8,a,color=[orange,green][j],lw=1.8,label=A[j].capitalize()+(' passes' if hit['hit']else ' fails'))
                    got+=1
                start+=n
        assert got==2
        ax.legend(loc='upper right',frameon=True,framealpha=.9,fontsize=8.3,ncol=2,borderpad=.2,labelspacing=.2)
        ax.grid(axis='y',color=grid,lw=.65);ax.set_ylabel('Height (cm)',fontsize=8.8);ax.tick_params(labelsize=8)
        ax.set_title('T{}   /   {}   /   {}   /   Fit {}'.format(t,r['view'].capitalize(),seed,r['fold']),size=10,pad=3)
    for ax,label in zip(xx[0,:2],['External','Wrist']):ax.set_title(label,fontsize=10,pad=3,loc='center')
    xx[1,2].set_xlabel('Simulation step',size=9)
    finish(fig,'examples')
if __name__=='__main__':cpu();first();second();third();fourth();print('PASS figures')

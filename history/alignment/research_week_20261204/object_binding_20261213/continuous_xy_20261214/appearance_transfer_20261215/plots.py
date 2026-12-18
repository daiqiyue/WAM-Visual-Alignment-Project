from estimand import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ink='#153345';teal='#02776a';red='#a94a2e';blue='#31559f';ash='#496779';pale='#d6e2e6'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ash,'ytick.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.edgecolor':pale,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':12})
names=['Clean','Lighting','Tabletop','Sensor','All edits','Edits − clean']
def end(fig,name):
    a=io.BytesIO();fig.savefig(a,dpi=185,format='png',facecolor='white',bbox_inches='tight',pad_inches=.07)
    plt.close(fig);store(name+'.png',a.getvalue())
def forest(tab):
    fig=plt.figure(figsize=(9.4,3.4));ax=fig.add_axes([.15,.19,.53,.73])
    ax.set_ylim(5.65,-.75)
    ax.set_yticks(range(6),names)
    ax.set_axisbelow(True);ax.grid(axis='x',color=pale,lw=.8)
    ax.axvline(0,color=ash,lw=1)
    ax.axhspan(4.54,5.5,color='#eaf4f3',zorder=-1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    for j,r in enumerate(tab):
        y,lo,hi=[float(r[k])for k in ['pp','lower','upper']]
        c=teal if j==5 else blue
        ax.plot([lo,hi],[j,j],lw=2.6,color=c)
        ax.plot(y,j,'o',ms=8,mfc=c,mec='white',mew=1.1)
        ax.text(1.05,j,f'{y:+.2f}   [{lo:+.2f}, {hi:+.2f}]',transform=ax.get_yaxis_transform(),va='center',color=c,weight='bold'if j==5 else 'normal')
    ax.set_xlabel('Success difference in percentage points',labelpad=7)
    ax.text(1.05,-.83,'Difference  [95% interval]',transform=ax.get_yaxis_transform(),fontsize=10.5,color=ash)
    ax.text(0,-.83,'Continuous minus Kernel',weight='bold',transform=ax.get_yaxis_transform())
    end(fig,'effects')
def byblock():
    b=rows('by_block.csv');t=rows('by_task.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,4.0),gridspec_kw={'width_ratios':[1.05,1],'wspace':.55})
    def val(a,key,part):return [float(r['pp'])for r in a if r['part']==part]
    x,y=[np.asarray(val(b,'block',v))for v in ('clean','edited')]
    low=min(min(x),min(y))-2;hi=max(max(x),max(y))+2
    ax[0].plot([low,hi],[low,hi],color=ash,ls='--',lw=1)
    from collections import Counter
    for (a,c),n in Counter(zip(np.round(x,6),np.round(y,6))).items():
        ax[0].scatter(a,c,s=44*n,color=teal if c>a else red,alpha=.76,edgecolors='white',lw=.7)
    ax[0].plot(np.mean(x),np.mean(y),marker='D',ms=8,mec='white',mew=1.1,mfc=ink)
    ax[0].set(xlim=(low,hi),ylim=(low,hi),xlabel='Clean gap (pp)',ylabel='Edited gap (pp)')
    ax[0].set_box_aspect(1)
    ax[0].set_title('A   Appearance blocks')
    x,y=[np.asarray(val(t,'task',v))for v in ('clean','edited')]
    ax[1].set_yticks(range(6),[f'Task {k}'for k in T]);ax[1].set_ylim(5.55,-.65)
    ax[1].axvline(0,lw=1,color=ash)
    for i,(a,c)in enumerate(zip(x,y)):
        ax[1].plot([a,c],[i,i],color='#91a8b1',lw=1.5)
    ax[1].scatter(x,range(6),s=49,edgecolor=blue,marker='o',label='Clean',facecolor='white',lw=1.55,zorder=3)
    ax[1].scatter(y,range(6),s=44,color=teal,marker='D',label='Edited',lw=0,zorder=3)
    ax[1].set_title('B   Fixed tasks')
    ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,ncol=2)
    ax[1].set_xlabel('Continuous minus Kernel (pp)')
    for a in ax:
        a.grid(axis='both',lw=.6,color=pale);a.set_axisbelow(True);a.xaxis.set_major_locator(MaxNLocator(5))
    end(fig,'blocks')
def compare():
    r=rows('contrasts.csv');f=rows('swap/gaps.csv')
    clear=[]
    for h in r+f:
        pair=h.get('contrast','continuous_minus_kernel')
        left,right=pair.split('_minus_')
        clear.append(dict(scope=h['part'],left=left,right=right,n=h['n'],left_success=h['continuous'],right_success=h['kernel'],left_only=h['wins'],right_only=h['losses'],pp=h['pp'],low=h['lower'],high=h['upper']))
    table('all_comparisons.csv',clear)
    fig,axs=plt.subplots(1,2,figsize=(10.3,3.45),sharey=True,gridspec_kw={'wspace':.29})
    for z,ax in enumerate(axs):
        ax.set_title(['A   Matched minus exchanged','B   Exchanged minus Kernel'][z])
        ax.axvline(0,lw=1,color=ash)
        ax.set_ylim(5.6,-.7);ax.set_yticks(range(6),names)
        c=[teal,red][z]
        for i,item in enumerate(f[6*z:6*z+6]):
            y,l,h=[float(item[k])for k in ('pp','lower','upper')]
            ax.plot([l,h],[i,i],lw=2.15,color=c);ax.plot(y,i,'o',ms=7,mfc=c,mec='white')
            ax.text(1.025,i,f'{y:+.2f}',va='center',transform=ax.get_yaxis_transform(),fontsize=10,weight='bold',color=c)
        ax.set_axisbelow(True);ax.grid(axis='x',color=pale,lw=.6)
        ax.set_xlabel('Success difference (pp)')
        ax.xaxis.set_major_locator(MaxNLocator(5))
    end(fig,'swap_effects')
if __name__=='__main__':
    cpu()
    assert read('audit.json')['count']==18432
    forest(rows('contrasts.csv'));byblock();compare()
    print('PASS charts and normalized paired tables')

from support import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ink='#163743';teal='#007b71';gold='#aa4a24';blue='#3665a1';ash='#607987';grid='#d7e1e3'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ash,'ytick.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.edgecolor':grid,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':14,'axes.titlesize':12})
def finish(f,name):
    b=io.BytesIO();f.savefig(b,format='png',dpi=190,facecolor='white')
    plt.close(f);store(name+'.png',b.getvalue())
def geometry():
    g=read('geometry.json')['validation'];m=g['results']
    f,(a,b)=plt.subplots(1,2,figsize=(10.1,3.48),gridspec_kw={'width_ratios':[1.08,1]})
    f.subplots_adjust(wspace=.14,left=.18,right=.985,bottom=.19,top=.82)
    names=['equal','wrist','true_min','continuous'];labs=['Equal','Per-site rule','Best available¹','Continuous²']
    a.set_title('Planned wrist error  /  mm²');b.set_title('Successes  /  168 motion trials')
    for ax in (a,b):
        ax.set_ylim(-.49,3.5);ax.set_yticks([])
    a.set_yticks([3,2,1,0],labs);a.set_xlim(0,45);a.set_xticks([0,10,20,30,40]);a.grid(axis='x',color=grid,lw=.7);a.set_axisbelow(True)
    b.set_xlim(0,1);b.set_xticks([])
    for i,(k,c)in enumerate(zip(names,[ash,teal,gold,blue])):
        value=m['path_'+k]['mean'];y=3-i
        a.barh(y,value,height=.46,color=c);a.text(value+.6,y,f'{value:.1f}',va='center',color=c,weight='bold')
        if i==3:b.text(.03,y,'No execution at these coordinates',color=blue,va='center',size=10.5,style='italic');continue
        ok=g['count'][k]if i else 133
        detail='reference' if not i else ('1 gain, 3 losses'if i==1 else '1 gain, 4 losses')
        b.text(.03,y,str(ok),fontsize=14,weight='bold',color=c,va='center')
        b.text(.24,y,detail,va='center',color=ink)
        b.axhline(y-.5,color=grid,lw=.7)
    finish(f,'geometry')
def contrasts():
    ep=read('endpoints.json');match=read('matched.json')
    f,axes=plt.subplots(1,2,figsize=(10.1,3.8))
    f.subplots_adjust(wspace=.13,left=.19,right=.97,bottom=.19,top=.82)
    for a,title,dat,key,c in zip(axes,['Compared with Equal','Compared with shuffled choices'],[ep,match],['wrist_eq','wrist_excess'],[teal,blue]):
        a.set_title(title);a.set_ylim(-.6,4.6);a.set_xlim(-1.45,3.65)
        a.set_xticks([-1,0,1,2,3]);a.set_yticks([]);a.set_xlabel('Success difference (percentage points)',fontsize=10,labelpad=9)
        a.axvspan(-1.45,3.65,ymin=0,ymax=.21,color='#edf4f5',zorder=-4)
        a.grid(axis='x',lw=.7,color=grid);a.set_axisbelow(True);a.axvline(0,lw=1,color=ash)
        for j,code in enumerate(('clean','light','texture','sensor','edited')):
            r=dat[code]['results'][key];x,l,h=[r[k]*100 for k in ('mean','lo','hi')]
            y=4-j;a.plot([l,h],[y,y],color=c,lw=2.15,solid_capstyle='round')
            a.plot(x,y,'o',ms=7,color=c,markeredgecolor='white')
            a.text(3.6,y,f'{x:+.2f}',ha='right',va='center',fontsize=10,color=c,fontweight='bold')
    axes[0].set_yticks(range(4,-1,-1),['Clean','Lighting','Texture','Sensor','All edits'])
    finish(f,'contrasts')
def cases():
    row=next(r for r in rows('motion_pairs.csv')if r['first']=='496')
    f,ax=plt.subplots(figsize=(10.1,2.9));f.subplots_adjust(left=.01,right=.99,bottom=.05,top=.94)
    ax.set_xlim(-2.5,8.15);ax.set_ylim(-.92,2.15);ax.axis('off')
    ax.text(-2.3,1.83,'Reference motion',color=ash,size=10)
    for j in range(8):
        if j in (0,3):ax.add_patch(FancyBboxPatch((j+.025,-.42),.95,2.52,boxstyle='round,pad=0.015,rounding_size=0.07',facecolor='#eaf2f4',edgecolor='#98b1b8',lw=1))
        ax.text(j+.5,1.83,f'{j:03b}',ha='center',color=ink if j in (0,3)else ash,weight='bold'if j in (0,3)else 'normal')
    for i in [1,2]:
        y=2-i;ax.text(-2.3,y,'Demo '+row['donor'+str(i)],va='center',weight='bold')
        for j,d in enumerate(row['switch'+str(i)]):
            ok=int(d);c=teal if ok else gold
            ax.add_patch(FancyBboxPatch((j+.1,y-.302),.8,.604,boxstyle='round,pad=0.01,rounding_size=0.06',facecolor=c,edgecolor='none'))
            ax.text(j+.5,y,'Pass'if ok else 'Fail',ha='center',va='center',color='white',weight='bold',size=10.4)
    ax.text(-2.3,-.78,'Left to right    Stove  /  Pot 2  /  Pot 1.     0 = Equal     1 = Original',size=10,color=ash)
    finish(f,'motions')
if __name__=='__main__':
    cpu();geometry();contrasts();cases();print('PASS three figures')

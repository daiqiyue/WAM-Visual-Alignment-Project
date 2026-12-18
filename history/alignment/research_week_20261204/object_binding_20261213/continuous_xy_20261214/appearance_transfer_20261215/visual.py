import zipfile
from estimand import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from draw import texture
def run():
    cpu()
    assert read('frame_check.json')['states']==768
    data=np.array(read('changes.json'))
    assert data.shape==(768,9)
    configs=read('cases.json')['configs']
    chart=[]
    for j,k in enumerate(('Lighting','Texture','Sensor')):
        for q,key in enumerate(('External','Wrist')):
            d=data[:,3+j*2+q]
            chart.append(dict(view=k,cam=key,minimum=d.min(),mean=d.mean(),median=np.median(d),maximum=d.max()))
    table('pixel_changes.csv',chart)
    fig,axs=plt.subplots(3,5,figsize=(10.4,6.6),gridspec_kw={'wspace':.045,'hspace':.06})
    for i,(t,b) in enumerate([(0,0),(4,15),(6,31)]):
        s=1215040000+t*1000+4*b
        path=D/f'xy_frames{t}.zip'
        with zipfile.ZipFile(path)as z:
            with np.load(io.BytesIO(z.read(str(s)+'.npz')))as a:
                x=a['rgb']
                assert int(a['block'])==b
        for j,p in enumerate([*x[:,0],texture(configs[b]['material'])]):
            ax=axs[i,j]
            ax.imshow(p,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            for side in ax.spines.values():side.set_visible(False)
            if not i:ax.set_title(['Clean','Lighting','Tabletop','Sensor','Texture tile'][j],fontsize=11,color='#163847',fontweight='bold')
            if not j:ax.set_ylabel(f'Task {t}   ·   Block {b}',fontsize=10,color='#173a42')
    fig.subplots_adjust(top=.92,left=.055,right=.998,bottom=.02)
    f=io.BytesIO();fig.savefig(f,format='png',dpi=168,facecolor='white',bbox_inches='tight',pad_inches=.06)
    store('new_views.png',f.getvalue())
    print('PASS fixed preview 0, 15, 31. All pixel changes audited.')
if __name__=='__main__':run()

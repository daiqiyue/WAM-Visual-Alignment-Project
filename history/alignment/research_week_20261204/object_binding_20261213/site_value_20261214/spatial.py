"""Learn residuals from clean out-of-fold images. No labels needed at inference."""
from support import *
from scipy.spatial.transform import Rotation
from scipy.special import softmax
from types import SimpleNamespace
def descriptor(grid,pose,cal,points):
    rgb=[]
    for i,name in enumerate(['external','wrist']):
        v=cal[name]
        if not i:rot=np.array(v['world_rotation']);o=np.array(v['world_xyz'])
        else:
            r=Rotation.from_rotvec(pose[3:6]).as_matrix()
            rot=r@v['hand_to_camera_rotation'];o=np.array(pose[:3])+r@v['grip_to_camera_in_hand']
        loc=(points-o)@rot;depth=-loc[:,2]
        uv=.5-.5*loc[:,:2]/np.maximum(depth,1e-10)[:,None]/np.tan(np.deg2rad(v['fovy']/2))
        visible=(depth>0)&(uv>=0).all(1)&(uv<1).all(1)
        ft=np.clip(14*uv-.5,0,13)
        left=ft.astype(int);right=np.minimum(left+1,13)
        col,row=left.T;ec,er=right.T;c,d=(ft-left).T[:,:,None]
        h=grid[i]
        z=((1-d)*((1-c)*h[row,col]+c*h[row,ec])+d*((1-c)*h[er,col]+c*h[er,ec]))
        z[~visible]=0;rgb.append(z)
    return np.column_stack(rgb)
def regress(x,y):
    y0=y.mean(0);avg=x.mean(0);xc=x-avg
    K=xc@xc.T;lam=.10*np.trace(K)/len(K)
    assert lam>0 and len(K)>=12
    w=xc.T@np.linalg.solve(K+np.eye(len(K))*lam,y-y0)
    b=y0-avg@w
    return w,b,lam
class Optics:
    def __init__(self):
        self.h=read('heads.json.gz')
        self.bank={int(k):{n:np.array(r) for n,r in v.items()}for k,v in read('bank.json.gz')['bank'].items()}
        self.params={}
        self.worst=0.
    def group(self,t):return self.h['sites'][str(t)]
    def train(self):
        with zipfile.ZipFile(D/'train_grid.zip')as z:
            for t in T:
                for f in (0,1):
                    prefix=f'{t}:{f}'
                    meta=self.h['models'][prefix];cal=meta['camera']
                    ids=self.h['folds'][str(t)][f]['location']
                    assert set(ids).isdisjoint(meta['library'])
                    rows=[unfold(z.read(f'e{i}.npz'))for i in ids]
                    for i,v in enumerate(meta['heads']['original']):
                        if v['fixed']:continue
                        pos=np.asarray(v['points']);assert pos.shape==(81,3)
                        x=np.stack([descriptor(g,pose,cal,pos).ravel() for g,pose,_ in rows])
                        y=np.array([self.bank[j]['points'][i,:2]*1000 for j in ids])
                        w,b,lam=regress(x,y)
                        self.params[f'{prefix}:{i}']=(w,b,lam)
        return self
    def dump(self):
        b=io.BytesIO()
        np.savez_compressed(b,**{k+'_'+s:v for k,q in self.params.items()for s,v in zip('wbr',q)})
        store('kernel.npz',b.getvalue())
    def restore(self):
        with np.load(D/'kernel.npz')as z:
            self.params={k[:-2]:tuple(z[k[:-2]+'_'+s]for s in 'wbr')for k in z.files if k.endswith('_w')}
        return self
    def image(self,t,f,grid,pose,eq,ori):
        prefix=f'{t}:{f}';base=self.h['models'][prefix];heads=base['heads']
        feat=np.zeros((len(eq),2,7))
        mid=(eq+ori)[:,:2]*500
        for i,v in enumerate(heads['original']):
            if v['fixed']:
                assert np.max(np.abs(eq[i]-ori[i]))<1e-10
                continue
            pts=np.array(v['points']);xy=1000*pts[:,:2];prior=np.array(v['prior'])
            x=descriptor(grid,pose,base['camera'],pts)
            w,b,_=self.params[f'{prefix}:{i}'];kernel=x.ravel()@w+b
            x-=x.mean(0)
            modes=[];spread=[];skew=[];axes=[]
            for a,guess in [('equal',eq),('original',ori)]:
                h=heads[a][i]
                assert np.array_equal(pts,h['points'])and np.array_equal(prior,h['prior'])
                words=h['dino'];z=softmax(x@(np.array(words['weights'])/words['scale'])+np.log(prior))
                mu=z@xy
                modes.append(xy[np.argmax(z)])
                delta=xy-mu;rad=np.sum(delta**2,1)
                var=z@rad;assert var>0
                spread.append(var)
                skew.append((z*rad)@delta/var)
                axes.append((z[:,None]*delta).T@delta/var)
                self.worst=max(self.worst,float(np.max(np.abs(mu-guess[i,:2]*1000))))
                assert self.worst<1.e-6,(prefix,self.worst)
            # All vectors are in mm. Columns 4 and 6 transform oppositely or stay invariant under a head swap.
            d=(ori[i,:2]-eq[i,:2])*1000
            toward=prior@xy-mid[i]
            feat[i]=np.column_stack([kernel-mid[i],toward,np.mean(modes,0)-mid[i],np.mean(skew,0),d,np.mean(axes,0)@toward,d*np.log(spread[0]/spread[1])])
        return feat
    def inputs(self,mode):
        data=read(mode+'_obs.json.gz')
        with zipfile.ZipFile(D/(mode+'_grid.zip'))as z:
            cache={}
            for row in data:
                h=(row['t'],row['f'],row['e'])
                if h not in cache:
                    g,v,key=unfold(z.read('e'+str(row['e'])+'.npz'))
                    assert row['image']==key and h[2]not in self.h['folds'][str(h[0])][h[1]]['location']
                    cache[h]=self.image(h[0],h[1],g,v,np.array(row['equal']),np.array(row['orig']))
                row['feat']=cache[h]
        return data
def learn(items,labels,optic,with_kernel=True):
    values=[];targets=[];wt=[];seen=set();pop={}
    for r in items:
        t=r['t'];e=r['e']
        if (t,e)in seen:continue
        seen.add((t,e));pop[t]=pop.get(t,0)+1
    seen.clear()
    for r in items:
        t=r['t'];e=r['e']
        if (t,e)in seen:continue
        seen.add((t,e));groups=optic.group(t)
        mid=(np.array(r['equal'])+r['orig'])[:,:2]*500
        truth=np.array(labels[str(r['id'])]['truth'])[:,:2]*1000
        for p in groups:
            for i in p:
                x=np.clip(r['feat'][i]/5,-4,4)
                if not with_kernel:x[:,0]=0
                values.append(x);targets.append(truth[i]-mid[i]);wt+=[1./len(pop)/pop[t]/len(groups)/len(p)]*2
    x,y,w=np.vstack(values),np.concatenate(targets),np.array(wt)
    assert abs(w.sum()*.5-1)<1e-12
    c=np.linalg.solve(x.T@(w[:,None]*x)+.05*np.eye(x.shape[1]),x.T@(w*y))
    assert abs(x.T@(w*(x@c-y))+.05*c).max()<1e-9
    return c


import csv,json,sys
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from research_week_20261204.scene_retrieval_alignment.heldout_rank import initial_hands
from research_week_20261204.scene_visual.validate import load,RangeFile,read,sha
from research_week_20261204.scene_registered_demo.run import displacement

HERE=Path(__file__).resolve().parent
W=HERE.parent

def path_repr(p,grip):
    xyz=p[:,:3];orient=Rotation.from_rotvec(p[:,3:6]);closed=np.asarray(grip)>0
    differences=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    differences+=.08*(orient[1:]*orient[:-1].inv()).magnitude()+.04*(closed[1:]!=closed[:-1])
    dist=np.r_[0.,np.cumsum(differences)]
    keep=np.r_[True,np.diff(dist)>0];dist=dist[keep];xyz=xyz[keep];orient=orient[keep];closed=closed[keep]
    ticks=np.linspace(0.,dist[-1],64)
    coord=np.stack([np.interp(ticks,dist,col) for col in xyz.T],axis=-1)
    near=np.abs(dist[:,None]-ticks).argmin(0)
    return coord,Slerp(dist,orient)(ticks),closed[near]

def action_dist(a,b):
    return float(np.mean(np.square(a[0]-b[0]).sum(1)+(.08*(a[1]*b[1].inv()).magnitude())**2+(.04**2)*(a[2]!=b[2])))

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir()
    s,train=load(t);by={b['e']:b for b in train}
    spec=read(W.parent/'v318_original_grasp_events/plan.json')['tasks'][str(t)]
    gold=W/'scene_factor_audit/CPU_7558484'/f'task_{t}'/'audit.jsonl'
    new=W/'scene_retrieval_alignment/CPU_7559010'/f'task_{t}'/'audit.jsonl'
    ag=[r for r in map(json.loads,gold.read_text().splitlines()) if r['arm'] in ('visual_visual','true_visual')]
    an=[r for r in map(json.loads,new.read_text().splitlines())]
    initial={r['episode']:r['initial'] for r in ag};hands=initial_hands(spec,s,{k:v[3] for k,v in initial.items()},dest)
    observed={}
    for v in ag+an:
        e,i=v['episode'],v['source'];assert v['initial']==initial[e]
        tup=(v['commands'],v['executed'],v['success'])
        assert observed.setdefault((e,i),tup)==tup
    visual=W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(visual)==read(visual.parent/'verified.json')['assets'][str(visual)]
    pred=read(visual);gt=W/'scene_visual/bank_7557976'/f'task_{t}'/'validation_labels.json';assert sha(gt)==s['labels'];truth=read(gt)
    scores=[]
    with RangeFile(spec['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as db:
        for ref in spec['records']:
            e=ref['episode']
            if e not in hands:continue
            assert ref['split']=='validation'
            raw=db['data'][ref['raw_demo']];cmd=raw['actions'][1:];pose=raw['obs/ee_states'][:len(cmd)]
            expert=path_repr(pose,cmd[:,6]);hand=hands[e]
            for (episode,i),(h,k,ok) in observed.items():
                if episode!=e:continue
                b=by[i];p=b['pose'].copy()
                moving=displacement(p[:,:3],np.vstack([p[0,:3],b['points']]),np.vstack([hand[:3],pred[str(e)]['dino']]))
                d=np.asarray(truth[str(e)])-hand[:3]-(b['points']-p[0,:3])
                rot=(Rotation.from_rotvec(hand[3:6])*Rotation.from_rotvec(p[0,3:6]).inv()).magnitude()
                geo=np.square(d).sum(1).mean()+(.1*rot)**2
                p[:,:3]+=moving
                scores.append(dict(task=t,e=e,donor=i,success=ok,steps=k,commands=h,geometry_dist=geo,
                    action_dist=action_dist(expert,path_repr(p,b['cmd'][:,6]))))
    with (dest/'donors.csv').open('x') as f:
        wr=csv.DictWriter(f,fieldnames=list(scores[0]));wr.writeheader();wr.writerows(scores)

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))

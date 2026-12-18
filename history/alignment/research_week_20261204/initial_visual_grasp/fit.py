import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from research_week_20261204.local_grasp_likelihood.run import (Extractor,CurrentObservation,OFFSETS,MODALITIES,fit,target_density,predict,descriptors,
    live_allocation,read,sha)
from v150_clean_demo_physics.range_h5 import RangeFile

HERE=Path(__file__).resolve().parent
W=HERE.parent
SRC=W/'initial_object_approach/CPU_7556508'

@torch.no_grad()
def main():
    allocation=live_allocation();assert read(SRC/'verified.json')['eligible']
    out=HERE/('GPU_'+allocation['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plans=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    names={r['task_index']:r['instruction'] for r in read(W.parents[1]/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    geom=read(W.parent/'v142_projected_grasp/completed.json')['camera_calibration']
    coeff={};predictions={};counts={};n=0;nv=0;total_bytes=0
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt')
        for t in range(10):
            ds=plans[str(t)];bank=SRC/f'task_{t}'/'library.npz'
            assert sha(bank)==read(bank.parent/'verified.json')['bank']
            with np.load(bank,allow_pickle=False) as a:
                targets={int(k.split('_')[0][1:]):a[k] for k in a.files if k.endswith('_point')}
            ids=sorted(targets);xyz=np.array([targets[e] for e in ids]);points=np.median(xyz,axis=0)+OFFSETS
            q=target_density(points,xyz);prior=q.mean(axis=0)
            obs={};train=set()
            with RangeFile(ds['url'],byte_limit=256*1024**2) as ranges,h5py.File(ranges,'r') as h:
                for s in ds['samples']:
                    e=s['episode'];g=h['data'][s['raw_demo']]
                    imgs=[np.ascontiguousarray(g['obs/'+k][0][::-1,::-1]) for k in ('agentview_rgb','eye_in_hand_rgb')]
                    pose=np.r_[g['obs/ee_states'][0],g['obs/gripper_states'][0]].astype(np.float32)
                    assert all(im.shape==(128,128,3) for im in imgs) and np.isfinite(pose).all()
                    grids,_=ext.grids(CurrentObservation(*imgs,pose,names[t]),7,False)
                    xx,_=descriptors(grids,pose,geom[names[t]]['geometry'],points)
                    assert e not in obs;obs[e]=xx
                    if s['split']=='train':train.add(e)
                    else:assert s['split']=='validation'
                total_bytes+=ranges.downloaded
            assert train==set(ids)
            params=dict(points=points.tolist(),prior=prior.tolist(),arithmetic_mean=xyz.mean(0).tolist())
            for m in MODALITIES:
                x=np.array([obs[e][m] for e in ids])
                params[m]=fit(x,q,prior)
                params[m+'_shuffled']=fit(x,np.roll(q,1,axis=0),prior)
            coeff[str(t)]=params
            for e in sorted(set(obs)-train):
                assert str(e) not in predictions
                preds={k:(predict(obs[e][k.split('_')[0]],prior,params[k])@points).tolist() for k in ('dino','memory','dino_shuffled')}
                predictions[str(e)]=dict(task=t,**preds)
            n+=len(train);nv+=len(obs)-len(train);counts[t]=dict(train=len(train),validation=len(obs)-len(train))
            print('trained clean task',t,counts[t],flush=True)
        ext.verify()
    assert (n,nv)==(308,70)
    for name,value in [('coefficients.json',coeff),('validation_predictions.json',predictions)]:
        (out/name).write_text(json.dumps(value))
    (out/'verified.json').write_text(json.dumps(dict(train=n,val=nv,counts=counts,source_bytes=total_bytes,point=ext.point['fingerprint'],
                    coefficients=sha(out/'coefficients.json'),predictions=sha(out/'validation_predictions.json'),lock=sha(HERE/'protocol.md'),code=sha(__file__))))
if __name__=='__main__':main()

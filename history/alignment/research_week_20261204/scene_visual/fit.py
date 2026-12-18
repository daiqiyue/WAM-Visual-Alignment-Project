import json
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import torch
from research_week_20261204.initial_visual_grasp.fit import W,Extractor,CurrentObservation,live_allocation,read,sha,RangeFile
from research_week_20261204.local_grasp_likelihood.run import teacher_grid
from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS,fit,target_density
from .vision import features,estimate
HERE=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    job=live_allocation();out=HERE/('GPU_'+job['JobId']);out.mkdir()
    banks,=HERE.glob('bank_*/verified.json');assert read(banks)['train']==308
    plans=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    cal=read(W.parent/'v142_projected_grasp/completed.json')['camera_calibration']
    tasks={r['task_index']:r['instruction'] for r in read(W.parents[1]/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    models={};estimates={};scored=[]
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt')
        for t in range(10):
            d=banks.parent/f'task_{t}';receipt=read(d/'verified.json');bank=d/'library.npz';assert sha(bank)==receipt['bank']
            ids=sorted(receipt['train_ids']);val=sorted(receipt['val_ids']);assert not set(ids)&set(val)
            with np.load(bank) as archive:
                xyz=np.stack([archive[f'e{e}_points'] for e in ids])
            ds=plans[str(t)];grids={};poses={};cameras=cal[tasks[t]]['geometry']
            with RangeFile(ds['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as db:
                for s in ds['samples']:
                    e=s['episode'];assert (e in ids and s['split']=='train') or (e in val and s['split']=='validation')
                    g=db['data'][s['raw_demo']];imgs=[np.ascontiguousarray(g['obs/'+k][0][::-1,::-1]) for k in ('agentview_rgb','eye_in_hand_rgb')]
                    pose=np.r_[g['obs/ee_states'][0],g['obs/gripper_states'][0]].astype(np.float32)
                    obs=CurrentObservation(*imgs,pose,tasks[t])
                    grids[e]=(teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
                    poses[e]=pose
            assert set(grids)==set(ids+val)
            model=[]
            for j,name in enumerate(receipt['names']):
                y=xyz[:,j];mean=y.mean(0);is_fixed=bool(np.max(np.linalg.norm(y-mean,axis=1))<.0001)
                item=dict(name=name,fixed=is_fixed,mean=mean.tolist())
                if not is_fixed:
                    points=np.median(y,axis=0)+OFFSETS;q=target_density(points,y);prior=q.mean(0)
                    x=np.stack([features(grids[e],poses[e],cameras,points) for e in ids])
                    item.update(points=points.tolist(),prior=prior.tolist(),dino=fit(x,q,prior),shuffled=fit(x,np.roll(q,1,axis=0),prior))
                model.append(item)
            models[str(t)]=model
            for e in val:
                estimates[str(e)]={a:estimate(grids[e],poses[e],cameras,model,a).tolist() for a in ('dino','shuffled','mean')}
                estimates[str(e)]['task']=t
            # Read held-out coordinates only after all estimates for this task are fixed.
            labels=d/'validation_labels.json';assert sha(labels)==receipt['labels']
            for e,y in read(labels).items():
                for a in ('dino','shuffled','mean'):
                    err=np.linalg.norm(np.array(estimates[e][a])-y,axis=1)*100
                    scored.extend(dict(task=t,episode=e,name=key,error_cm=float(v),arm=a,fixed=item['fixed']) for key,v,item in zip(receipt['names'],err,model))
            print('fit',t,len(model),len(ids),len(val),flush=True)
        ext.verify()
    assert len(estimates)==70
    for filename,obj in [('models.json',models),('validation_predictions.json',estimates),('errors.json',scored)]:
        (out/filename).write_text(json.dumps(obj))
    (out/'verified.json').write_text(json.dumps(dict(train=308,val=70,source=sha(banks),code=sha(__file__),
           assets={str(f):sha(f) for f in out.glob('*.json')},protocol=sha(HERE/'protocol.md'))))
if __name__=='__main__':main()

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import torch
from research_week_20261204.scene_visual.fit import (HERE as V,W,Extractor,CurrentObservation,live_allocation,read,sha,
    RangeFile,teacher_grid,OFFSETS,fit,target_density,features)
from research_week_20261204.scene_visual.validate import load
from .rank import posterior,example,train_rank,adjust

HERE=Path(__file__).resolve().parent


def fold_model(xyz, ids, grids, poses, cameras):
    model=[]
    for y in xyz.transpose(1,0,2):
        center=y.mean(0)
        item=dict(mean=center,fixed=bool(np.linalg.norm(y-center,axis=1).max()<.0001))
        if not item['fixed']:
            pts=np.median(y,axis=0)+OFFSETS
            q=target_density(pts,y)
            prior=q.mean(0)
            design=np.stack([features(grids[e],poses[e],cameras,pts) for e in ids])
            item.update(points=pts,prior=prior,dino=fit(design,q,prior))
        model.append(item)
    return model


@torch.no_grad()
def main():
    alloc=live_allocation()
    out=HERE/('GPU_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plans=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    cal=read(W.parent/'v142_projected_grasp/completed.json')['camera_calibration']
    names={r['task_index']:r['instruction'] for r in read(W.parents[1]/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    path=V/'GPU_7557977';receipt=read(path/'verified.json')
    for name in ['models.json','validation_predictions.json']:
        assert sha(path/name)==receipt['assets'][str(path/name)]
    locked=read(path/'models.json');original=read(path/'validation_predictions.json')
    examples={'rank':[],'shuffled':[]};validation={};folds={}
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt')
        for t in range(10):
            s,train=load(t);by={b['e']:b for b in train}
            ids=sorted(by);val=sorted(s['val_ids']);assert not set(ids)&set(val)
            grids={};poses={};spec=plans[str(t)];cameras=cal[names[t]]['geometry']
            with RangeFile(spec['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as db:
                for row in spec['samples']:
                    e=row['episode']
                    assert (e in by and row['split']=='train') or (e in val and row['split']=='validation')
                    g=db['data'][row['raw_demo']]
                    imgs=[np.ascontiguousarray(g['obs/'+k][0][::-1,::-1]) for k in ('agentview_rgb','eye_in_hand_rgb')]
                    pose=np.r_[g['obs/ee_states'][0],g['obs/gripper_states'][0]].astype(np.float32)
                    obs=CurrentObservation(*imgs,pose,names[t]);poses[e]=pose
                    grids[e]=(teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
            assert set(grids)==set(ids+val)
            for j in range(4):
                queries=ids[j::4];others=[e for e in ids if e not in queries]
                local=fold_model(np.stack([by[e]['points'] for e in others]),others,grids,poses,cameras)
                for e in queries:
                    p,x=posterior(grids[e],poses[e],cameras,local)
                    candidates=[b for b in train if b['e']!=e]
                    for arm,target in [('rank',e),('shuffled',ids[ids.index(e)-1])]:
                        examples[arm].append(example(p,x,by[target]['points'],by[e]['pose'][0],candidates))
                    assert str(e) not in folds
                    folds[str(e)]=dict(task=t,fold=j)
            for e in val:
                p,x=posterior(grids[e],poses[e],cameras,locked[str(t)])
                base=np.asarray(original[str(e)]['dino']);np.testing.assert_allclose(base,p,rtol=0,atol=2e-6)
                validation[str(e)]=(base,x)
            print('cross-fitted task',t,len(ids),len(val),flush=True)
        ext.verify()
    assert len(folds)==308 and len(validation)==70 and not folds.keys() & validation.keys()
    models={a:train_rank(v) for a,v in examples.items()}
    (out/'rank_parameters.json').write_text(json.dumps(models,indent=2))
    preds={e:{a:adjust(p,x,v['params']).tolist() for a,v in models.items()} for e,(p,x) in validation.items()}
    (out/'validation_rank_points.json').write_text(json.dumps(preds))
    (out/'folds.json').write_text(json.dumps(folds))
    (out/'verified.json').write_text(json.dumps(dict(train=308,validation=70,assets={str(p):sha(p) for p in out.glob('*.json')},
        protocol=sha(HERE/'protocol.md'),rank_source=sha(HERE/'rank.py'),fit_source=sha(__file__)),indent=2))
    print(models,flush=True)
if __name__=='__main__':main()

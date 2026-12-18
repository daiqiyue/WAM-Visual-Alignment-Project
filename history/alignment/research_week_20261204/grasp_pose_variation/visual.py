"""Train a circular orientation readout on frozen DINOv2 local patches."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.scene_visual.validate import RangeFile, load
from research_week_20261204.scene_visual.export import HERE as VISUAL
from research_week_20261204.grasp_aware_retrieval.selection import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent
ROOT = W.parents[1]
SAMPLE_XY = np.array([(i*.025,j*.025,0) for i in (-1,0,1) for j in (-1,0,1)])
CAMERAS = ('agentview_rgb','eye_in_hand_rgb')


def phase(quaternions, axis):
    axes = Rotation.from_quat(quaternions).as_matrix()[:,:,axis]
    return np.arctan2(axes[:,1],axes[:,0])


def fit(descriptors, target):
    mu = descriptors.mean(0)
    scale = np.maximum(descriptors.std(0),.01)
    x = (descriptors-mu)/scale / np.sqrt(descriptors.shape[1])
    mean = target.mean(0)
    coef = x.T@np.linalg.solve(x@x.T+np.eye(len(x))*.2,target-mean)
    return dict(average=mean.tolist(),center=mu.tolist(),scale=scale.tolist(),weights=coef.tolist())


def predict(model, x):
    z = (x-model['center'])/model['scale'] / np.sqrt(x.shape[-1])
    phase_vec = z@np.asarray(model['weights'])+model['average']
    return np.arctan2(phase_vec[:,1],phase_vec[:,0])


def run(bank):
    gpu = setup()
    info = read(bank/'verified.json')
    out=HERE/f"GPU_{gpu['JobId']}"
    out.mkdir()
    assert info['supported_roles']>0
    state_path=VISUAL/'GPU_7557977/validation_predictions.json'
    assert sha(state_path)==read(state_path.parent/'verified.json')['assets'][str(state_path)]
    centers=read(state_path)
    spec=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    all_cal=read(W.parent/'v142_projected_grasp/completed.json')['camera_calibration']
    tasks={r['task_index']:r['instruction'] for r in read(ROOT/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    vision=Vision()
    models,predictions={},{}
    for t in range(10):
        roles = {k.split('/',1)[1]:s for k,s in info['roles'].items()
                 if int(k.split('/',1)[0])==t and s['supported']}
        if not roles:
            continue
        p=bank/f'task_{t}/labels.json'
        assert sha(p)==info['source_sha256'][str(p.relative_to(ROOT))]
        labels={r['episode']:r for r in read(p)}
        split,library=load(t)
        train=sorted(split['train_ids'])
        val=sorted(split['val_ids'])
        source={b['e']:b['points'] for b in library}
        geometry=all_cal[tasks[t]]['geometry']
        x={n:{} for n in roles}
        with RangeFile(spec[str(t)]['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for r in spec[str(t)]['samples']:
                e=r['episode']
                assert labels[e]['split']==r['split']
                g=db['data'][r['raw_demo']]
                imgs=[np.ascontiguousarray(g[f'obs/{c}'][0][::-1,::-1]) for c in CAMERAS]
                grid=vision.grid(imgs)
                pose=np.r_[g['obs/ee_states'][0],g['obs/gripper_states'][0]].astype(np.float32)
                xyz=source[e] if e in source else np.asarray(centers[str(e)]['dino'])
                for name in roles:
                    pts=xyz[split['names'].index(name)]+SAMPLE_XY
                    x[name][e]=features(grid,pose,geometry,pts).ravel()
        for n,m in roles.items():
            c=m['axis']
            theta=phase([labels[e]['pose_xyzw'][n] for e in train],c)
            unit=np.c_[np.cos(theta),np.sin(theta)]
            d=np.array([x[n][e] for e in train])
            target=np.array([x[n][e] for e in val])
            raw=fit(d,unit)
            shuffled=fit(d,np.roll(unit,1,axis=0))
            key=f'{t}/{n}'
            models[key]=dict(axis=c,matched=raw,shuffled=shuffled,mean=m['train_mean'])
            predictions[key]=dict(
                episodes=val,matched=predict(raw,target).tolist(),
                shuffled=predict(shuffled,target).tolist(),mean=[m['train_mean']]*len(val))
        print('orientation readout fit',t,len(train),len(val),sorted(roles),flush=True)
    assert len(predictions)==info['supported_roles']
    for name,data in [('models.json',models),('validation_predictions.json',predictions)]:
        (out/name).write_text(json.dumps(data))

    rows={}
    for role,p in predictions.items():
        task,n=role.split('/',1)
        label=read(bank/f'task_{task}/labels.json')
        refs={r['episode']:r['pose_xyzw'][n] for r in label if r['split']=='validation'}
        y=phase([refs[e] for e in p['episodes']],models[role]['axis'])
        rows[role]={a:np.abs(np.rad2deg(np.angle(np.exp(1j*(np.asarray(p[a])-y))))).tolist()
                    for a in ('matched','shuffled','mean')}
    average={a:float(np.mean([err for v in rows.values() for err in v[a]])) for a in ('matched','shuffled','mean')}
    rec=dict(job=gpu['JobId'],roles=len(rows),validation_angles=sum(len(v['matched']) for v in rows.values()),
             angle_mae_degrees=average,errors=rows,
             sources={str(p):sha(p) for p in out.glob('*.json')},protocol=sha(HERE/'protocol.md'),
             eligible_to_investigate_control=average['matched']<min(average['mean'],average['shuffled']))
    (out/'verified.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(average,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))

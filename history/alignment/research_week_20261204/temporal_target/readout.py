"""Learn clean position logits in the same world coordinates at two times."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import sys

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from v33.common import sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup
from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS, target_density

HERE=Path(__file__).resolve().parent
W=HERE.parent
CAMS=('agentview_rgb','eye_in_hand_rgb')
MODE=('initial','pregrasp','fusion','aligned')


def train_params(first, second, labels, prior, mode):
    first=first-first.mean(axis=1,keepdims=True)
    second=second-second.mean(axis=1,keepdims=True)
    mixture={'initial':first,'pregrasp':second,'fusion':.5*(first+second),'aligned':.5*(first+second)}[mode]
    scale=np.maximum(np.sqrt(np.mean(mixture**2,axis=(0,1))),1e-5)
    data=mixture/scale
    difference=((first-second)/scale).reshape(-1,data.shape[-1])
    alignment=(difference.T@difference)/len(difference) if mode=='aligned' else np.zeros((data.shape[-1],)*2)
    regularization=.03*np.eye(data.shape[-1])+.05*alignment
    log_prior=np.log(prior)

    def objective(w):
        logit=data@w+log_prior
        residual=(softmax(logit,axis=1)-labels)/len(labels)
        loss=(logsumexp(logit,axis=1)-(logit*labels).sum(1)).mean()+.5*(w@regularization@w)
        grad=np.einsum('nc,ncd->d',residual,data)+regularization@w
        return loss,grad
    r=minimize(objective,np.zeros(data.shape[-1]),jac=True,method='L-BFGS-B',
               options={'ftol':1e-12,'gtol':1e-8,'maxiter':400})
    assert r.success and float(np.abs(r.jac).max())<3e-5,r.message
    return dict(weights=r.x.tolist(),scale=scale.tolist(),iterations=int(r.nit),loss=float(r.fun))


def probability(first,second,prior,params,mode):
    values={'initial':first,'pregrasp':second,'fusion':.5*(first+second),'aligned':.5*(first+second)}[mode]
    centered=values-values.mean(axis=0,keepdims=True)
    return softmax(np.log(prior)+(centered/params['scale'])@params['weights'])


def collect(out, vision, bank):
    poses=load_calibration()
    records=labels.checked()['tasks']
    proof=read(bank/'verified.json')
    previous=W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(previous)==read(previous.parent/'verified.json')['assets'][str(previous)]
    original=read(previous)
    examples=[]
    hashes={}
    groups={}
    evidence={}
    for t in range(10):
        split,library=load(t)
        train=set(split['train_ids'])
        validate=set(split['val_ids'])
        assert not train & validate
        sources=(bank/f'task_{t}/registered.json').resolve()
        assert sha(sources)==proof['assets'][str(sources)]
        evidence[str(sources)]=sha(sources)
        regs={r['episode']:r for r in records[str(t)]['records']}
        events={}
        for row in read(sources)['rows']:
            eid=row['episode']
            assert row['split']==('train' if eid in train else 'validation')==regs[eid]['split']
            assert eid not in events and 0<=row['frame']<row['contact']
            events[eid]=row
        assert set(events)==train|validate
        role_names=sorted({x['role'] for x in events.values()})
        for role in role_names:
            y=np.asarray([d['points'][split['names'].index(role)] for d in library])
            assert len(y)==len(train)
            cloud=np.median(y,axis=0)+OFFSETS
            groups[t,role]=dict(points=cloud,prior=target_density(cloud,y).mean(0),
                                train_episodes=len(y))
        with RangeFile(records[str(t)]['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for eid,event in sorted(events.items()):
                demo=db['data'][regs[eid]['raw_demo']]
                role=event['role']
                geometry=groups[t,role]
                a=[]
                for f in (0,event['frame']):
                    rgb=[np.ascontiguousarray(demo[f'obs/{cam}'][f][::-1,::-1]) for cam in CAMS]
                    assert all(img.shape==(128,128,3) and img.dtype==np.uint8 for img in rgb)
                    pos=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]]
                    vec=features(vision.grid(rgb),pos,poses[t],geometry['points'])
                    assert np.isfinite(vec).all()
                    a.append(vec)
                    hashes[f'{eid}/{f}']=sha256(np.asarray(rgb).tobytes()+pos.tobytes()).hexdigest()
                y=np.asarray(event['target_xyz'])
                cached=np.asarray(original[str(eid)]['dino'][split['names'].index(role)]) if eid in validate else None
                examples.append(dict(task=t,group=role,episode=eid,frames=[0,event['frame']],train=eid in train,
                                     xyz=y,prior=geometry['prior'],points=geometry['points'],scores=a,cached=cached))
        print(t,len(train),len(validate),len(examples),flush=True)
    assert sum(r['train'] for r in examples)==308 and len(examples)==378
    assert len({r['episode'] for r in examples})==378
    write(out/'raw_frame_fingerprints.json',dict(frames=hashes,source_shards=evidence))
    return examples,groups


def main(bank):
    import os
    gate=W/'pregrasp_alignment/target_only_7575880/verified.json'
    assert read(gate)['eligible']['oracle'] and not read(gate)['eligible']['visual']
    alloc=setup()
    out=HERE/f"readout_{alloc['JobId']}"
    out.mkdir()
    vision=Vision()
    examples,groups=collect(out,vision,bank)
    assert not any(p.requires_grad for p in vision.model.parameters())
    training=[r for r in examples if r['train']]
    validation=[r for r in examples if not r['train']]
    p=np.stack([r['prior'] for r in training])
    q=np.concatenate([target_density(r['points'],r['xyz'][None]) for r in training])
    a,b=np.moveaxis(np.asarray([r['scores'] for r in training]),1,0)
    model={key:train_params(a,b,q,p,key) for key in MODE}
    serialized={f'{t}/{r}':dict(points=x['points'].tolist(),prior=x['prior'].tolist(),
                                train_episodes=x['train_episodes']) for (t,r),x in groups.items()}
    write(out/'weights.json',dict(modes=model,groups=serialized,alignment_weight=.05))
    paired=[]
    coordinates=[]
    for r in validation:
        a,b=r['scores']
        prior=r['prior']
        predictions={m:probability(a,b,prior,model[m],m)@r['points'] for m in MODE}
        predictions.update(prior=prior@r['points'],scene_cached=r['cached'])
        errors={m:100*float(np.linalg.norm(x-r['xyz'])) for m,x in predictions.items()}
        paired.append(dict(task=r['task'],episode=r['episode'],target=r['group'],within_grid=bool(
            np.all(np.abs(r['xyz'][:2]-r['points'][40,:2])<=.04000001)),**errors))
        coordinates.append(dict(task=r['task'],episode=r['episode'],target=r['group'],frame=r['frames'][1],
                                xyz=r['xyz'].tolist(),predictions={m:x.tolist() for m,x in predictions.items()}))
    assert len(paired)==70
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(paired[0]))
        w.writeheader()
        w.writerows(paired)
    averages={m:float(np.mean([r[m] for r in paired])) for m in (*MODE,'prior','scene_cached')}
    wins=sum(r['aligned']<r['scene_cached'] for r in paired)
    write(out/'validation_coordinates.json',coordinates)
    approve=averages['aligned']+.05<=averages['scene_cached'] and wins>35 and averages['aligned']<min(
            averages[m] for m in ('initial','pregrasp','fusion'))
    result=dict(job=os.environ['SLURM_JOB_ID'],train=len(training),validation=len(validation),
                averages_cm=averages,alignment_wins_over_cached=wins,eligible=approve,
                new_policy_rollouts=0,plus_inputs=0,gated_by=sha(gate),cases=sha(out/'cases.csv'),
                weights=sha(out/'weights.json'),rgb_proof=sha(out/'raw_frame_fingerprints.json'),
                validation_coordinates=sha(out/'validation_coordinates.json'),
                registered_source=sha(bank/'verified.json'),protocol=sha(HERE/'protocol.md'),
                code=sha(__file__))
    write(out/'verified.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))

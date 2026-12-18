"""Fit a phase-zero, calibrated plate-rim likelihood on original clean RGB."""

from pathlib import Path
import csv
import hashlib
import os

import h5py
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import softmax

from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from research_week_20261204.local_grasp_likelihood.geometry import fit, predict, project

HERE = Path(__file__).resolve().parent
W = HERE.parent
TASKS = (0,1)
CAMERA_SOURCE = ROOT/'alignment/v142_projected_grasp/completed.json'
MESH = ROOT/'phase1/vendor/LIBERO/libero/libero/assets/stable_scanned_objects/plate/model.obj'
ANGLES = np.arange(24)*2*np.pi/24
RING = np.column_stack([np.cos(ANGLES),np.sin(ANGLES),np.zeros(len(ANGLES))])
OFFSETS = np.array([(x*.005,y*.005,0.) for y in range(-12,13) for x in range(-12,13)])


def mesh_dimensions():
    with MESH.open() as f:
        vertex = .5*np.array([[float(c) for c in line.split()[1:4]] for line in f if line.startswith('v ')])
    distance = np.linalg.norm(vertex[:,:2],axis=1)
    rim = distance>=np.quantile(distance,.9)
    return float(np.median(distance[rim])), float(np.median(vertex[rim,2]))


def rim_features(image,pose,calibration,points,radius,height):
    """Contrast across projected surface normals, with angular consensus."""
    pixels = np.asarray(image)
    assert pixels.ndim==3 and pixels.dtype==np.uint8 and pixels.shape[-1]==3
    gray = pixels@np.array([.2126,.7152,.0722])/255.
    points = points[:,None,:]+np.array([0.,0.,height])
    result = []
    for fraction in (.88,1.,1.08):
        contrasts = []
        visible = []
        for offset in (-.006,.006):
            ring = points+(radius*fraction+offset)*RING[None]
            uv,good = project(ring.reshape(-1,3),pose,calibration,'external')
            uv = np.clip(uv,0,1)
            sample = map_coordinates(gray,(uv[:,1]*gray.shape[0]-.5,uv[:,0]*gray.shape[1]-.5),
                                     order=1,mode='nearest')
            contrasts.append(sample.reshape(len(points),-1))
            visible.append(good.reshape(len(points),-1))
        inner,outer = contrasts
        valid = visible[0]&visible[1]
        signed = (inner-outer)/(.12+np.maximum(inner,outer))*valid
        result.extend([signed.mean(1),np.abs(signed).mean(1),np.median(signed,axis=1),
                       np.sort(signed,axis=1)[:,4:20].mean(1),(signed>.08).mean(1)])
    return np.column_stack(result)


def target_density(points,labels):
    return softmax(-.5*np.square((points[None,:,:2]-labels[:,None,:2])/.006).sum(2),axis=1)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'early_receiver_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    radius,height = mesh_dimensions()
    assert .067<radius<.070 and .010<height<.017
    source = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(source)==read(source.parent/'verified.json')['assets'][str(source)]
    old = read(source)
    raw_cal = read(CAMERA_SOURCE)['camera_calibration']
    data_split = ROOT/'dataset_split_v3.json'
    instructions = {r['task_index']:r['instruction'] for r in read(data_split)['episodes'] if r['split']=='train'}
    specs = labels.checked()['tasks']
    train,validation,groups,hashes = [],[],{},{}
    evidence = {str(f):sha(f) for f in (source,CAMERA_SOURCE,MESH,data_split,Path(__file__),HERE/'early_receiver_protocol.md')}
    for t in TASKS:
        split,donor_bank = load(t)
        quiet = sorted(split['train_ids'])
        held = sorted(split['val_ids'])
        assert not set(quiet)&set(held)
        by_donor = {x['e']:x for x in donor_bank}
        folder = W/'scene_visual/bank_7557976'/f'task_{t}'
        lock = read(folder/'verified.json')
        truth = folder/'validation_labels.json'
        assert sha(truth)==lock['labels']
        evidence[str(truth)] = lock['labels']
        evidence[str(folder/'library.npz')] = lock['bank']
        names = lock['names']
        plate_indices = [i for i,s in enumerate(names) if s.startswith('plate_')]
        for i in plate_indices:
            y = np.stack([by_donor[e]['points'][i] for e in quiet])
            xyz = np.median(y,axis=0)+OFFSETS
            groups[t,names[i]] = (xyz,target_density(xyz,y).mean(0))
        spec = specs[str(t)]
        records = {r['episode']:r for r in spec['records']}
        cal = raw_cal[instructions[t]]['geometry']
        val_xyz = read(truth)
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as bank:
            for split_name,ids in (('train',quiet),('validation',held)):
                for e in ids:
                    ref = records[e]
                    assert ref['split']==split_name
                    g = bank['data'][ref['raw_demo']]
                    rgb = np.ascontiguousarray(g['obs/agentview_rgb'][0][::-1,::-1])
                    pose = np.r_[g['obs/ee_states'][0],g['obs/gripper_states'][0]]
                    hashes[f'{t}/{e}'] = dict(split=split_name,sha256=hashlib.sha256(rgb.tobytes()+pose.tobytes()).hexdigest())
                    for i in plate_indices:
                        key = (t,names[i])
                        xyz,prior = groups[key]
                        feature = rim_features(rgb,pose,cal,xyz,radius,height)
                        y = by_donor[e]['points'][i] if split_name=='train' else val_xyz[str(e)][i]
                        row = dict(episode=e,task=t,receiver=names[i],xyz=xyz,prior=prior,features=feature,
                                   actual=np.asarray(y),scene=np.array(old[str(e)]['dino'][i]) if split_name=='validation' else None)
                        (train if split_name=='train' else validation).append(row)
        print(t,len(quiet),len(held),len(plate_indices),flush=True)
    x = np.stack([r['features'] for r in train])
    y = np.concatenate([target_density(r['xyz'],r['actual'][None]) for r in train])
    p = np.stack([r['prior'] for r in train])
    trained = fit(x,y,p)
    model = out/'model.json'
    write(model,dict(coeff=trained,radius=radius,height=height,groups={f'{t}/{r}':dict(xyz=x.tolist(),prior=p.tolist())
                                                                    for (t,r),(x,p) in groups.items()}))
    csv_file = out/'validation.csv'
    predicted = {}
    summary = []
    for r in validation:
        xyz = r['xyz']
        posterior = predict(r['features'],r['prior'],trained)
        candidates = dict(prior=r['prior']@xyz,scene=r['scene'],projected=posterior@xyz)
        error = {k:float(100*np.linalg.norm(v-r['actual'])) for k,v in candidates.items()}
        row = dict(task=r['task'],episode=r['episode'],receiver=r['receiver'],**error)
        summary.append(row)
        predicted.setdefault(str(r['episode']),{})[r['receiver']] = candidates['projected'].tolist()
    with csv_file.open('w',newline='') as f:
        csv_writer = csv.DictWriter(f,list(summary[0]))
        csv_writer.writeheader()
        csv_writer.writerows(summary)
    write(out/'predictions.json',predicted)
    write(out/'frame_hashes.json',hashes)
    primary = [r for r in summary if r['receiver']=='plate_1']
    metrics = {k:float(np.mean([r[k] for r in primary])) for k in ('prior','scene','projected')}
    wins = sum(r['projected']<r['scene'] for r in primary)
    assert len(primary)==len({r['episode'] for r in primary})==14
    eligible = metrics['projected']+.15<=metrics['scene'] and wins>=8
    write(out/'verified.json',dict(eligible=eligible,means_cm=metrics,projected_wins=wins,plate_1=len(primary),
           train_episodes=len({r['episode'] for r in train}),train_position_labels=len(train),
           validation_position_labels=len(summary),plus_inputs=0,new_policy_rollouts=0,
           evidence={**evidence,**{str(f):sha(f) for f in out.glob('*.*')}}))
    print(metrics,wins,eligible,flush=True)


if __name__=='__main__':
    main()

"""Fit clean, late destination localization with a matched boundary control."""

from collections import defaultdict
from pathlib import Path
import csv
import sys

import h5py
import numpy as np
from scipy.ndimage import map_coordinates

from v33.common import sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.scene_visual.validate import RangeFile, labels
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS, fit, predict, project, target_density
from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup, sha_frame
from .measure import HERE, W

CAMERAS = ('external','wrist')
RGB_KEYS = ('agentview_rgb','eye_in_hand_rgb')
RADIUS = (.025,.05,.075)
ANGLE = np.arange(8)*np.pi/4
RADIAL = np.column_stack([np.cos(ANGLE),np.sin(ANGLE),np.zeros(8)])


def ring_features(images,pose,calibration,xyz):
    evidence = []
    for camera,image in zip(CAMERAS,images):
        gray = np.asarray(image)@np.array([.2126,.7152,.0722])/255.
        gray /= max(.05,float(gray.std()))
        for radius in RADIUS:
            coords,valid = [],[]
            for scale in (radius-.0075,radius+.0075):
                pts = xyz[:,None,:]+scale*RADIAL[None]
                uv,seen = project(pts.reshape(-1,3),pose,calibration,camera)
                uv = np.clip(uv,0,1)
                vals = map_coordinates(gray,(uv[:,1]*gray.shape[0]-.5,uv[:,0]*gray.shape[1]-.5),
                                       order=1,mode='nearest')
                coords.append(vals.reshape(len(xyz),8))
                valid.append(seen.reshape(len(xyz),8))
            seen = valid[0]&valid[1]
            signal = (coords[0]-coords[1])*seen
            evidence.extend((np.abs(signal).mean(1),np.abs(signal.mean(1))))
    return np.column_stack(evidence)


def read_rows(registry,out):
    receipt = read(registry/'verified.json')
    assert receipt['plus_inputs']==0 and sha(HERE/'component_label_protocol.md')==receipt['protocol']
    rows = []
    group_train = defaultdict(list)
    for name,h in sorted(receipt['assets'].items()):
        path = Path(name)
        assert sha(path)==h
        data = read(path)
        for r in data['rows']:
            key = (data['task'],r['goal'][2])
            r.update(task=data['task'],key=key)
            rows.append(r)
            if r['split']=='train':
                group_train[key].append(r)
    groups = {}
    for key,rs in group_train.items():
        if len({r['episode'] for r in rs})<4:
            continue
        y = np.array([r['states'][1]['receiver'] for r in rs])
        xyz = np.median(y,axis=0)+OFFSETS
        groups[key] = (xyz,target_density(xyz,y).mean(0))
    supported = [r for r in rows if r['key'] in groups]
    write(out/'data_scope.json',dict(unsupported=len(rows)-len(supported),registered=len(rows),
                                   exclusions=receipt['excluded_pose_mismatch'],registry=sha(registry/'verified.json'),
                                   episode_ids={s:sorted({r['episode'] for r in supported if r['split']==s})
                                                for s in ('train','validation')}))
    return supported,groups


def extract(rows,groups,vision,out,split):
    specs = labels.checked()['tasks']
    camera = load_calibration()
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['task']].append(r)
    fingerprints = {}
    for t,items in sorted(grouped.items()):
        spec = specs[str(t)]
        refs = {r['episode']:r for r in spec['records']}
        with RangeFile(spec['url'],byte_limit=384*1024**2) as file,h5py.File(file,'r') as bank:
            cache = {}
            for r in items:
                e = r['episode']
                assert split==r['split']==refs[e]['split'] and r['raw_demo']==refs[e]['raw_demo']
                registered = r['states'][1]
                frame = registered['frame']
                key = (e,frame)
                pose = np.array(registered['pose'])
                if key not in cache:
                    demo = bank['data'][r['raw_demo']]
                    rgb = [np.ascontiguousarray(demo[f'obs/{cam}'][frame][::-1,::-1]) for cam in RGB_KEYS]
                    raw_pose = np.r_[demo['obs/ee_states'][frame],demo['obs/gripper_states'][frame]]
                    np.testing.assert_array_equal(raw_pose,pose)
                    cache[key] = rgb,vision.grid(rgb)
                    fingerprints[f'{e}/{frame}'] = sha_frame(np.stack(rgb),raw_pose)
                rgb,grid = cache[key]
                xyz,_ = groups[r['key']]
                center = features(grid,pose,camera[t],xyz)
                edge = ring_features(rgb,pose,camera[t],xyz)
                r['features'] = dict(center=center,boundary=np.column_stack([center,edge]))
                assert np.isfinite(r['features']['boundary']).all()
        print(split,t,len(items),flush=True)
    write(out/f'{split}_frame_hashes.json',fingerprints)


def fit_models(train,groups):
    priors = np.stack([groups[r['key']][1] for r in train])
    targets = np.concatenate([target_density(groups[r['key']][0],np.array(r['states'][1]['receiver'])[None]) for r in train])
    return {k:fit(np.stack([r['features'][k] for r in train]),targets,priors) for k in ('center','boundary')}


def score(rows,groups,models,previous):
    result = []
    for r in rows:
        e = r['episode']
        assert previous[str(e)]['task']==r['task']
        points,prior = groups[r['key']]
        estimates = {k:(predict(r['features'][k],prior,v)@points) for k,v in models.items()}
        estimates.update(prior=prior@points,initial=np.array(previous[str(e)]['dino'][r['role']]))
        actual = np.asarray(r['states'][1]['receiver'])
        result.append(dict(task=r['task'],episode=e,receiver=r['goal'][2],release=r['release'],
                           frame=r['states'][1]['frame'],movement_cm=float(100*np.linalg.norm(actual-r['states'][0]['receiver'])),
                           **{k:float(100*np.linalg.norm(v-actual)) for k,v in estimates.items()}))
    return result


def episode_errors(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['episode']].append(r)
    return {k:{e:float(np.mean([r[k] for r in g])) for e,g in groups.items()}
            for k in ('initial','prior','center','boundary')}


def main(registry,split):
    proof = read(split)
    assert proof['qualifying_component']=='receiver_truth' and proof['counts']['both_truth']==4
    job = setup()
    out = HERE/f'receiver_readout_{job["JobId"]}'
    out.mkdir()
    rows,groups = read_rows(registry,out)
    train,val = ([r for r in rows if r['split']==s] for s in ('train','validation'))
    train_ids,val_ids = (set(r['episode'] for r in rows) for rows in (train,val))
    assert train_ids and val_ids and not train_ids&val_ids
    vision = Vision()
    extract(train,groups,vision,out,'train')
    models = fit_models(train,groups)
    write(out/'models.json',dict(models=models,groups={f'{t}/{r}':dict(points=xyz.tolist(),prior=p.tolist())
                                                     for (t,r),(xyz,p) in groups.items()}))
    extract(val,groups,vision,out,'validation')
    cached = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(cached)==read(cached.parent/'verified.json')['assets'][str(cached)]
    outputs = score(val,groups,models,read(cached))
    with (out/'validation.csv').open('w',newline='') as f:
        csv_writer = csv.DictWriter(f,list(outputs[0]))
        csv_writer.writeheader()
        csv_writer.writerows(outputs)
    plate = [r for r in outputs if r['receiver'].startswith('plate_')]
    other = [r for r in outputs if not r['receiver'].startswith('plate_')]
    per_group = {k:episode_errors(v) for k,v in [('all',outputs),('plate',plate),('other',other)]}
    summary = {name:{k:float(np.mean(list(v.values()))) for k,v in g.items()} for name,g in per_group.items()}
    p,o = summary['plate'],summary['other']
    p_ref = per_group['plate']['initial']
    wins = {k:sum(x<p_ref[e] for e,x in per_group['plate'][k].items()) for k in models}
    eligible = {k:len(p_ref)>=8 and p[k]+.20<=min(p['initial'],p['prior']) and wins[k]>len(p_ref)/2
                and o[k]<=o['initial']+.15 for k in models}
    chosen = min((k for k,v in eligible.items() if v),key=p.get,default=None)
    write(out/'verified.json',dict(train_events=len(train),validation_events=len(val),train_episodes=len(train_ids),
           validation_episodes=len(val_ids),plate_validation_episodes=len(p_ref),means_cm=summary,plate_wins=wins,
           eligible=eligible,chosen=chosen,plus_inputs=0,new_policy_rollouts=0,
           evidence={str(f):sha(f) for f in [*out.glob('*.*'),cached,split,registry/'verified.json',Path(__file__),
                                             HERE/'receiver_readout_protocol.md']}))
    print(summary,wins,chosen,flush=True)


if __name__ == '__main__':
    main(*(Path(p).absolute() for p in sys.argv[1:]))

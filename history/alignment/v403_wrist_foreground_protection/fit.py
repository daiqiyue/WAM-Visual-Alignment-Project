"""Fit and compare two clean-only foreground probes for the wrist atlas."""

from collections import defaultdict
from pathlib import Path
import os

import cv2
import numpy as np

from v33.common import allocation, digest, now, sha, write
from v400_rgb_occlusion_guard import study as depth
from v401_wrist_surface_atlas import preflight as atlas
from v402_wrist_surface_consensus import verify as surface


BASE = Path(__file__).resolve().parent
ENCODER = BASE.parent/'assets/facebook/dinov2-with-registers-base'
ATLAS = atlas.BASE/'clean_atlas.json'
GRID = 14
SIZE = GRID*14
WINDOWS = 5
RIDGE = .05
FOREGROUND_TAIL = .02
PROTECTION_RADIUS_CELLS = 1
READOUTS = ('geometry', 'geometry_and_dino')
read = depth.read


def scopes():
    split = read(depth.geometry.CLEAN)
    episodes = {e['episode_index']: e for e in split['episodes'] if e['length'] >= 9}
    proof = read(depth.geometry.MASKS)
    bank = defaultdict(dict)
    source = {str(depth.geometry.MASKS): sha(depth.geometry.MASKS)}
    assert proof['original_clean_only']
    for path, checksum in proof['sources'].items():
        assert sha(path) == checksum
        pack = read(path)
        assert pack['coverage_sha256'] == sha(pack['coverage'])
        source.update({path: checksum, pack['coverage']: pack['coverage_sha256']})
        with np.load(pack['coverage'], allow_pickle=False) as data:
            for record, fraction in zip(pack['rows'], data['coverage'], strict=True):
                if record['camera'] != 'wrist_image':
                    continue
                ep, fr = record['episode'], record['frame']
                assert episodes[ep]['split'] == record['split'] and episodes[ep]['task_index'] == pack['task']
                grid = bank[ep].setdefault(fr, np.zeros(GRID**2, dtype='uint16'))
                np.maximum(grid, fraction, out=grid)
    groups = defaultdict(list)
    for episode, windows in bank.items():
        if episodes[episode]['split'] == 'train':
            groups[episodes[episode]['task_index']].append(episode)
    fit, calibration = [], []
    for task, group in sorted(groups.items()):
        group.sort(key=lambda ep: digest(['dino-wrist-clean', task, ep]))
        for i, ep in enumerate(group):
            frames = sorted(bank[ep])
            indexes = np.unique(np.linspace(0, len(frames)-1, num=min(WINDOWS,len(frames)), dtype=int))
            chosen = [(ep,frames[j]) for j in indexes]
            (calibration if i%4==0 else fit).extend(chosen)
    held = sorted((ep, fr) for ep, frames in bank.items() if episodes[ep]['split']=='validation' for fr in frames)
    episode_sets = [{e for e,_ in rows} for rows in (fit,calibration,held)]
    assert len(held)==810 and all(a.isdisjoint(b) for i,a in enumerate(episode_sets) for b in episode_sets[i+1:])
    assert all({episodes[e]['task_index'] for e in group}==set(range(10)) for group in episode_sets)
    return split, episodes, bank, source, dict(train=sorted(fit), calibration=sorted(calibration), validation=held)


def spatial(task):
    x, y = (2*atlas.CENTRES - 1).T
    base = np.stack((np.ones_like(x),x,y,x*x,y*y,x*y),axis=-1)
    return (np.eye(10)[task,None,:,None]*base[:,None,:]).reshape(GRID**2,-1).astype(np.float32)


class Ridge:
    def __init__(self, width):
        self.normal = np.zeros((width,width),dtype=np.float64)
        self.target = np.zeros(width,dtype=np.float64)
        self.mass = 0.

    def update(self,x,label,weight):
        scaled = weight[:,None]*x
        self.normal += x.T@scaled
        self.target += scaled.T@label
        self.mass += float(weight.sum())

    def solve(self):
        return np.linalg.solve(self.normal/self.mass + RIDGE*np.eye(len(self.target)),self.target/self.mass)


def pixels_protected(scores,threshold):
    mask = (scores>=threshold).reshape(GRID,GRID).astype('uint8')
    k = 2*PROTECTION_RADIUS_CELLS+1
    return cv2.dilate(mask,np.ones((k,k),dtype='uint8')).ravel().astype(bool)


def area_threshold(scores, areas):
    i = np.argsort(scores,kind='stable')
    mass = np.cumsum(areas[i])
    return float(scores[i[np.searchsorted(mass,FOREGROUND_TAIL*mass[-1])]])


def fixture():
    a = np.arange(196,dtype=np.float64)
    w = np.ones_like(a)
    assert area_threshold(a,w)==3
    assert pixels_protected(a,195).sum()==4
    r = Ridge(1)
    r.update(np.ones((4,1)),np.array([0,0,1,1]),np.ones(4))
    np.testing.assert_allclose(r.solve(),[.5/(1+RIDGE)])


def model_features(encoder, images):
    import torch
    from torch.nn.functional import normalize

    raw = np.stack([cv2.resize(x,(SIZE,SIZE),interpolation=cv2.INTER_AREA) for x in images])
    pixels = torch.from_numpy(raw).cuda().permute(0,3,1,2).float()/255
    mean = pixels.new_tensor([.485,.456,.406])[None,:,None,None]
    std = pixels.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        grid=encoder((pixels-mean)/std).last_hidden_state[:,1+encoder.config.num_register_tokens:]
    assert grid.shape==(len(images),GRID**2,768)
    return (normalize(grid.float(),dim=-1)*np.sqrt(768.)).cpu().numpy()


def run():
    import torch
    from transformers import Dinov2WithRegistersModel

    allocation()
    fixture()
    assert 'H100' in torch.cuda.get_device_name().upper()
    split, episodes, labels, sources, scope = scopes()
    sources.update({str(p):sha(p) for p in (Path(__file__), BASE/'GPU.sbatch', ENCODER/'model.safetensors',
                  ENCODER/'config.json', depth.geometry.CLEAN, ATLAS, atlas.BASE/'verified.json', depth.geometry.stereo.PLANES,
                  depth.geometry.stereo.camera.CALIBRATION)})
    plan = dict(utc=now(), full_source_hash=sources, scope=scope, ridge=RIDGE, foreground_tail=FOREGROUND_TAIL,
                patch_raster_shape=[14,14], dilation_cells=PROTECTION_RADIUS_CELLS, policy_updates=0,
                deployment_validation_selection=False, plus_input_count=0)
    plan['identity_sha256']=digest(plan)
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    write(out/'plan.json',plan)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    encoder=Dinov2WithRegistersModel.from_pretrained(str(ENCODER),local_files_only=True).eval().requires_grad_(False).cuda()
    root=depth.ROOT/'phase1/assets'/split['repo_id']
    print('FROZEN_WRIST_DINO_READY',{k:len(v) for k,v in scope.items()},flush=True)

    def batches(keys):
        from itertools import islice
        source=iter(atlas.samples(root,keys))
        while batch:=list(islice(source,12)):
            features=model_features(encoder,[image for _,image,_ in batch])
            for (key,image,pose), visual in zip(batch,features,strict=True):
                ep,fr=key
                task=episodes[ep]['task_index']
                geo=spatial(task)
                grid=labels[ep][fr].astype(np.float32)/65535.
                yield key,image,pose,task,grid,(geo,np.column_stack((geo,visual)))

    design=[Ridge(60),Ridge(828)]
    episodes_train=np.unique(np.array(scope['train'])[:,0],return_counts=True)
    windows_per_episode=dict(zip(*episodes_train,strict=True))
    for (ep,_),_,_,_,grid,features in batches(scope['train']):
        positive=grid>0
        assert positive.any() and not positive.all()
        weight=np.where(positive,.5*grid/grid.sum(),.5/(~positive).sum())/windows_per_episode[ep]
        for fit,x in zip(design,features,strict=True):
            fit.update(x,positive.astype(np.float32),weight)
    coefficients=[d.solve() for d in design]
    calibration=[[] for _ in coefficients]
    areas=[]
    for _,_,_,_,grid,features in batches(scope['calibration']):
        positive=grid>0
        areas.extend(grid[positive])
        for store,x,w in zip(calibration,features,coefficients,strict=True):
            store.extend((x@w)[positive])
    thresholds = [area_threshold(np.asarray(c),np.asarray(areas)) for c in calibration]
    np.savez_compressed(out/'readout.npz',geometry=coefficients[0],geometry_and_dino=coefficients[1],thresholds=thresholds)
    print('WRIST_DINO_CLEAN_FIT',{k:dict(frames=len(v),episodes=len({ep for ep,_ in v})) for k,v in scope.items()},
          thresholds,flush=True)
    reference=read(ATLAS)
    palettes={}
    for task,bank in reference['cells'].items():
        codes,colors=zip(*sorted((int(k),v) for k,v in bank.items()),strict=True)
        palettes[int(task)]=np.asarray(codes),np.asarray(colors)
    rigs=depth.geometry.rigs()
    rows=[]
    for key,image,pose,task,grid,features in batches(scope['validation']):
        rig,table=rigs[episodes[key[0]]['instruction']]
        supported,_,colors=surface.project(pose,rig,table,*palettes[task])
        fg=grid[surface.GRID_IDS]>0
        original_diff=(abs(image.astype(np.float32)-colors)>16).any(-1)
        record=dict(episode=key[0],frame=key[1],task=task,registered_foreground_area=float(grid.sum()),
                    atlas_support=int(supported.sum()),atlas_foreground=int((supported&fg).sum()))
        for name,x,w,cut in zip(READOUTS,features,coefficients,thresholds,strict=True):
            protected=pixels_protected(x@w,cut)
            eligible=supported&~protected[surface.GRID_IDS]
            edits=eligible&original_diff
            record[name]=dict(mask_cells=int(protected.sum()),retained=int(eligible.sum()),
                 missed_foreground_area=float(grid[~protected].sum()),
                 eligible_foreground=int((eligible&fg).sum()),potential_edits=int(edits.sum()),
                 potential_foreground_edits=int((edits&fg).sum()))
        rows.append(record)
    assert [[r['episode'],r['frame']] for r in rows]==[list(k) for k in scope['validation']]
    summary={name:dict(
        missed_fraction=sum(r[name]['missed_foreground_area'] for r in rows)/sum(r['registered_foreground_area'] for r in rows),
        masked_cells_median=float(np.median([r[name]['mask_cells'] for r in rows])),
        remaining_atlas_image_fraction_median=float(np.median([r[name]['retained']/256**2 for r in rows])),
        eligible_foreground_frames=sum(r[name]['eligible_foreground']>0 for r in rows),
        would_touch_foreground_frames=sum(r[name]['potential_foreground_edits']>0 for r in rows)) for name in READOUTS}
    write(out/'completed.json',dict(plan=plan['identity_sha256'],model_receipt_sha256=sha(out/'readout.npz'),
          rows=rows,summary=summary,policy_updates=0,plus_cases=0,scored_rollouts=0))
    print('WRIST_DINO_CLEAN_VERIFIED',summary,flush=True)


if __name__ == '__main__':
    run()

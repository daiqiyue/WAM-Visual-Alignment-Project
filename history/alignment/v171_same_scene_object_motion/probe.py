"""Check whether local action-facing features distinguish two objects in one clean image."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from math import dist
import subprocess
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import corroborated, read
from v170_clean_motion_presence.probe import PLAN as COVERAGE, logistic, sources as receipts


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SPLIT = ROOT / 'dataset_split_v3.json'
CAMERAS = ('image', 'wrist_image')
MODEL_NAMES = ('geometry', 'local', 'local_wrist', 'local_external', 'local_locations_swapped')


def candidates(episode, spec):
    frames = {row['frame']: row for row in episode['rows']}
    for frame, start in sorted(frames.items()):
        end = frames.get(frame + 8)
        if end is None:
            continue
        objects = []
        for name in sorted(start['views']):
            if not corroborated(start, name) or not corroborated(end, name):
                continue
            xyz = start['replay_object_xyz'][name]
            movement = dist(xyz, end['replay_object_xyz'][name])
            if .01 < movement < .02:
                continue
            centers = [start['views'][name][view]['simulated_silhouette_center_px'] for view in CAMERAS]
            assert all(0 <= x < 256 for xy in centers for x in xy)
            objects.append(dict(name=name, xyz=xyz, centers=centers, movement_m=movement))
        for a, b in combinations(objects, 2):
            if (a['movement_m'] >= .02) == (b['movement_m'] >= .02):
                continue
            if any(dist(x, y) < 256/14 for x, y in zip(a['centers'], b['centers'], strict=True)):
                continue
            yield dict(window=dict(episode_index=spec['episode_index'], frame=frame,
                                   task_index=spec['task_index'], split=spec['split']),
                       objects=[a, b], second_moves=b['movement_m'] >= .02)


def coverage(rows):
    return dict(pairs=len(rows), episodes=len({r['window']['episode_index'] for r in rows}),
                tasks=sorted({r['window']['task_index'] for r in rows}))


def freeze(proof_only=False):
    source = read(COVERAGE)
    assert source['original_clean_only'] and all(sha(p)==h for p,h in source['sources'].items())
    specs = {r['episode_index']: r for r in read(SPLIT)['episodes']}
    files, _ = receipts()
    used = [Path(__file__), SPLIT, COVERAGE, BASE/'audit.py']
    rows = {'train': [], 'validation': []}
    for task, receipt in sorted(files.items()):
        data = read(receipt); job = data['job']
        state = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).splitlines()
        assert state.count(f'{job}|COMPLETED|0:0')==1, state
        used.append(receipt)
        assert data['original_clean_only'] and data['no_training'] and data['novel_policy_rollouts']==0
        for result in data['results']:
            epfile = receipt.parent / f"episode_{result['episode']}.json"
            assert sha(epfile)==result['sha256']; used.append(epfile)
            episode = read(epfile); spec = specs[episode['episode']]
            assert task==f"t{spec['task_index']:02d}" and spec['split']==episode['split']
            possible = sorted(candidates(episode,spec),key=lambda row:digest([171,row]))
            chosen_frames = set()
            for row in possible:
                frame = row['window']['frame']
                if frame in chosen_frames:
                    continue
                rows[spec['split']].append(row); chosen_frames.add(frame)
                if len(chosen_frames)==6:
                    break
    known = {obj['name'] for row in rows['train'] for obj in row['objects']}
    rows['validation'] = [row for row in rows['validation'] if all(o['name'] in known for o in row['objects'])]
    assert not {r['window']['episode_index'] for r in rows['train']} & {r['window']['episode_index'] for r in rows['validation']}
    stats = {key:coverage(value) for key,value in rows.items()}
    print(stats,flush=True)
    assert stats['train']['episodes']>=40 and stats['validation']['episodes']>=10 and len(stats['validation']['tasks'])>=3
    if proof_only:
        return
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    data = dict(utc=now(), rows=rows, coverage=stats, original_clean_only=True, models=MODEL_NAMES,
                tests=tests(), sources={str(p):sha(p) for p in used})
    data['identity_sha256'] = digest(data); write(PLAN,data)


def local_features(memory, centers, projection):
    import torch
    from torch.nn import functional as F

    assert memory.shape==(1,784,2048) and np.asarray(centers).shape==(2,2,2)
    # The original 256x256 camera images are resized independently to 224x224.
    # Use a half-pixel resize mapping followed by a 16-pixel native token cell.
    grid = torch.as_tensor(centers,device=memory.device,dtype=torch.float32).transpose(0,1)
    grid = (grid+.5)*(2/256)-1
    current = memory.reshape(2,14,2,14,2048)[0].permute(1,3,0,2).float()
    samples = F.grid_sample(current,grid[:,None],align_corners=False,padding_mode='border')[:,:,0].permute(2,0,1)
    return F.layer_norm(samples,(2048,))@projection


def pair_readout(train, target, validation):
    # Balance object order by training on both orientations of each pair.
    x = np.concatenate((train,-train)); y = np.concatenate((target,1-target))
    scale = np.maximum(x.std(axis=0),.015)
    return logistic(x/scale,y,validation/scale)



def tests():
    import torch

    h = torch.zeros(2,14,2,14,2048)
    h[1].fill_(50.)
    cells = (((1,3),(11,2)),((13,4),(6,7)))
    for j, pair in enumerate(cells):
        for camera, (x,y) in enumerate(pair):
            h[0,y,camera,x,j*2+camera] = 1.
    px = (np.asarray(cells)+.5)*(256/14)-.5
    vectors = local_features(h.reshape(1,784,2048),px,torch.eye(2048,4))
    assert vectors.reshape(4,4).argmax(dim=1).tolist()==list(range(4))
    assert torch.allclose(local_features(h.reshape(1,784,2048),px[::-1].copy(),torch.eye(2048,4)),vectors.flip(0))
    x = np.linspace(-2,2,40)[:,None]
    p = pair_readout(x,(x[:,0]>0).astype(float),np.array([[-2.],[2.]]))
    assert p[0]<.15 and p[1]>.85 and abs(p.sum()-1)<1e-7
    return dict(camera_row_and_column_mapping=True,current_slot_only=True,site_swap=True,balanced_pair_order=True)


def obtain():
    import torch
    from scipy.spatial.transform import Rotation
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked, restore
    from v128_clean_motion_prior.retrieval import pose
    from v157_clean_carried_regions.probe import assert_reader

    node = allocation(); assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    data = read(PLAN)
    assert data['identity_sha256']==digest({k:v for k,v in data.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in data['sources'].items())
    job = os.environ['SLURM_JOB_ID']; out = BASE/f'GPU_{job}'; out.mkdir()
    rt = restore(out/'runtime',checked()); rt.model.eval(); before = fingerprint(rt.model)
    names = sorted({obj['name'] for r in data['rows']['train'] for obj in r['objects']})
    identity = dict(zip(names,np.eye(len(names)),strict=True))
    proj = torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    matrices = {}
    with torch.no_grad():
        for split, rows in data['rows'].items():
            dataset = Windows(split); result = defaultdict(list)
            for index,row in enumerate(rows):
                window = row['window']; item = dataset.at(window); state = item['current'].proprio
                seed = 166000+window['episode_index']*10000+window['frame']
                h,meta = rt.action_conditioning_pass(item['current'],seed)
                assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
                memory = rt.memories(h,item['current'])[0]
                if index==0:
                    assert_reader(rt,item,seed,memory)
                centers = np.asarray([o['centers'] for o in row['objects']]); xyz = np.asarray([o['xyz'] for o in row['objects']])
                offsets = Rotation.from_rotvec(state[3:6]).inv().apply(xyz-state[:3])
                baseline = np.stack([np.r_[np.outer(identity[obj['name']], np.r_[1.,pose(state[None])[0]]).ravel(),
                                          centers[j].ravel()/256, offsets[j], np.linalg.norm(offsets[j])]
                                     for j,obj in enumerate(row['objects'])])
                geom = baseline[1]-baseline[0]
                q = local_features(memory,centers,proj).cpu().numpy(); spatial = q[1]-q[0]
                for kind, features in zip(MODEL_NAMES,(geom,np.r_[geom,spatial.ravel()],np.r_[geom,spatial[1]],
                                                       np.r_[geom,spatial[0]],np.r_[geom,-spatial.ravel()]),strict=True):
                    result[kind].append(features)
            matrices[split] = {kind:np.stack(value) for kind,value in result.items()}
            print(split,len(rows),'paired original observations',flush=True)
    assert fingerprint(rt.model)==before and rt.teacher is None
    train,val = matrices['train'],matrices['validation']; target = np.array([r['second_moves'] for r in data['rows']['train']],dtype=float)
    probabilities = {name:pair_readout(train[name],target,val[name]).tolist() for name in MODEL_NAMES if name!='local_locations_swapped'}
    # A test-time site swap only changes the features read at the two current positions.
    probabilities['local_locations_swapped'] = pair_readout(train['local'],target,val['local_locations_swapped']).tolist()
    write(out/'completed.json',dict(job=job,node=node['NodeList'],plan=data['identity_sha256'],probabilities=probabilities,
                                    policy_updates=0,rollouts=0,weights_unchanged=True,original_clean_only=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','freeze','run','tests')); mode=parser.parse_args().mode
    if mode=='tests':
        print(tests())
    elif mode=='run':
        obtain()
    else:
        freeze(mode=='check')

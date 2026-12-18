"""Freeze clean metric wrist token pairs, keeping only nontrivial pixel shifts."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v142_projected_grasp.camera_geometry import point_and_rotation
from v153_clean_stereo_tracks.geometry import BASE as STEREO, GEOMETRY, PATCH_PIXELS, pixels


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
SCREEN=STEREO/'screen.json'
START=5000
UPDATES=128
GRID=14


def read(path):
    return json.loads(Path(path).read_text())


def index(points):
    cells=np.floor((points+.5)/PATCH_PIXELS).astype(int)
    assert ((cells>=0)&(cells<GRID)).all()
    return cells[:,1]*GRID+cells[:,0]


def pairs(row, states, camera):
    projected=row['points']
    if not projected:
        return []
    prior_time,current_time=row['frames'][0],row['frames'][-1]
    previous,now=[point_and_rotation(states[t],camera,'wrist') for t in (prior_time,current_time)]
    fovy=camera['fovy']
    xyz=np.asarray([p['world_xyz'] for p in projected])
    before,depth=pixels(xyz,previous,fovy)
    after,_=pixels(xyz,now,fovy)
    measured=np.asarray([p['wrist_xy'] for p in projected])
    assert np.linalg.norm(after-measured,axis=-1).max()<=1.50000001
    valid=(depth>.04)&((before>=0)&(before<255.5)).all(axis=-1)&(np.linalg.norm(before-measured,axis=-1)>=.75*PATCH_PIXELS)
    if not valid.any():
        return []
    old,new=index(before[valid]),index(measured[valid])
    common={}
    for p,i,j in zip((r for r,v in zip(projected,valid,strict=True) if v),new,old,strict=True):
        if i==j:
            continue
        candidate=dict(current=int(i),prior=int(j),near_projected_close=p['near_projected_close'],
                       withheld_wrist_residual_pixels=p['mid_reprojection_error'])
        if i not in common or (not candidate['near_projected_close'],candidate['withheld_wrist_residual_pixels']) < (
            not common[i]['near_projected_close'],common[i]['withheld_wrist_residual_pixels']):
            common[i]=candidate
    return [common[key] for key in sorted(common)]


def balanced(rows):
    groups=defaultdict(list)
    for row in rows:
        if row['pairs']:
            groups[row['task']].append(row)
    for group in groups.values():
        group.sort(key=lambda r:digest(['wrist_geometry_154',r['episode'],r['current']]))
    return [group[i] for i in range(max(map(len,groups.values()))) for _,group in sorted(groups.items()) if i<len(group)]


def run():
    assert not PLAN.exists()
    raw=read(SCREEN); pose=read(GEOMETRY)
    job=raw['job']
    end=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
    assert end==f'{job}|COMPLETED|0:0' and raw['Plus_images']==raw['new_train_updates']==0
    assert sha(STEREO/'plan.json')==raw['source_plan_sha256']
    clean=read(ROOT/'dataset_split_v3.json')
    inventory={r['episode_index']:r for r in clean['episodes']}
    portions={}
    for split,rows in raw['results'].items():
        ds=Windows(split)
        measured=[]
        for row in rows:
            demo=inventory[row['episode']]
            assert demo['split']==split
            states,_=read_episode(ds,demo)
            camera=pose['camera_calibration'][demo['instruction']]['geometry']['wrist']
            matched=pairs(row,states,camera)
            measured.append(dict(episode=row['episode'],task=row['task'],split=split,current=row['frames'][-1],
                                 prior=row['frames'][0],pairs=matched))
        portions[split]=balanced(measured)
    train,val=portions['train'],portions['validation']
    coverage={k:dict(episodes=len(v),tasks=len({r['task'] for r in v}),pairs=sum(len(r['pairs']) for r in v),
                     near_grasp=sum(p['near_projected_close'] for r in v for p in r['pairs'])) for k,v in portions.items()}
    eligible=(len(train)>=40 and len(val)>=20 and coverage['train']['tasks']==10 and coverage['validation']['tasks']>=8)
    windows=Windows('train')
    schedule=[]
    for i in range(UPDATES):
        geometry=train[(i//4)%len(train)] if eligible and i%4==3 else None
        spec=(dict(episode_index=geometry['episode'],frame=geometry['current'],task_index=geometry['task'],split='train')
              if geometry else windows.spec(START+i))
        schedule.append(dict(index=START+i,window=spec,track=geometry))
    assert not {r['episode'] for r in train}&{r['episode'] for r in val}
    sources=(Path(__file__),SCREEN,STEREO/'plan.json',GEOMETRY,ROOT/'dataset_split_v3.json',ROOT/'alignment/v129_motion_correspondence/qualify.py')
    p=dict(utc=now(),geometry_job=job,eligible=eligible,coverage=coverage,schedule=schedule,matching=portions,
           calibration=train[-8:],held_action_budget=142,
           controls='same native clean 5k, original actions and video losses, same schedule; aligned term only updates current wrist H17',
           sources={str(f.relative_to(ROOT)):sha(f) for f in sources})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print(coverage,'qualified',eligible,flush=True)


if __name__=='__main__':
    run()

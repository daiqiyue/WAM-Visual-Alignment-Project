"""Measure newly moving clean pixels in the fixed exterior camera."""

import json
import os
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
SIZE = 224
GRID = 7
PAST = (4, 8)
FUTURE = (4, 8)
PIXEL_CHANGE = 12
AREA_CUTOFF = .06
QUIET_CUTOFF = .03


def pixel_motion(first, second):
    difference = second.astype(np.float32) - first
    difference -= np.median(difference.reshape(-1,3), axis=0)
    moved = np.abs(difference).mean(axis=-1)>=PIXEL_CHANGE
    cell=SIZE//GRID
    return moved.reshape(GRID,cell,GRID,cell).mean(axis=(1,3))


def motion_target(frames, t):
    prior = np.maximum.reduce([pixel_motion(frames[t-j],frames[t]) for j in PAST])
    after = np.maximum.reduce([pixel_motion(frames[t],frames[t+j]) for j in FUTURE])
    quiet = prior<QUIET_CUTOFF
    return quiet, after>=AREA_CUTOFF, after


def exterior(data, spec, positions):
    root = data.root/'videos/chunk-000/observation.images.image'
    path = root / f"episode_{spec['episode_index']:06d}.mp4"
    with av.open(str(path)) as source:
        video = source.streams.video[0]
        assert round(float(video.average_rate))==20
        frames={i:cv2.resize(f.to_ndarray(format='rgb24'),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
                for i,f in enumerate(source.decode(video=0)) if i in positions}
    assert set(frames)==positions
    return frames


def sample(data):
    rows=[]
    for ep in data.episodes:
        n=ep['length']
        if data.split=='train':
            # One fixed frame per phase, independent of its visual motion.
            anchors=[int((n-1)*q) for q in (.18,.50,.78)]
        else:
            anchors=[int((n-1)*q) for q in (.25,.75)]
        requested={t+j for t in anchors for j in (0,*FUTURE,*(-k for k in PAST))}
        if min(requested)<0 or max(requested)>=n:
            raise ValueError(f"No requested temporal support in episode {ep['episode_index']}")
        frames=exterior(data, ep, requested)
        for t in anchors:
            quiet,moved,area=motion_target(frames,t)
            idx=len(rows)
            rows.append(dict(index=idx, episode_index=ep['episode_index'], frame=t,
                             split=data.split, task_index=ep['task_index'],
                             past_quiet=quiet.flatten().tolist(), future_motion=moved.flatten().tolist(),
                             future_change_area=np.round(area.flatten(),6).tolist()))
    return rows


def describe(rows):
    quiet = np.asarray([r['past_quiet'] for r in rows])
    motion = np.asarray([r['future_motion'] for r in rows])
    fresh=quiet & motion
    return dict(windows=len(rows), distinct_episodes=len({r['episode_index'] for r in rows}),
                quiet_patches=int(quiet.sum()), newly_moving_patches=int(fresh.sum()),
                windows_with_new_motion=int(fresh.any(axis=1).sum()),
                new_motion_windows_by_task=Counter(r['task_index'] for r,z in zip(rows,fresh,strict=True) if z.any()))


def self_test():
    x=np.zeros((SIZE,SIZE,3),dtype=np.uint8)+50
    y=x.copy(); y[0:32,64:96]=100
    frames={0:x,4:y,8:y,-4:x,-8:x}
    quiet,movement,_=motion_target(frames,0)
    assert quiet.all() and movement.sum()==1 and movement[0,2]
    assert not (pixel_motion(x,x+10)>0).any()
    frames[-4]=y
    quiet,movement,_=motion_target(frames,0)
    assert not (quiet&movement).any()
    return dict(spatial_and_temporal_mapping_verified=True, global_constant_rgb_shift_removed=True)


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    out=BASE/'targets.json'
    assert not out.exists()
    tests=self_test()
    train, validation = (sample(Windows(split)) for split in ('train','validation'))
    assert len(train)==924 and len(validation)==142
    assert not {r['episode_index'] for r in train} & {r['episode_index'] for r in validation}
    raw=dict(utc=now(), job=os.environ['SLURM_JOB_ID'], cpu_step=os.environ.get('SLURM_STEP_ID'),
             source_sha256=sha(__file__), split_sha256=sha(ROOT/'dataset_split_v3.json'), train=train, validation=validation,
             coverage={'train':describe(train),'validation':describe(validation)}, tests=tests,
             clean_only=True, no_physical_contact_or_segmentation_label=True,
             target='on the originally fixed external view: positive if patch changes by >=6% pixel area by +4 or +8 recorded steps; supervise only if below 3% in the preceding 8 steps',
             grid=GRID, timestamps_are_recorded_no_noop_dataset_steps=True)
    raw['identity_sha256']=digest(raw)
    write(out,raw)
    print(json.dumps(raw['coverage'],indent=2),flush=True)


if __name__=='__main__':
    run()

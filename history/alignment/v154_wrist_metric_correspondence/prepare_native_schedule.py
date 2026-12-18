"""Prepare metric supervision on the exact logged clean native 5k-to-10k schedule."""

from bisect import bisect_left
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v137_event_waypoint.mine import transitions
from v142_projected_grasp.camera_geometry import point_and_rotation, project
from v153_clean_stereo_tracks.geometry import AXES, GEOMETRY, TICKS, check_case

from .prepare import BASE, START, pairs, read


REFERENCE=ROOT/'alignment/v129_motion_correspondence/production/plan.json'
NATIVE_POINTER=ROOT/'alignment/v107_action_key_main/none_completed.json'
NATIVE_PLAN=BASE/'native_schedule.json'
OUTPUT=BASE/'native_schedule_geometry.json'
END=10_000


def native_schedule(data):
    assert not NATIVE_PLAN.exists()
    previous=read(REFERENCE); pointer=read(NATIVE_POINTER)
    saved=Path(pointer['result'])
    assert sha(saved)==pointer['sha256']
    train_done=read(saved)
    assert train_done['arm']=='none' and train_done['updates']==20_000
    assert len(train_done['source_run_directories'])==1
    old=Path(train_done['source_run_directories'][0])/'updates.jsonl'
    trace={}
    for row in map(json.loads,old.read_text().splitlines()):
        step=row['step']
        if START<step<=END:
            assert step not in trace and row['auxiliary_KL']==0. and row['teacher_counter_delta']['actual_encoded_clips']==0
            trace[step]=dict(key=row['sample'],action=row['action_loss'],video=row['video_loss'])
    assert sorted(trace)==list(range(START+1,END+1))
    baseline=next(r for r in train_done['checkpoints'] if r['step']==END)
    assert previous['control']==baseline and previous['target']==END
    assert sha(baseline['receipt']['path'])==baseline['receipt']['sha256'] and baseline['roundtrip']['physical_actions_exact']
    schedule=[]
    for i in range(START,END):
        window=data.spec(i)
        assert window['split']=='train'
        episode,frame=(window[n] for n in ('episode_index','frame'))
        assert trace[i+1]['key']==f'episode{episode}:frame{frame}'
        # Two slots per eight updates avoids selecting only even or only odd task IDs.
        scheduled=(i-START)%8 in (2,3)
        schedule.append(dict(index=i,window=window,labeled_slot=scheduled,reference=trace[i+1]))
    assert len({r['window']['episode_index'] for r in schedule})==308
    slots=Counter(r['window']['task_index'] for r in schedule if r['labeled_slot'])
    assert slots=={k:125 for k in range(10)}
    sources=(REFERENCE,NATIVE_POINTER,saved,old,GEOMETRY,AXES,Path(__file__),ROOT/'dataset_split_v3.json',
             ROOT/'alignment/v6/data.py',ROOT/'alignment/v153_clean_stereo_tracks/geometry.py',
             ROOT/'alignment/v154_wrist_metric_correspondence/prepare.py')
    p=dict(utc=now(),start=START,end=END,initial_native_5k_sha256=previous['model'],control=baseline,
           raw_training_log=str(old),rows=schedule,sources={str(f):sha(f) for f in sources},
           expected_geometric_slots=dict(slots),training_clean_only=True,protocol=previous['protocol_sha256'])
    p['identity_sha256']=digest(p)
    write(NATIVE_PLAN,p)
    return p


def window_tracks(data, rows, geometry):
    episode=rows[0]['window']['episode_index']
    parquet,_=data.episode(episode)
    instruction=next(p['instruction'] for p in data.episodes if p['episode_index']==episode)
    camera=geometry[instruction]['geometry']
    pose=np.stack(parquet['observation.state'])
    actions=np.stack(parquet['action'])
    assert len(pose)==len(actions) and np.isin(actions[:,6],(0.,1.)).all()
    closure=[int(t) for t in transitions(actions) if actions[t,6]<.5]
    output=[]
    for indexed in rows:
        window=indexed['window']; frame=window['frame']; task=window['task_index']
        assert window['episode_index']==episode and window['split']==data.split=='train'
        if frame<8:
            output.append((indexed['index'],None,'insufficient_past_frames'))
            continue
        j=bisect_left(closure,frame+8)
        grip=None
        if j<len(closure) and closure[j]<=frame+16:
            centre, rotation=point_and_rotation(pose[frame],camera['wrist'],'wrist')
            in_view,xy,_=project(pose[closure[j],:3],centre,rotation,camera['wrist']['fovy'])
            grip=xy if in_view else None
        spec=dict(episode=episode,anchor=frame,task=task,split='train',projections={'wrist':{'close_grip':{'xy':grip}}})
        match=check_case(data,spec,camera)
        assert match['frames']==[frame+dt for dt in TICKS]
        geometry_pairs=pairs(match,pose,camera['wrist'])
        track=dict(episode=episode,task=task,split='train',current=frame,prior=frame-8,pairs=geometry_pairs)
        output.append((indexed['index'],track if geometry_pairs else None,None if geometry_pairs else 'no_reliable_cross_cell_pair'))
    return output


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not OUTPUT.exists()
    cv2.setNumThreads(1)
    data=Windows('train')
    p=native_schedule(data)
    geometry=read(GEOMETRY)
    axes=read(AXES)
    assert not geometry['used_Plus'] and axes['signs']==[-1,-1]
    grouped=defaultdict(list)
    for row in p['rows']:
        if row['labeled_slot']:
            grouped[row['window']['episode_index']].append(row)
    records={}; missing={}
    for number,(ep,design) in enumerate(sorted(grouped.items()),1):
        for i,track,reason in window_tracks(data,design,geometry['camera_calibration']):
            assert str(i) not in records and str(i) not in missing
            if track is None:
                missing[str(i)]=reason
            else:
                records[str(i)]=track
        if number%50==0:
            print('NATIVE_GEOMETRY_PREPARED',number,len(records),len(missing),flush=True)
    assert len(records)+len(missing)==1250
    summary=dict(eligible_steps=len(records),skipped_steps=len(missing),eligible_episodes=len({r['episode'] for r in records.values()}),
                 eligible_tasks=dict(Counter(r['task'] for r in records.values())),
                 unique_windows=len({(r['episode'],r['current']) for r in records.values()}),
                 patch_pairs=sum(len(r['pairs']) for r in records.values()),
                 reason_counts=dict(Counter(missing.values())))
    result=dict(utc=now(),job=os.environ['SLURM_JOB_ID'],native_schedule=sha(NATIVE_PLAN),
                native_schedule_identity=p['identity_sha256'],summary=summary,geometry=records,missing=missing,
                actual_policy_steps=0,plus_access=False)
    result['identity_sha256']=digest(result)
    write(OUTPUT,result)
    print(summary,flush=True)


if __name__=='__main__':
    main()

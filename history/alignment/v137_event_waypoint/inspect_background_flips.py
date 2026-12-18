"""Extract fixed recorded frames for every background flip in the first 60 Plus trials."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from v33.common import now, sha, write
from v131_failure_mechanics.audit_commands import command_segments, trial


BASE=Path(__file__).resolve().parent
REPORT=BASE/'development/verified_paired_10k_clean20_plus60.json'
OUT=BASE/'development/background_flips_first60'
NATIVE=BASE.parent/'v129_motion_correspondence/development/matched_native'


def load(path):
    return json.loads(Path(path).read_text())


def raw_frames(row):
    video=Path(row['video'])
    cap=cv2.VideoCapture(str(video))
    try:
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==row['steps']
        values=[]
        for step in (1,128,256,row['steps']):
            cap.set(cv2.CAP_PROP_POS_FRAMES,step-1)
            ok,frame=cap.read()
            assert ok
            values.append((step,Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))))
        return values
    finally:
        cap.release()


def inspect():
    p=load(REPORT)
    outcomes=p['metrics']['Background Textures']
    selected={case:direction for direction,field in (('gain','wins'),('loss','losses')) for case in outcomes[field]}
    origins={side:{} for side in ('native','waypoint')}
    inputs=[REPORT]
    for side, folder in (('native',NATIVE),('waypoint',BASE/'development')):
        for shard in range(1,4):
            source=folder/f'verified_shard{shard}.json';inputs.append(source)
            raw=load(source)['rows']
            origins[side].update({r['case_id']:r for r in raw})
    OUT.mkdir(exist_ok=False)
    results=[]
    for case,direction in sorted(selected.items()):
        facts={}; collage=Image.new('RGB',(4*320,2*190+30),'white');draw=ImageDraw.Draw(collage)
        draw.text((8,5),f'{case}  |  {direction}  |  external view / wrist view',fill='black')
        for index,side in enumerate(origins):
            row=origins[side][case]
            data=trial(row)
            array=np.load(Path(row['metadata']).with_name('actions.npy'),allow_pickle=False)
            closed=command_segments(array[:,6]>0)
            values=raw_frames(row)
            for col,(step,frame) in enumerate(values):
                y=30+index*190
                frame.thumbnail((318,160))
                collage.paste(frame,(col*320+1,y+20))
                draw.text((col*320+5,y+1),f'{side} | Step {step}',fill='black')
            facts[side]=dict(success=data['success'],steps=data['steps'],video=row['video'],
                             action_sha256=data['action_sha256'],sustained_close_runs=closed,sustained_close_indexing='zero-based, end excluded',
                             sampled_frames=[step for step,_ in values])
        target=OUT/f'{case}.png'
        collage.save(target)
        results.append(dict(case=case,direction=direction,observations=facts,sheet=str(target),sheet_sha256=sha(target)))
    write(OUT/'manifest.json',dict(utc=now(),scope='All background wins and losses in the fixed 60-case exposed development prefix',
          no_train=True,no_policy_updates=True,no_new_rollouts=True,actions_are_commands_not_contacts=True,
          evidence={str(p):sha(p) for p in inputs},observations=results))
    print([(r['case'],{k:v['sustained_close_runs'] for k,v in r['observations'].items()}) for r in results],flush=True)


if __name__=='__main__':
    inspect()

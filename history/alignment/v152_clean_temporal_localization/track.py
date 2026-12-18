"""Track task objects in original clean video from a train-only initial location."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path

import av
import numpy as np
import torch

from v33.common import ROOT, allocation, digest, now, sha, write
from v151_clean_object_templates.frames import checked as previous_frames, original_rgbs
from v151_clean_object_templates.probe import ASSET, PATCH_RADIUS, PLAN as PREVIOUS, center, embeddings, enroll, grid, inside

from .frames import BASE, PLAN as SELECTED, SPLIT


PLAN = BASE/'plan.json'
ANNOTATIONS = BASE/'late_boxes.json'
METHODS = ('phase_prior', 'single_frame_dino', 'causal_track')
MAX_STEP = 40.
APPEARANCE_RATE = .15


def read(path):
    return json.loads(path.read_text())


def freeze():
    assert not PLAN.exists()
    p, old = read(SELECTED), read(PREVIOUS)
    assert p['split_sha256']==sha(SPLIT) and p['no_model_score_based_selection']
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    annotation = read(ANNOTATIONS)
    assert {r['id'] for r in p['rows']}==set(annotation['boxes'])
    for row in p['rows']:
        assert set(annotation['boxes'][row['id']])==set(row['targets'])
        for bounds in annotation['boxes'][row['id']].values():
            if bounds is not None:
                u,v,w,h=bounds
                assert 0<=u<w<=256 and 0<=v<h<=256
    references=previous_frames()
    assert not {r['episode'] for r in references['records']} & {r['episode'] for r in p['rows']}
    assert old['prototypes_fit_train_only']
    sources=(Path(__file__),BASE/'frames.py',BASE/'verify.py',BASE/'TRACK_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',
             PREVIOUS,SELECTED,SPLIT,ANNOTATIONS,ASSET/'config.json',ASSET/'model.safetensors',
             PREVIOUS.with_name('probe.py'),PREVIOUS.with_name('frames.py'))
    config=dict(utc=now(),selection=p['identity_sha256'],train_template_plan=old['identity_sha256'],
                validation_labels_hash=sha(ANNOTATIONS),fit_validation_labels=False,
                methods=list(METHODS),hit_radius_pixels=PATCH_RADIUS,track_radius_pixels=MAX_STEP,
                appearance_update_rate=APPEARANCE_RATE,no_observations_after_query=True,Plus_images_read=0,
                primary='all annotated late targets on 12 new clean validation demonstrations',
                criteria='track mean error lower than both controls; one-token hits at least phase prior and >=80%',
                tests=checks(),
                sources={str(path.relative_to(ROOT)):sha(path) for path in sources})
    config['identity_sha256']=digest(config)
    write(PLAN,config)


def normalize(vector):
    return vector/np.maximum(np.linalg.norm(vector,axis=-1,keepdims=True),1e-6)


def walk(sequence, start, references):
    """Online, left-to-right template update. Spatial proximity controls short-term drift."""
    coords=grid()
    last=int(np.argmin(np.linalg.norm(coords-start,axis=-1)))
    anchor=sequence[0][last]
    history=anchor.copy()
    trace=[last]
    for features in sequence[1:]:
        delta=np.linalg.norm(coords-coords[last],axis=-1)
        likelihood=.50*(features@history)+.35*(features@references.T).max(axis=-1)+.15*(features@anchor)
        likelihood-=.08*(delta/MAX_STEP)**2
        likelihood[delta>MAX_STEP]=-np.inf
        last=int(likelihood.argmax())
        history=normalize((1-APPEARANCE_RATE)*history+APPEARANCE_RATE*features[last])
        trace.append(last)
    return coords[trace]


def checks():
    coords=grid()
    sequence=np.zeros((3,len(coords),2))
    sequence[:,:,0]=1.
    points=[120,122,125]
    sequence[np.arange(3),points]=[0.,1.]
    y=walk(sequence,coords[points[0]],np.array([[0.,1.]]))
    assert np.array_equal(y,coords[points])
    assert np.array_equal(walk(sequence[:2],coords[points[0]],np.array([[0.,1.]])),y[:2])
    return dict(follows_moving_identity=True, prefix_is_unchanged_by_later_view=True)


def inputs(tracks):
    clips={}
    for track in tracks:
        path=ROOT/track['video']
        assert sha(path)==track['video_sha256']
        chosen=set(track['frames'])
        data={}
        with av.open(str(path)) as video:
            for index,frame in enumerate(video.decode(video=0)):
                if index in chosen:
                    rgb=frame.to_ndarray(format='rgb24')
                    assert hashlib.sha256(rgb.tobytes()).hexdigest()==track['frame_sha256'][str(index)]
                    data[index]=rgb
                    if index==track['late']:
                        break
        assert set(data)==chosen and max(chosen)==track['late']
        clips[track['episode']]=data
    return clips


def locate(track, patch, support, enrolled):
    coords=grid()
    keys=[f"track_{track['episode']}_{index}" for index in track['frames']]
    sequence=[patch[key] for key in keys]
    rows=[]
    for tag in track['targets']:
        references=support[tag]
        templates=normalize(np.stack([patch[r['id']][inside(coords,r['label'])].mean(0) for r in references]))
        priors={}
        for phase in ('earlier','later'):
            rows_this_phase=[r for r in references if r['phase']==phase] or references
            priors[phase]=np.mean([center(r['label']) for r in rows_this_phase],axis=0)
        dino=(sequence[-1]@templates.T).max(axis=-1)
        direct=coords[dino.argmax()]
        trajectory=walk(sequence,priors['earlier'],templates)
        returned=walk(sequence[::-1],trajectory[-1],templates)[-1]
        assert len(trajectory)==len(track['frames']) and np.linalg.norm(np.diff(trajectory,axis=0),axis=-1).max()<=MAX_STEP
        rows.append(dict(id=track['id'],episode=track['episode'],task=track['task'],target=tag,frames=track['frames'],
                         template_sources=enrolled[tag],endpoints=dict(phase_prior=priors['later'].tolist(),
                            single_frame_dino=direct.tolist(),causal_track=trajectory[-1].tolist()),
                         trajectory=trajectory.tolist(),reverse_start_distance=float(np.linalg.norm(returned-trajectory[0]))))
    return rows


def run():
    alloc=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, tracks, train=read(PLAN),read(SELECTED),read(PREVIOUS)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/path)==value for path,value in p['sources'].items())
    assert p['tests']==checks()
    assert tracks['identity_sha256']==p['selection'] and train['identity_sha256']==p['train_template_plan']
    torch.set_num_threads(4)
    references=[r for r in previous_frames()['records'] if r['split']=='train']
    original=original_rgbs(references)
    clips=inputs(tracks['rows'])
    images={**original,**{f'track_{episode}_{index}':rgb for episode,clip in clips.items() for index,rgb in clip.items()}}
    patch,_=embeddings(images)
    support=enroll([r for r in train['rows'] if r['split']=='train'])
    rows=[result for t in tracks['rows'] for result in locate(t,patch,support,train['enrolled'])]
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}'
    out.mkdir()
    write(out/'completed.json',dict(utc=now(),job=job,node=alloc['NodeList'],plan=p['identity_sha256'],rows=rows,
                                    original_frame_count=len(images),Plus_images_read=0,training_updates=0,rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()

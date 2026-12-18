"""Compare clean exemplar localization against object and phase location priors."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2WithRegistersModel

from v33.common import ROOT, allocation, digest, now, sha, write

from .frames import BASE, PLAN as FRAMES, checked as checked_frames, original_rgbs


ASSET = ROOT/'alignment/assets/facebook/dinov2-with-registers-base'
LABELS = BASE/'annotations.json'
PLAN = BASE/'probe_plan.json'
SIDELENGTH = 32
CELL = 256 / SIDELENGTH
PATCH_RADIUS = 256 / 14
METHODS = ('phase_prior', 'color_template', 'dino_template')


def grid():
    y, x = np.meshgrid((np.arange(SIDELENGTH)+.5)*CELL, (np.arange(SIDELENGTH)+.5)*CELL, indexing='ij')
    return np.stack([x.ravel(), y.ravel()], axis=-1)


def center(box):
    return (np.asarray(box[:2])+box[2:]) / 2


def inside(points, box):
    return ((points >= box[:2]) & (points < box[2:])).all(axis=-1)


def enroll(labels):
    support = {}
    for tag in sorted({r['target'] for r in labels}):
        clean = [r for r in labels if r['split']=='train' and r['target']==tag and r['label'] is not None]
        assert len({r['episode'] for r in clean}) == 2
        support[tag]=clean
    return support


def freeze():
    assert not PLAN.exists()
    frames=checked_frames()
    source_labels=json.loads(LABELS.read_text())
    by_frame=source_labels['boxes']
    assert set(by_frame)=={r['id'] for r in frames['records']}
    rows=[]
    for row in frames['records']:
        assert set(row['targets'])==set(by_frame[row['id']])
        for tag in row['targets']:
            box=by_frame[row['id']][tag]
            if box is not None:
                x,y,u,v=box
                assert 0<=x<u<=256 and 0<=y<v<=256 and inside(grid(),box).any()
            rows.append(dict(id=row['id'],split=row['split'],phase=row['phase'],episode=row['episode'],task=row['task'],target=tag,label=box))
    assert len(rows)==40
    support=enroll(rows)
    reserved=[r for r in rows if r['split']=='validation' and r['label'] is not None]
    assert len({r['episode'] for r in reserved})==8 and len(reserved)==18
    sources=(Path(__file__), FRAMES, LABELS, BASE/'frames.py', BASE/'PROBE_GPU.sbatch', BASE/'VERIFY_CPU.sbatch', BASE/'verify.py',
             ASSET/'config.json',ASSET/'model.safetensors')
    plan=dict(utc=now(),frames=frames['identity_sha256'],rows=rows,methods=list(METHODS),
              enrolled={k:[r['id'] for r in v] for k,v in support.items()}, model='frozen local DINOv2 with registers ViT-B/14',
              labels_source=source_labels['annotator'], prototypes_fit_train_only=True, validation_skipped_unlabelled=sum(
                  r['split']=='validation' and r['label'] is None for r in rows), hit_radius_pixels=PATCH_RADIUS,
              primary='mean centre error and hit within one native video token versus task-object-phase location prior',
              qualification='dino has lower mean centre error and at least the phase prior hits, plus >=80% held-out within one native video token',
              no_altered_RGB_training_data=True, new_policy_updates=0, Plus_images_read=0,
              source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('BOXES_LOCKED',len(rows),len(reserved),plan['identity_sha256'])


def embeddings(images):
    model,info=Dinov2WithRegistersModel.from_pretrained(str(ASSET),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model.eval().requires_grad_(False).cuda()
    patch, colors = {}, {}
    with torch.no_grad():
        for key,image in images.items():
            x=torch.from_numpy(image.copy()).permute(2,0,1)[None].cuda().float()/255
            color=F.avg_pool2d(x,8,8).flatten(2)[0].T.cpu().numpy()
            x=F.interpolate(x,(448,448),mode='bilinear',align_corners=False)
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            output=model(pixel_values=x).last_hidden_state[0,1+model.config.num_register_tokens:]
            assert output.shape==(SIDELENGTH**2,768)
            patch[key]=F.normalize(output.float(),dim=-1).cpu().numpy()
            colors[key]=color
    return patch,colors


def find_centres(rows, patch, color):
    coord=grid()
    support=enroll(rows)
    predicted=[]
    for row in rows:
        if row['split']!='validation':
            continue
        matches=support[row['target']]
        same_phase=[r for r in matches if r['phase']==row['phase']] or matches
        prior=np.mean([center(r['label']) for r in same_phase],axis=0)
        means=[color[r['id']][inside(coord,r['label'])].mean(0) for r in matches]
        rgb=np.stack(means)
        mean_dino=np.stack([patch[r['id']][inside(coord,r['label'])].mean(0) for r in matches])
        mean_dino/=np.maximum(np.linalg.norm(mean_dino,axis=-1,keepdims=True),1e-6)
        color_error=np.linalg.norm(color[row['id']][:,None]-rgb[None],axis=-1).min(axis=-1)
        dino_score=(patch[row['id']] @ mean_dino.T).max(axis=-1)
        centres={'phase_prior':prior.tolist(),'color_template':coord[color_error.argmin()].tolist(),
                 'dino_template':coord[dino_score.argmax()].tolist()}
        predicted.append(dict(**row,centres=centres,top_cosine=float(dino_score.max()),
                              positive_templates=[r['id'] for r in matches]))
    return predicted


def run():
    hardware=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p=json.loads(PLAN.read_text()); f=checked_frames()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/k)==v for k,v in p['source_sha256'].items()) and f['identity_sha256']==p['frames']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}'
    out.mkdir()
    patch,color=embeddings(original_rgbs(f['records']))
    rows=find_centres(p['rows'],patch,color)
    write(out/'completed.json',dict(utc=now(),node=hardware['NodeList'],job=job,plan=p['identity_sha256'],
                actual_images=len(patch),source_labels=sha(LABELS),rows=rows,encoder_frozen=True,
                new_policy_updates=0,new_policy_rollouts=0,Plus_images_read=0))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--freeze',action='store_true')
    assert grid()[0].tolist()==[4.,4.] and grid()[-1].tolist()==[252.,252.]
    freeze() if cli.parse_args().freeze else run()

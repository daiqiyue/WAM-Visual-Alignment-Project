"""Refit a role-agnostic phase refresh on clean visual evidence."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import softmax

from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS, fit, predict
from . import fit as previous
from .plan import HERE, PLAN, read, sha, write


LOCK = HERE/'shared_fit_execution.json'
METHODS = ('initial','late_frozen','shared_without_task','shared_all_train')
CENTER = len(OFFSETS)//2
PRIOR = softmax(-np.square(OFFSETS[:,:2]).sum(axis=1)/(2*.015**2))


def freeze():
    assert not LOCK.exists()
    base=read(previous.FIT_LOCK)
    assert all(sha(Path(p))==h for p,h in base['sources'].items())
    paths=(Path(__file__), HERE/'SHARED.sbatch',HERE/'shared_readout_protocol.md',previous.FIT_LOCK)
    write(LOCK,dict(sources={str(p):sha(p) for p in paths}, plus_training_inputs=0,
                    training_split='registered original clean phase pairs',
                    controls=list(METHODS), excluded_scope='whole task from shared ranking only'))
    print('Frozen shared phase-readout comparison',sha(LOCK),flush=True)


def evidence(row, item):
    assert not item['fixed']
    late=row['current'].reshape(-1,2,32)
    first=(row['current']-row['difference']).reshape(-1,2,32)
    frozen=np.asarray(item['dino']['weights'])/np.asarray(item['dino']['scale'])
    frozen=frozen.reshape(2,32)
    initial_scores=np.einsum('pvd,vd->pv',first,frozen)
    late_scores=np.einsum('pvd,vd->pv',late,frozen)
    anchor=first[CENTER]
    correlation=np.einsum('pvd,vd->pv',late,anchor)
    scale=np.linalg.norm(late,axis=2)*np.linalg.norm(anchor,axis=1)
    cosine=np.divide(correlation,scale,out=np.zeros_like(correlation),where=scale>1e-8)
    return np.column_stack((initial_scores,late_scores,cosine))


def shared_fit(train):
    x=np.stack([r['change_evidence'] for r in train])
    y=np.stack([r['label'] for r in train])
    return fit(x,y,PRIOR)


def score(row, specific, general):
    x=row['change_evidence']
    late_logit=x[:,2:4].sum(1)
    frozen=softmax(late_logit+np.log(PRIOR))@row['grid']
    estimates=dict(initial=row['initial'],late_frozen=frozen,
                   shared_without_task=predict(x,PRIOR,specific)@row['grid'],
                   shared_all_train=predict(x,PRIOR,general)@row['grid'])
    label=np.asarray(row['xyz'])
    return dict(episode=row['episode'],task=row['task'],target=row['target'],frame=row['frame'],
                target_xyz=label.tolist(),predictions={k:v.tolist() for k,v in estimates.items()},
                error_xy_cm={k:float(100*np.linalg.norm(v[:2]-label[:2])) for k,v in estimates.items()})


def run():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup

    source=read(LOCK)
    assert all(sha(Path(p))==v for p,v in source['sources'].items())
    base=read(previous.FIT_LOCK)
    assert all(sha(Path(p))==v for p,v in base['sources'].items())
    alloc=setup()
    out=HERE/f"shared_GPU_{alloc['JobId']}"
    out.mkdir()
    samples=read(PLAN)
    registered=samples['registered']
    vision,calibration=Vision(),load_calibration()
    scene=read(previous.SCENE/'models.json')
    items={(int(t),v['name']):v for t, data in scene.items() for v in data}
    train,train_hashes,bytes_train=previous.collect([r for r in registered if r['split']=='train'],vision,calibration,scene)
    assert len(train)==samples['summary']['train']['examples']
    for r in train:
        r['change_evidence']=evidence(r,items[r['task'],r['target']])
    tasks=sorted({r['task'] for r in registered if r['split']=='validation'})
    folds={t:shared_fit([r for r in train if r['task']!=t]) for t in tasks}
    pooled=shared_fit(train)
    p=out/'models.json'
    write(p,dict(lock=sha(LOCK),train_examples=len(train),leave_task_out={str(t):v for t,v in folds.items()},
                 pooled=pooled,prior=PRIOR.tolist()))
    validation,validation_hashes,bytes_val=previous.collect([r for r in registered if r['split']=='validation'],vision,calibration,scene)
    assert len(validation)==samples['summary']['validation']['examples'] and train_hashes.keys().isdisjoint(validation_hashes)
    rows=[]
    for r in validation:
        r['change_evidence']=evidence(r,items[r['task'],r['target']])
        rows.append(score(r,folds[r['task']],pooled))
    summary={m:dict(mean_cm=float(np.mean([r['error_xy_cm'][m] for r in rows])),
                    misses_over_2cm=sum(r['error_xy_cm'][m]>2 for r in rows),
                    beats_initial=sum(r['error_xy_cm'][m]<r['error_xy_cm']['initial'] for r in rows))
             for m in METHODS}
    frames=out/'frame_hashes.json'
    write(frames,dict(train=train_hashes,validation=validation_hashes))
    write(out/'verified.json',dict(lock=sha(LOCK),models_sha256=sha(p),frames_sha256=sha(frames),
                                   rows=rows,summary=summary,plus_training_inputs=0,new_policy_rollouts=0,
                                   raw_input_bytes=dict(train=bytes_train,validation=bytes_val)))
    print(summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('mode',choices=('freeze','run'))
    freeze() if cli.parse_args().mode=='freeze' else run()

"""Apply the qualified clean silhouette boundary objective to native policy memory."""

import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v177_cross_view_action_alignment.production import native,schedule
from v204_local_foreground_alignment import data,extract,fit


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
SHORT=512
ARMS=('matched_native','local_foreground')


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    launch=read(data.BASE/'validation_qualified_retry.json')
    slurm_done(launch['audit'])
    prior=data.checked()
    summary=data.BASE/'verified.json'
    verified=read(summary)
    model=data.BASE/'frozen_readout.npz'
    assert verified['plan']==prior['identity_sha256'] and verified['original_clean_only']
    assert verified['qualify_gradient'] and sha(model)==verified['frozen_readout_sha256']
    assert all(sha(f)==h for f,h in verified['verified_sources'].items())
    history=read(native.HISTORICAL)
    assert prior['checkpoint_sha256']==history['initial_native_5k_sha256']
    calibration={}
    for r in prior['rows']['train']:
        if set(r['pairs'])=={'0','1'}:
            w=r['window'];key=w['task_index']
            if key not in calibration or digest([206,w])<digest([206,calibration[key]['window']]):
                calibration[key]=r
    assert len(calibration)>=8
    selected=schedule(history,prior['rows']['train'])[:SHORT]
    assert len(selected)==SHORT and sum(r['label'] is not None for r in selected)==SHORT//4
    refs=(Path(__file__),BASE/'TRAIN_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',BASE/'audit.py',data.PLAN,summary,model,
          Path(data.__file__),Path(extract.__file__),Path(fit.__file__),native.HISTORICAL,Path(native.__file__))
    plan=dict(utc=now(),original_clean_only=True,base_sha=prior['checkpoint_sha256'],matched_schedule=selected,
              calibration=list(calibration.values()),validation=native.native_plan()['validation_indices'],
              masks_plan=str(data.PLAN),readout=str(model),fit_result=str(summary),
              absolute_gradient_fraction=.15,sources={str(f):sha(f) for f in refs})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('CALIBRATION_TASKS',sorted(calibration),flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def seed(row):
    w=row['window']
    return 176000+10000*w['episode_index']+w['frame']


def margins(memory,row,projection,coefs):
    import torch

    features=extract.grids(memory,projection)
    geom,visual=coefs
    task=row['window']['task_index']
    scores,weights=[],[]
    for view,values in row['pairs'].items():
        camera=int(view)
        p=np.asarray(values)
        i,j=p[:,:2].astype(np.int64).T
        q=np.full(len(i),task)
        v=np.full(len(i),camera)
        design=torch.as_tensor(fit.geometry(q,v,i,j),device=memory.device,dtype=torch.float32)
        pos,neg=torch.as_tensor(p[:,:2],device=memory.device,dtype=torch.long).unbind(dim=-1)
        scores.append(design@geom+(features[camera,pos]-features[camera,neg])@visual)
        weights.append(torch.as_tensor(p[:,2],device=memory.device,dtype=torch.float32))
    return torch.cat(scores),torch.cat(weights)


def loss(memory,item,row,unused,projection,head):
    import torch.nn.functional as F

    values,weight=margins(memory,row,projection,head)
    return (F.softplus(-values)*weight).sum()/weight.sum()


def direct_current(gradient):
    fields=gradient.reshape(2,14,2,14,2048)
    assert not bool(fields[1].any()) and bool(fields[0].any())


def validate(runtime,p,labels,projection,head):
    import torch

    runtime.model.eval()
    ds=native.Windows('validation')
    actions,boundaries=[],[]
    with torch.no_grad():
        for index in p['validation']:
            item=ds.get(index)
            action=native.normalized_actions(runtime.predict_action(item['current'],168000+index),runtime.adapter.stats)
            error=np.abs(action[:,:6]-item['actions'][:,:6])
            mask=item['action_mask'][:,:6].astype(bool)
            actions.append(dict(key=item['key'],mae=float(error[mask].mean()),early=float(error[:4][mask[:4]].mean())))
        for idx,row in enumerate(labels):
            item=ds.at(row['window'])
            memory=native.current(runtime,item,seed(row))
            if idx==0:
                native.assert_reader(runtime,item,seed(row),memory)
            value,w=margins(memory,row,projection,head)
            value=value.cpu().numpy().astype(np.float64)
            w=w.cpu().numpy().astype(np.float64)
            boundaries.append(dict(window=row['window'],pair_total=len(w),area=float(w.sum()),
                  rank_mass=float(w@np.where(value==0,.5,value>0)),
                  penalty_mass=float(w@np.logaddexp(0,-value))))
    return dict(action=actions, action_mae=mean(x['mae'] for x in actions),
                first_four=mean(x['early'] for x in actions), boundaries=boundaries)


def run():
    import torch
    from v92_checkpoint_io.checkpoint import load

    placement=allocation()
    native.assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    source=read(p['masks_plan'])
    labels=source['rows']['validation']
    runtime=native.restore(out/'runtime',native.native_plan())
    origin,point=native.pinned_model('none')
    opt=native.optimizer(runtime)
    assert point['sha256']==p['base_sha'] and load(point['receipt'],runtime,origin,opt)['step']==5000 and runtime.teacher is None
    digest0=native.fingerprint(runtime.model)
    projection=torch.randn((2048,data.DIM),generator=torch.Generator().manual_seed(data.SEED)).cuda()/data.DIM**.5
    with np.load(p['readout'],allow_pickle=False) as paper:
        coefficients=torch.as_tensor(paper['coefficients'],device='cuda',dtype=torch.float32)
    head=(coefficients[:-data.DIM],coefficients[-data.DIM:])
    before=validate(runtime,p,labels,projection,head)
    with patch.multiple(native,auxiliary=loss,seed=seed,assert_current=direct_current):
        alpha,calibration=native.calibrate(runtime,p['calibration'],None,projection,head)
        assert alpha>0 and native.fingerprint(runtime.model)==digest0
        write(out/'initial.json',dict(validation=before,weight=alpha,calibration=calibration,fingerprint=digest0))
        results={}
        for arm in ARMS:
            assert load(point['receipt'],runtime,origin,opt)['step']==5000 and native.fingerprint(runtime.model)==digest0
            ds=native.Windows('train')
            trace=out/f'{arm}_updates.jsonl'
            gradient=None
            with trace.open('x',buffering=1) as handle:
                for spec in p['matched_schedule']:
                    record=native.update(runtime,opt,ds,spec,alpha if arm=='local_foreground' else 0.,
                                         None,projection,head,gradient is None)
                    gradient=gradient or record['gradient']
                    if arm=='matched_native':
                        assert {k:record[k] for k in ('key','action','video')}==spec['reference']
                    handle.write(json.dumps(record)+'\n')
                    if record['step']%64==0:
                        print('FOREGROUND_ACTUAL_UPDATES',arm,record['step'],flush=True)
            final=validate(runtime,p,labels,projection,head)
            with patch.object(native.recovery,'UPDATES',SHORT):
                restoration=native.recovery.roundtrip(runtime,opt,ds,p)
            results[arm]=dict(validation=final,recovery=restoration,gradient=gradient,updates=SHORT,trace_sha256=sha(trace),
                              fingerprint=native.fingerprint(runtime.model))
            write(out/f'{arm}_completed.json',results[arm])
    write(out/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=placement['NodeList'],plan=p['identity_sha256'],
                initial_sha256=sha(out/'initial.json'),arms=results,original_clean_only=True,
                original_inference_interface=True,shared_writes=0,new_rollouts=0))


if __name__=='__main__':
    prepare() if sys.argv[1:]==['--prepare'] else run()

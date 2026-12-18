"""Train and recover a native policy with the qualified full-grid wrist loss."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from v33.common import SHARED,digest,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe,submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v128_clean_motion_prior.retrieval import pose
from v177_cross_view_action_alignment import production as core
from v178_dense_cross_view_retrieval import probe as dense
from v179_dense_wrist_alignment import qualify as engineering

BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v180_dense_wrist_policy'
ARM='dense_wrist_geometry_visual_alignment'
LAST=core.LAST
EVAL_BYTES=core.EVAL_BYTES
read=core.read
native=core.native


def capacity():
    base=core.previous_capacity()
    own={part:max(0,limit-core.used_bytes(ASSETS/part)) for part,limit in (('training',core.TRAIN_BYTES),('evaluation',EVAL_BYTES))}
    requested=base['projected_bytes']+sum(own.values())
    return dict(utc=now(),cap=base['cap'],projected_bytes=requested,admitted=requested<=base['cap'],prior=base,own=own)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==v for f,v in p['sources'].items())
    return p


def geometry_context(proprio, label):
    task=label['window']['task_index']
    state=np.r_[1.,pose(proprio[None])[0],np.eye(10)[task]]
    centers=(np.asarray(label['centers'])[:,0]+.5)/256.
    return np.stack([np.outer(state,np.r_[1.,xy]).ravel() for xy in centers])


def coefficients(source):
    parameters=source['geometry']
    mu,sigma,intercept,w=(np.asarray(parameters[k],dtype=float) for k in ('mean','scale','intercept','weights'))
    assert mu.shape==sigma.shape==(75,) and intercept.shape==(2,) and w.shape==(75,2)
    assert np.isfinite(mu).all() and np.isfinite(sigma).all() and np.isfinite(intercept).all() and np.isfinite(w).all()
    assert np.all(sigma>=.015)
    return mu,sigma,intercept,w


def geometry_prediction(context, fitted):
    mu,sigma,intercept,w=fitted
    return np.clip(intercept+((context-mu)/sigma)@w,0.,1.)


def admit():
    native.assert_training_allowed(); assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/'submission.json').exists()
        fixed=engineering.BASE/'verified.json'; proof=read(fixed); plan=read(engineering.PLAN)
        output=engineering.BASE/f"GPU_{proof['job']}"/'completed.json'; data=read(output)
        assert observe(proof['job'])==('COMPLETED','0:0') and sha(output)==proof['audit_source_sha256']
        assert data['plan']==plan['identity_sha256'] and data['weights_unchanged'] and proof['direct_wrist_only']
        assert proof['samples']==6 and proof['training_updates']==proof['new_rollouts']==0 and min(proof['video_lora_range'])>0
        assert len({g['window']['task_index'] for g in data['gradients']})==6 and proof['calibration']==data['calibration']>0
        coefficients(data)
        transform=np.asarray(data['transform']); assert transform.shape==(64,64) and np.allclose(transform.T@transform,np.eye(64),atol=1e-8)
        supervisor=OUT/'frozen_supervisor.json'
        write(supervisor,dict(**data,projection_seed=17601,source_sha256=sha(output)))
        positions=read(plan['locked_source']);history=read(native.HISTORICAL);cases,protocol=reference.checked()
        assert history['training_clean_only'] and positions['original_clean_only'] and history['protocol']==protocol['identity_sha256']
        inputs=(Path(__file__),BASE/'development.py',BASE/'TRAIN_GPU.sbatch',Path(core.__file__),native.HISTORICAL,
                engineering.PLAN,fixed,output,supervisor,reference.MANIFEST,Path(plan['locked_source']),Path(engineering.__file__))
        p=dict(utc=now(),matched_schedule=core.schedule(history,positions['rows']['train']),base_sha=history['initial_native_5k_sha256'],
               control=history['control'],supervisor=str(supervisor),clean_pairs=str(plan['locked_source']),validation=native.native_plan()['validation_indices'],
               cases=cases['case_ids'],protocol=protocol['identity_sha256'],original_clean_only=True,
               sources={str(f):sha(f) for f in inputs})
        with storage_snapshot_lock():
            space=capacity();write(OUT/'capacity_at_admission.json',space)
            if not space['admitted']:
                write(OUT/'admission.json',dict(status='capacity_not_admitted',use=space['projected_bytes']));return
            p['identity_sha256']=digest(p);write(PLAN,p)
            job=submit([str(BASE/'TRAIN_GPU.sbatch')]);assert job
            write(OUT/'submission.json',dict(utc=now(),training_job=job,plan=p['identity_sha256']))


def auxiliary(memory,item,row,names,projection,head,*,geometry):
    import torch

    context=geometry_context(item['current'].proprio,row)
    center=torch.as_tensor(geometry_prediction(context,geometry),device=memory.device,dtype=torch.float32)
    return engineering.loss(memory,row['centers'],projection,head,center)


def validate(policy,p,labels,projection,target,*,geometry):
    import torch

    ds=native.Windows('validation'); rows=[]; locations=[];policy.model.eval()
    alignment=target.cpu().numpy()
    with torch.no_grad():
        for i in p['validation']:
            item=ds.get(i); a=native.normalized_actions(policy.predict_action(item['current'],168000+i),policy.adapter.stats)
            error=np.abs(a[:,:6]-item['actions'][:,:6]);mask=item['action_mask'][:,:6].astype(bool)
            rows.append(dict(key=item['key'],mae=float(error[mask].mean()),first_four=float(error[:4][mask[:4]].mean())))
        for j, label in enumerate(labels):
            context,q,unused,grid=dense.readout_inputs(policy,ds,label,projection,train=False,verify_reader=j==0)
            assert unused is None
            guess=geometry_prediction(context,geometry)
            visual=(dense.prior.normalize(q)@alignment)@dense.prior.normalize(grid).T
            centers=dense.choose(guess,visual)
            truth=(np.asarray(label['centers'])[:,1]+.5)/256.
            px=np.linalg.norm(centers-truth,axis=1)*256.
            locations.append(dict(window=label['window'],errors_px=px.tolist(),prediction=centers.tolist()))
    return dict(action=rows,motion=locations,action_mae=mean(r['mae'] for r in rows),first_four=mean(r['first_four'] for r in rows),
                clean_correspondence_accuracy=mean(v<=256/14 for r in locations for v in r['errors_px']))


def train():
    from functools import partial

    p=checked(); fixed=read(p['supervisor']); fit=coefficients(fixed)
    def calibrated(_policy,_train,_projection,_target):
        ratios=[g['action_to_aux_ratio'] for g in fixed['gradients']]
        assert len(ratios)==6 and min(ratios)>0
        return fixed['calibration'],ratios
    measured_capacity=capacity
    with patch.multiple(core,BASE=BASE,OUT=OUT,PLAN=PLAN,ASSETS=ASSETS,checked=checked,capacity=measured_capacity,
                        auxiliary=partial(auxiliary,geometry=fit),direct_wrist_only=engineering.direct_wrist,
                        calibrate=calibrated,validate=partial(validate,geometry=fit)):
        core.train()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');train() if parser.parse_args().train else admit()

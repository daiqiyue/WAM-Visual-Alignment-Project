"""Matched native-policy qualification for frozen joint action-response supervision."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v195_clean_action_response import screen as physical
from v197_visual_control_interaction import audit as input_data, model


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
READOUT=BASE/'frozen_readout.json'
HISTORICAL=BASE.parent/'v173_full_motion_alignment/production/plan.json'
RESIDUAL=BASE.parent/'v199_visual_response_residual/verified.json'
STEPS=128
ARMS=('matched_native','joint_response')


def key(row):
    w=row['window']
    return f"{w['episode_index']}:{w['frame']}:{row['object']}"


def seed(row):
    w=row['window']
    return 196000+10000*w['episode_index']+w['frame']


def freeze(array):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists() and not READOUT.exists()
    evidence=physical.read(RESIDUAL)
    assert evidence['only_original_clean'] and evidence['new_rollouts']==evidence['policy_updates']==0
    # The additive residual did not qualify. This is the independently measured joint model.
    joint=evidence['scores']['joint_visual']
    assert joint['moving']['contrast']['state_only']['episode_bootstrap_95_m'][1]<0
    assert joint['static']['contrast']['state_only']['delta_m']<=0
    source=physical.read(physical.SOURCE)
    _,train,test,proofs=input_data.load_inputs(array)
    t,q=model.designs(train,test,train['actions'],test['actions'],use_visual=True,interaction_source='state')
    episodes=np.asarray([w[0] for w in train['keys']]); mean,scale,weights=model.fit_response(t,train['target'],episodes)
    expected=model.predict((mean,scale,weights),q)
    np.testing.assert_allclose(expected,np.asarray(evidence['predicted']['joint_visual']),rtol=0,atol=1e-10)
    begin=train['state'].shape[1]+model.compact_commands(train['actions']).shape[1]
    columns=slice(begin,begin+model.VISUAL_DIM)
    np.testing.assert_array_equal(t[:,columns],train['visual'])
    np.testing.assert_array_equal(q[:,columns],test['visual'])
    video_weights=weights[1:][columns]/scale[columns,None]
    data={}
    for phase,x,d in (('train',t,train),('validation',q,test)):
        bias=model.predict((mean,scale,weights),x)-d['visual']@video_weights
        keys=[key(r) for r in source['rows'][phase]]
        assert len(set(keys))==len(keys)==len(x)
        data[phase]={k:row.tolist() for k,row in zip(keys,bias,strict=True)}
    paths=(Path(__file__),BASE/'RUN_GPU.sbatch',BASE/'PREPARE_CPU.sbatch',BASE/'audit.py',BASE/'VERIFY_CPU.sbatch',
           RESIDUAL,HISTORICAL,physical.SOURCE,input_data.PLAN)
    history=physical.read(HISTORICAL)
    assert history['original_clean_only'] and len(history['matched_schedule'])==5000
    rows=history['matched_schedule'][:STEPS]
    assert [r['index'] for r in rows]==list(range(5000,5000+STEPS))
    assert all(r['window']['split']=='train' for r in rows)
    assert sum(r['label'] is not None for r in rows)==32
    calibrate=[]
    for moving in (False,True):
        for task in range(10):
            possible=[r for r in source['rows']['train'] if r['moves']==moving and r['window']['task_index']==task]
            if possible:
                calibrate.append(min(possible,key=lambda row:digest(['v200_gradient',key(row)])))
    assert len(calibrate)==20
    write(READOUT,dict(utc=now(),trained_only_original_clean=True,weights=video_weights.tolist(),bias=data,
                       reproduces_joint_reference=True,sources=proofs,episode_coverage=len(set(episodes))))
    p=dict(utc=now(), original_clean_only=True,validation=history['validation'],readout_sha256=sha(READOUT),
           source_array=array,base_5k_sha256=history['base_5k_sha256'],schedule=rows,calibration=calibrate,
           scope='128 fixed updates each; full original validation; no persisted policy checkpoint or rollout',
           baseline_and_aux_identical_data=True,
           sources={str(f):sha(f) for f in (*paths,READOUT)})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('frozen joint readout and 128 matched updates',flush=True)


def projection_pool(memory,projection):
    import torch
    from v66_arps.state import current_camera_tokens

    grid=current_camera_tokens(memory).reshape(2,14,14,2048).float()
    pooled=grid.reshape(2,2,7,2,7,2048).mean(dim=(2,4)).reshape(8,2048)
    return (torch.nn.functional.layer_norm(pooled,(2048,)) @ projection).flatten()


def prediction(memory,item,row,unused_names,projection,head):
    weights,bias=head
    return bias[item['split']][key(row)]+projection_pool(memory,projection)@weights


def checked():
    p=physical.read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def run():
    import torch
    from v92_checkpoint_io.checkpoint import load
    from v168_clean_object_motion_alignment import qualify as native
    from v173_full_motion_alignment.production import compare_clean

    machine=allocation(); native.assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); raw=physical.read(READOUT); assert raw['trained_only_original_clean']
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    model_rt=native.restore(out/'runtime',native.native_plan())
    base,checkpoint=native.pinned_model('none')
    assert checkpoint['sha256']==p['base_5k_sha256'] and model_rt.teacher is None
    opt=native.optimizer(model_rt)
    starting=load(checkpoint['receipt'],model_rt,base,opt)
    assert starting['step']==5000
    del starting
    initial=native.fingerprint(model_rt.model)
    heads=(torch.as_tensor(raw['weights'],device='cuda',dtype=torch.float32),
           {split:{k:torch.as_tensor(v,device='cuda',dtype=torch.float32) for k,v in offsets.items()}
            for split,offsets in raw['bias'].items()})
    projection=(torch.randn(2048,16,generator=torch.Generator().manual_seed(19600))/2048**.5).cuda()
    labels=physical.read(physical.SOURCE)['rows']['validation']
    expected=physical.read(RESIDUAL)['predicted']['joint_visual']
    cards={}
    with patch.multiple(native,prediction=prediction,seed=seed):
        validation=native.validate(model_rt,p,labels,None,projection,heads)
        deviation=float(np.max(np.abs(np.asarray([r['predicted'] for r in validation['motion']])-expected)))
        assert deviation<2e-6,deviation
        weight,ratios=native.calibrate(model_rt,p['calibration'],None,projection,heads)
        assert weight>0 and native.fingerprint(model_rt.model)==initial
        write(out/'initial.json',dict(max_reference_prediction_error=deviation,gradient_ratios=ratios,weight=weight,
               baseline_5k_digest=initial,actual_clean_draws=len(labels),plan=p['identity_sha256']))
        for arm in ARMS:
            assert load(checkpoint['receipt'],model_rt,base,opt)['step']==5000
            assert native.fingerprint(model_rt.model)==initial
            ds=native.Windows('train'); gradient=None
            path=out/f'{arm}_updates.jsonl'
            with path.open('x',buffering=1) as trace:
                for row in p['schedule']:
                    step=native.update(model_rt,opt,ds,row,weight if arm=='joint_response' else 0.,None,projection,heads,gradient is None)
                    gradient=gradient or step['gradient']
                    if arm=='matched_native':
                        assert {k:step[k] for k in ('key','action','video')}==row['reference']
                    trace.write(json.dumps(step)+'\n')
                    if step['step']%16==0 or step['step']==5000+STEPS:
                        print(arm,step['step'],flush=True)
            checked_validation=native.validate(model_rt,p,labels,None,projection,heads)
            with patch.object(native.recovery,'UPDATES',STEPS):
                restore=native.recovery.roundtrip(model_rt,opt,ds,p)
            cards[arm]=dict(validation=checked_validation,gradient=gradient,recovery=restore,trace_sha256=sha(path),
                            weight_hash=native.fingerprint(model_rt.model),updates=STEPS)
            write(out/f'{arm}_completed.json',cards[arm])
    assert cards['matched_native']['gradient'] is None and cards['joint_response']['gradient']['video_lora_gradient']>0
    assert cards['matched_native']['weight_hash']!=cards['joint_response']['weight_hash']
    results=compare_clean(*(cards[arm]['validation'] for arm in ARMS))
    write(out/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=machine['NodeList'],plan=p['identity_sha256'],
          experiment=results,arms=cards,only_original_clean=True,policy_deployment_unchanged=True,
          actual_training_updates=2*STEPS,shared_writes=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--prepare-array'); args=cli.parse_args()
    freeze(args.prepare_array) if args.prepare_array else run()

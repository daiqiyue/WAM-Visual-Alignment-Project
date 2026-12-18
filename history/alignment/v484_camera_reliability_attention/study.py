"""Route native action attention by clean-calibrated exterior camera detail."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from v33.common import allocation, digest, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v263_wrist_mass_preserving.attention import local_probabilities, residual
from v273_wrist_region_action_causality import diagnose as reader
from v395_causal_sensor_history.action_readback import error
from v482_motion_compensated_sensor import study as history
from v483_clean_edge_restoration import probe as edges


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
BASE = edges.ROOT / 'verified_pixels.json'
ARMS = ('native','less_external','less_wrist')
read = history.read


def offsets(device, gain, wrist):
    layout=torch.zeros((14,2,14),dtype=torch.float32,device=device)
    layout[:,int(wrist),:]=np.log1p(-.5*gain/.8)
    return layout.flatten()


@contextmanager
def apply(runtime, bias):
    blocks=runtime.model.action_model.native.model.transformer_blocks
    current=torch.arange(392,device=bias.device)
    trace, handles = [], []
    def add(module,args,kwargs,original,index):
        hidden,=args
        assert kwargs.get('attention_mask') is None
        adjustment=residual(module,hidden,kwargs['encoder_hidden_states'],bias,current)
        assert adjustment.shape==original.shape
        trace.append(index)
        return (original.float()+adjustment).to(original.dtype)
    try:
        for i in range(8):
            attn=blocks[2*i].attn1
            assert attn.processor.__class__.__name__=='AttnProcessor2_0'
            handles.append(attn.register_forward_hook(lambda m,a,k,y,idx=i:add(m,a,k,y,idx),with_kwargs=True))
        yield trace
    finally:
        for handle in handles:
            handle.remove()


def fixture():
    layout=torch.arange(784).reshape(2,14,2,14)
    cause=layout[0,:,0,:].flatten()
    control=layout[0,:,1,:].flatten()
    logits=torch.zeros((1,1,1,784))
    indices=torch.arange(392)
    bias=offsets('cpu',.8,False)
    assert not bias[control].any() and torch.equal(torch.sort(bias).values,torch.sort(offsets('cpu',.8,True)).values)
    old,new=local_probabilities(logits,indices,bias)
    torch.testing.assert_close(old.sum(),new.sum(),atol=1e-7,rtol=0)
    torch.testing.assert_close(new[...,cause].sum(),torch.tensor(1/6),atol=1e-7,rtol=0)
    torch.testing.assert_close(new[...,control].sum(),torch.tensor(1/3),atol=1e-7,rtol=0)


def freeze():
    assert not PLAN.exists()
    torch.set_num_threads(1)
    fixture()
    candidate, prior = read(BASE), history.checked()
    evidence=read(edges.CAL)
    assert sha(edges.CAL)==candidate['calibration_sha256']
    assert evidence['plan']==candidate['plan'] and not candidate['eligible_for_actions']
    assert evidence['plus_fit_inputs']==evidence['optimizer_updates']==0
    assert {r['episode'] for r in evidence['train']}==set(prior['fit_episodes'])
    files=(Path(__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',edges.CAL,edges.PLAN,Path(edges.__file__),BASE,
           history.PLAN,Path(history.__file__),history.HELD,history.SENSOR,Path(reader.__file__),
           Path(residual.__code__.co_filename))
    plan=dict(sources={str(path):sha(path) for path in files},arms=ARMS,cohorts=prior['sensor_jobs'],steps=prior['steps'],
              gate='First-four sensor XYZ RMS must improve >=5% against native and be better than the opposite-camera control; clean first-four MAE must not grow >3%, with no extra sensor gripper errors.',
              policy='Only the exterior camera robust edge score and current instruction are used. At most halve the affected current camera read odds. Reassign mass only within both current cameras; keep future masses and original RGB.',
              opposite_control='Use the same gain to discount the wrist, with exactly the same current-slot budget.',
              optimizer_updates=0,scored_rollouts=0,plus_fit_inputs=0)
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('CAMERA_RELIABILITY_ACTION_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


def predict(runtime, observation, seed, rules):
    score=edges.detail(observation.image)
    rule=rules[observation.instruction]
    lower=np.asarray(rule['lower'])
    scale=np.maximum(np.asarray(rule['median'])-lower,.08)
    gain=float(np.clip((lower-score)/scale,0.,.8).max())
    memory=reader.memory(runtime,observation,seed)
    native=reader.action(runtime,observation,seed,memory)
    if gain==0:
        return dict.fromkeys(ARMS,native), gain, [0,0]
    result={'native':native}
    counts=[]
    for wrist, name in enumerate(ARMS[1:]):
        bias=offsets('cuda',gain,bool(wrist))
        with apply(runtime,bias) as trace:
            result[name]=reader.action(runtime,observation,seed,memory)
        assert trace==list(range(8))*4
        counts.append(len(trace))
    return result,gain,counts


def sensor(runtime, lane, p, rules):
    from wrappers.models import CurrentObservation

    old, sources = history.history.checked()['cases'], history.checked()['captures']
    rows=[]
    for case in p['cohorts'][lane]:
        prior=old[case]
        capture=sources[case]['receipt']
        assert sha(prior['actions'])==prior['actions_sha256']==capture['archive_actions_sha256']
        assert sha(capture['pixel_receipt'])==capture['pixel_receipt_sha256']
        instruction=read(prior['case']['canonical_start_reference'])['instruction']
        executed=np.load(prior['actions'],allow_pickle=False)
        windows=[]
        with np.load(capture['pixel_receipt'],allow_pickle=False) as pack:
            for step in p['steps']:
                raw,noisy,wrist,pose=(pack[f'{key}_{step}'] for key in ('raw','distorted','wrist','proprio'))
                seed=history.split_case(prior)+step//8
                clean=CurrentObservation(raw,wrist,pose,instruction)
                observed=CurrentObservation(noisy,wrist,pose,instruction)
                result,gain,calls=predict(runtime,observed,seed,rules)
                reference=runtime.predict_action(clean,seed)
                want=executed[step:step+8].copy()
                want[:,6]=want[:,6]<0
                np.testing.assert_array_equal(want,result['native'])
                windows.append(dict(step=step,seed=seed,gain=gain,projection_calls=calls,
                                    native_sha256=array_hash(want),reference_sha256=array_hash(reference),error={
                        name:dict(xyz_rot=error(value,reference),grip=int((value[:4,6]!=reference[:4,6]).sum()))
                        for name,value in result.items()}))
        rows.append(dict(case=case,task=capture['task'],noise=capture['noise'],windows=windows))
        if len(rows)%5==0:
            print('CAMERA_RELIABILITY_SENSOR',lane,len(rows),flush=True)
    return rows


def held(runtime, rules):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses

    fixed=read(history.HELD)['rows']
    data=Windows('validation')
    rows=[]
    for original in fixed:
        item=data.get(original['index'])
        assert item['episode_index']==original['episode'] and item['split']=='validation'
        actions,gain,calls=predict(runtime,item['current'],168000+original['index'],rules)
        errors={name:losses(runtime,value,item) for name,value in actions.items()}
        assert errors['native']==original['base']
        rows.append(dict(index=original['index'],episode=original['episode'],gain=gain,calls=calls,errors=errors))
        if len(rows)%40==0:
            print('CAMERA_RELIABILITY_HELD',len(rows),flush=True)
    return rows


@torch.no_grad()
def gpu(lane):
    from v390_directional_camera_attention import screen as base

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)
    p=checked()
    output=ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    old,gallery=base.checked(),base.gallery.checked()
    model=base.native.restored(output,old,gallery['source_checkpoint'],gallery)
    stamp=base.FrozenCheckpointFingerprint()
    before=stamp(model.model)
    assert before==gallery['source_checkpoint']['fingerprint']
    model.model.eval().requires_grad_(False)
    rules=read(edges.CAL)['rules']
    rows=held(model,rules) if lane=='held' else sensor(model,lane,p,rules)
    assert stamp(model.model)==before
    write(output/'completed.json',dict(lane=lane,plan=p['identity_sha256'],checkpoint=old['checkpoint'],rows=rows,
                                       optimizer_updates=0,new_scored_rollouts=0))


def audit(jobs):
    p=checked()
    files, rows, validation = {}, [], []
    for lane,job in zip(('0','1','held'),jobs,strict=True):
        slurm_done(job)
        source=ROOT/f'GPU_{job}/completed.json'
        payload=read(source)
        assert payload['lane']==lane and payload['plan']==p['identity_sha256']
        assert payload['optimizer_updates']==payload['new_scored_rollouts']==0
        files[str(source)]=sha(source)
        if lane=='held':
            validation=payload['rows']
        else:
            assert [r['case'] for r in payload['rows']]==p['cohorts'][lane]
            rows.extend(payload['rows'])
    assert len(rows)==40 and len(validation)==142 and len({r['episode'] for r in validation})==71
    old=history.history.checked()['cases']
    for case in rows:
        assert [w['step'] for w in case['windows']]==p['steps']
        r=old[case['case']]
        assert sha(r['actions'])==r['actions_sha256']
        commands=np.load(r['actions'],allow_pickle=False)
        for w in case['windows']:
            step=w['step']
            expected=commands[step:step+8].copy()
            expected[:,6]=expected[:,6]<0
            assert w['seed']==history.split_case(r)+step//8 and w['native_sha256']==array_hash(expected)
            assert w['projection_calls']==([32,32] if w['gain'] else [0,0])
    references=read(history.HELD)['rows']
    assert all(r['errors']['native']==old['base'] for r,old in zip(validation,references,strict=True))
    windows=[w for case in rows for w in case['windows']]
    table={name:dict(xyz_rot=np.mean([w['error'][name]['xyz_rot'] for w in windows],axis=0).tolist(),
                     grip=sum(w['error'][name]['grip'] for w in windows),
                     held=np.mean([r['errors'][name] for r in validation],axis=0).tolist()) for name in ARMS}
    native,candidate,control=(table[name] for name in ARMS)
    eligible=(candidate['xyz_rot'][0]<=.95*native['xyz_rot'][0] and candidate['xyz_rot'][0]<control['xyz_rot'][0]
              and candidate['grip']<=native['grip'] and candidate['held'][1]<=1.03*native['held'][1])
    path=ROOT/'verified.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],sources=files,metrics=table,eligible_for_clean_rollout=eligible,
                    triggered_sensor_windows=sum(w['gain']>0 for w in windows),triggered_held_windows=sum(r['gain']>0 for r in validation),
                    sensor_rows=rows,held_rows=validation,optimizer_updates=0,new_scored_rollouts=0))
    print('CAMERA_RELIABILITY_ACTION_VERIFIED',table,eligible,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest='stage',required=True)
    modes.add_parser('freeze')
    modes.add_parser('gpu').add_argument('lane',choices=('0','1','held'))
    modes.add_parser('audit').add_argument('jobs',nargs=3)
    args=vars(cli.parse_args())
    {'freeze':freeze,'gpu':gpu,'audit':audit}[args.pop('stage')](**args)

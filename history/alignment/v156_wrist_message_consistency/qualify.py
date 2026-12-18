"""Learn an action-facing wrist representation that tolerates missing reader messages."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
from statistics import mean,median

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v126_future_noise_consistency.qualify import consistency_loss
from v154_wrist_metric_correspondence.qualify import roundtrip


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
HISTORICAL=ROOT/'alignment/v154_wrist_metric_correspondence/native_schedule.json'
ARMS=('matched_native','consistent_messages')
START,STEPS=5000,128


def read(path):
    return json.loads(Path(path).read_text())


def mask_for(seed,device):
    """Seven positions out of each 7×7 wrist quadrant."""
    rng=torch.Generator().manual_seed(seed)
    dropped=torch.zeros((14,14),dtype=torch.bool)
    for y in (0,7):
        for x in (0,7):
            pick=torch.randperm(49,generator=rng)[:7]
            dropped[y+pick//7,x+pick%7]=True
    assert int(dropped.sum())==28
    return dropped.to(device)


def drop_input(memory,mask):
    assert memory.shape[:2]==(1,784)
    width=memory.shape[-1]
    arranged=memory.reshape(2,14,28,width)
    current_wrist=arranged[0,:,14:]
    reference=current_wrist[~mask].detach().float().mean(dim=0).to(current_wrist.dtype)
    modified=torch.where(mask[...,None], reference, current_wrist)
    current=torch.cat((arranged[0,:,:14].detach(),modified),dim=1)
    return torch.stack((current,arranged[1].detach())).reshape_as(memory)


def assert_wrist_gradient(value,mask):
    slots=value.reshape(2,14,28,-1)
    assert not bool(slots[1].any()) and not bool(slots[0,:,:14].any())
    assert not bool(slots[0,:,14:][mask].any()) and bool(slots[0,:,14:][~mask].any())


def self_test():
    rng=torch.Generator().manual_seed(156)
    base=torch.randn(1,784,6,generator=rng,requires_grad=True)
    initial=torch.get_rng_state()
    keep=mask_for(13,base.device)
    changed=drop_input(base,keep)
    assert torch.equal(initial,torch.get_rng_state())
    assert torch.equal(keep,mask_for(13,base.device)) and not torch.equal(keep,mask_for(14,base.device))
    modified=((changed!=base).any(dim=-1)).reshape(2,14,28)
    assert torch.equal(modified[0,:,14:],keep) and not bool(modified[0,:,:14].any()) and not bool(modified[1].any())
    changed.square().sum().backward()
    assert_wrist_gradient(base.grad,keep)
    return dict(mask_exact_28=True,no_global_rng_advance=True,unchanged_camera_and_future_exact=True,
                only_kept_current_wrist_receives_aux_direct_gradient=True)


def freeze():
    assert not PLAN.exists()
    p=read(HISTORICAL)
    assert p['training_clean_only']
    _,cp=pinned_model('none')
    assert cp['step']==START and p['initial_native_5k_sha256']==cp['sha256']
    val=native_plan()['validation_indices']
    assert len(val)==142
    files=(Path(__file__),BASE/'QUALIFY_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',BASE/'verify.py',HISTORICAL,
           ROOT/'dataset_split_v3.json',ROOT/'alignment/v7/readout.py',ROOT/'alignment/v6/readout.py',
           ROOT/'alignment/v126_future_noise_consistency/qualify.py',ROOT/'alignment/v154_wrist_metric_correspondence/qualify.py',
           ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh')
    plan=dict(utc=now(),sources={str(f.relative_to(ROOT)):sha(f) for f in files},
              train=p['rows'][:STEPS],validation=val,base_5k_sha256=cp['sha256'],arms=list(ARMS),
              masks='same 28/196 current wrist positions across all eight reader memories in a single alternate forward',
              train_calibration=list(range(5300,5308)),grad_ratio=.15,probe_tests=self_test(),
              future_noise_or_input_rgb_modified=False,no_Plus_inputs=True,training_clean_only=True,
              scale_test='clean held alternative-masked velocity error lower and native clean sampled MAE and first four within 1.05')
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print(plan['probe_tests'],flush=True)


def native_reader(rt, memories, item, seed, proof=False):
    head=rt.model.action_model
    velocity, noising=[],[]
    out=head.native.action_decoder.register_forward_hook(lambda _m,_a,x:velocity.append(x))
    inp=head.native.action_encoder.register_forward_pre_hook(
        lambda _m,args:noising.append(tuple(x.detach() for x in args))) if proof else None
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            fm=rt.action_loss(memories,item)
    finally:
        out.remove()
        if inp is not None:
            inp.remove()
    horizon=item['actions'].shape[0]
    assert len(velocity)==1 and head.routing_trace==list(range(8)) and head._memories is None
    return fm,velocity[0][:,-horizon:],noising


def forward(rt,item,index,valseed=False,alt=True,proof=False):
    seed=(200000 if valseed else 100000)+index
    features,metadata=rt.action_conditioning_pass(item['current'],seed)
    assert not metadata['GT_future_in_condition'] and features[17].shape==(1,784,2048)
    values=rt.memories(features,item['current'])
    train_seed=(600000 if valseed else 500000)+index
    fm, full, full_noise=native_reader(rt,values,item,train_seed,proof)
    if not alt:
        return fm,None,None,None
    mask=mask_for(seed+1800000,values[0].device)
    masked=[drop_input(x,mask) for x in values]
    _, student, student_noise=native_reader(rt,masked,item,train_seed,proof)
    valid=torch.as_tensor(item['action_mask'],dtype=torch.float32,device=values[0].device)[None].expand_as(student)
    auxiliary=consistency_loss(student,full.detach(),valid)
    if proof:
        assert len(full_noise)==len(student_noise)==1 and all(torch.equal(x,y) for x,y in zip(full_noise[0],student_noise[0],strict=True))
        assert float(auxiliary.detach())>0
    return fm,auxiliary,values,mask


def norm(gradients):
    return math.sqrt(sum(float(x.float().square().sum()) for x in gradients if x is not None))


def calibration(rt,plan):
    data=Windows('train')
    rt.train_mode()
    rows=[]
    for i in plan['train_calibration']:
        fm,aux,memories,mask=forward(rt,data.get(i),i,proof=True)
        expected=torch.autograd.grad(fm,memories,retain_graph=True)
        actual=torch.autograd.grad(aux,memories)
        for gradient in actual:
            assert_wrist_gradient(gradient,mask)
        rows.append(dict(step=i+1,clean=norm(expected),aux=norm(actual)))
    assert all(min(r['clean'],r['aux'])>0 for r in rows)
    return plan['grad_ratio']*median(r['clean']/r['aux'] for r in rows),rows


def update(rt,opt,data,row,weight,probe):
    index,window=row['index'],row['window']
    item=data.at(window)
    assert item['split']=='train' and item['key']==row['reference']['key']
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    # Both arms use the exact original clean action and video training terms.
    fm,aux,memories,mask=forward(rt,item,index,alt=bool(weight),proof=probe)
    evidence=None
    if probe:
        params=[v for v in rt.e.transformer.parameters() if v.requires_grad]
        gradients=torch.autograd.grad(aux,[*memories,*params],retain_graph=True,allow_unused=True)
        for value in gradients[:8]:
            assert_wrist_gradient(value,mask)
        influence=norm(gradients[8:])
        assert influence>0
        evidence=dict(video_lora_gradient=influence,original_action_noise_and_time_exact=True,dropped_patches=int(mask.sum()),
                      only_current_wrist_aux_direct_gradient=True)
    loss=fm if aux is None else fm+weight*aux
    loss.backward()
    video_loss=None
    if item['future_valid'].all():
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
        video.backward()
        video_loss=float(video.detach())
    total=torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad],1.)
    assert torch.isfinite(total) and torch.isfinite(loss)
    opt.step()
    return dict(step=index+1,key=item['key'],action=float(fm.detach()),video=video_loss,
                auxiliary=float(aux.detach()) if aux is not None else None,evidence=evidence)


@torch.no_grad()
def validate(rt,indices):
    rt.model.eval()
    val=Windows('validation')
    rows=[]
    for i in indices:
        item=val.get(i)
        fm,aux,_,_=forward(rt,item,i,valseed=True)
        physical=normalized_actions(rt.predict_action(item['current'],156000+i),rt.adapter.stats)
        err=np.abs(physical[:,:6]-item['actions'][:,:6]); mask=item['action_mask'][:,:6].astype(bool)
        rows.append(dict(key=item['key'],action_fm=float(fm),mask_velocity_mse=float(aux),mae=float(err[mask].mean()),
                         first_four=float(err[:4][mask[:4]].mean())))
    return dict(rows=rows,metrics={name:mean(r[name] for r in rows) for name in ('action_fm','mask_velocity_mse','mae','first_four')})


def run():
    device=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==h for name,h in p['sources'].items()) and p['probe_tests']==self_test()
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}'; out.mkdir()
    rt=restore(out/'runtime',native_plan())
    base,cp=pinned_model('none')
    assert cp['sha256']==p['base_5k_sha256'] and rt.teacher is None
    opt=optimizer(rt)
    assert load(cp['receipt'],rt,base,opt)['step']==START
    initial=fingerprint(rt.model)
    val=validate(rt,p['validation'])
    weight,trace=calibration(rt,p)
    assert 0.<weight<10. and np.isfinite(weight)
    write(out/'initial.json',dict(validation=val,weight=weight,calibration=trace))
    result={}
    for arm in ARMS:
        load(cp['receipt'],rt,base,opt)
        assert fingerprint(rt.model)==initial
        data=Windows('train')
        updates=[]; gradient=None
        with (out/f'{arm}_updates.jsonl').open('x',buffering=1) as log:
            for r in p['train']:
                z=update(rt,opt,data,r,weight if arm=='consistent_messages' else 0.,arm=='consistent_messages' and gradient is None)
                updates.append(z)
                gradient=gradient or z['evidence']
                log.write(json.dumps(z)+'\n')
                if arm=='matched_native':
                    expected=r['reference']
                    assert (z['key'],z['action'],z['video'])==(expected['key'],expected['action'],expected['video']),z['step']
                if len(updates)%16==0:
                    print('WRIST_MESSAGE_UPDATES',arm,len(updates),flush=True)
        after=validate(rt,p['validation'])
        result[arm]=dict(validation=after,gradient=gradient,updates=len(updates),checkpoint_exact=roundtrip(rt,opt,data,p),
                         update_sha256=sha(out/f'{arm}_updates.jsonl'),weight_fingerprint=fingerprint(rt.model))
        write(out/f'{arm}_completed.json',result[arm])
    assert result['matched_native']['weight_fingerprint']!=result['consistent_messages']['weight_fingerprint']
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],base_5k_sha256=cp['sha256'],
                                   results=result,no_new_rollouts=True,no_shared_writes=True,policy_input_original_RGB=True))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()

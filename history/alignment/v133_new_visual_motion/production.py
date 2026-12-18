"""Train clean motion alignment and preserve the original control interface."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.capacity import forecast
from v129_motion_correspondence.qualify import actor
from v130_wrist_feature_guard.development import ASSETS as GUARD_ASSETS, LIMIT as GUARD_LIMIT, PLAN as GUARD_PLAN

from .probe import TARGETS, read
from .qualify import ARMS, BASE, COUNT, FIRST, PLAN as SHORT, loss, new_head, targets_at, validate


OUT = BASE/'production'
PLAN = OUT/'plan.json'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v133_new_visual_motion'
TRAIN_BYTES, EVAL_BYTES = 235_000_000, 350_000_000
LAST = 10000


def capacity():
    sampled = forecast(lock=False, write_artifact=False)
    wrist = max(0, GUARD_LIMIT-used_bytes(GUARD_ASSETS)) if GUARD_PLAN.exists() else 0
    current = max(0, TRAIN_BYTES-used_bytes(ASSETS/'training')) + max(0, EVAL_BYTES-used_bytes(ASSETS/'evaluation'))
    projected = sampled['projected_bytes'] + wrist + current
    return dict(utc=now(), measured=sampled, v130_remaining=wrist, v133_remaining=current, projected_bytes=projected,
                admitted=projected<=reference.CAP, hard_cap=reference.CAP)


def qualification():
    job=read(BASE/'joint_submission.json')['job']
    assert observe(job)==('COMPLETED','0:0')
    path=BASE/f'JOINT_GPU_{job}/completed.json'
    receipt=read(path);short=read(SHORT)
    assert receipt['status']=='matched_motion_gradient_and_clean_qualification' and receipt['plan_sha256']==short['identity_sha256']
    assert receipt['new_rollouts']==receipt['Plus_inputs']==0
    control,candidate=(receipt['results'][key] for key in ARMS)
    assert control['gradient'] is None and candidate['gradient']['future_exterior']>0 and candidate['gradient']['video_LoRA']>0
    assert candidate['gradient']['current']==candidate['gradient']['wrist']==0
    assert all(x['validation']['validation_windows']==142 and x['validation']['validation_episodes']==71 for x in (control,candidate))
    assert all([v['index'] for v in x['updates']]==short['train'] for x in (control,candidate))
    control_mae=control['validation']['sampled_continuous_MAE']
    candidate_mae=candidate['validation']['sampled_continuous_MAE']
    native=ROOT/'alignment/v107_action_key_main'
    history=read(native/'none_completed.json')
    assert sha(history['result'])==history['sha256']
    restored=read(history['result'])
    log=Path(history['result']).with_name('updates.jsonl')
    with log.open() as source:
        prior=[s for line in source if FIRST<(s:=json.loads(line))['step']<=FIRST+COUNT]
    assert len(prior)==COUNT
    exact=all((a['index']+1,a['action'],a['video'])==(b['step'],b['action_loss'],b['video_loss'])
              for a,b in zip(control['updates'],prior,strict=True))
    comparator=next(x for x in restored['checkpoints'] if x['step']==LAST)
    assert sha(comparator['receipt']['path'])==comparator['receipt']['sha256']
    evidence=dict(utc=now(),job=job,receipt=str(path),receipt_sha256=sha(path),gradient=candidate['gradient'],
                  readout_only_clean_MAE=control_mae,aligned_clean_MAE=candidate_mae,
                  readout_only_motion=control['validation']['metric'],aligned_motion=candidate['validation']['metric'],
                  historic_native_losses_match=exact,control_log_sha256=sha(log),
                  eligible=exact and candidate_mae<=1.05*control_mae,weight=receipt['weight'])
    return evidence, comparator


def freeze():
    assert not PLAN.exists()
    OUT.mkdir(exist_ok=True)
    evidence,comparator=qualification()
    write(OUT/'qualification_audit.json',evidence)
    if not evidence['eligible']:
        return 'verification_needs_review'
    manifest,protocol=reference.checked()
    with storage_snapshot_lock():
        cap=capacity()
        write(OUT/'capacity.json',cap)
        if not cap['admitted']:
            return 'waiting_for_storage'
        files=(Path(__file__),BASE/'TRAIN_GPU.sbatch',Path(evidence['receipt']),SHORT,BASE/'qualify.py',BASE/'mine.py',
               BASE/'probe.py',TARGETS,reference.MANIFEST,ROOT/'dataset_split_v3.json',ROOT/'alignment/v129_motion_correspondence/production/plan.json')
        p=dict(utc=now(),qualification=evidence,shared_capacity=cap,clean_train_only=True,native=read(SHORT)['native'],
               start=FIRST,target=LAST,control_10000=comparator,cases=manifest['case_ids'],protocol=protocol['identity_sha256'],
               sources={str(f):sha(f) for f in files})
        p['identity_sha256']=digest(p)
        write(PLAN,p)
    return 'admitted'


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['clean_train_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def terminal_candidate(rt,head,opt,aux_opt,coverage,p,job,step):
    auxiliary_before=cpu_copy(aux_opt.state_dict())
    with storage_snapshot_lock():
        assert capacity()['admitted']
        folder=ASSETS/'training'/f'GPU_{job}'
        receipt=save(folder/f'step_{step:05d}.pt.gz',rt,opt,step,coverage,p,include_optimizer=True)
        artifact=folder/f'auxiliary_{step:05d}.pt'
        partial=artifact.with_suffix('.partial'); assert not artifact.exists() and not partial.exists()
        torch.save(dict(head=cpu_copy(head.state_dict()),optimizer=auxiliary_before,step=step,plan=p['identity_sha256']),partial)
        partial.replace(artifact)
        assert used_bytes(ASSETS/'training')<=TRAIN_BYTES
    original=state(rt,opt)
    val=Windows('validation');current=val.get(0)['current'];physical=rt.predict_action(current,7)
    h=[x.detach().clone() for x in head.parameters()]
    with torch.no_grad():
        next(v for v in rt.model.parameters() if v.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        next(head.parameters()).add_(.01)
    load(receipt,rt,p,opt)
    aux=torch.load(artifact,weights_only=True)
    assert aux['step']==step and aux['plan']==p['identity_sha256']
    head.load_state_dict(aux['head']);aux_opt.load_state_dict(aux['optimizer'])
    assert all(torch.equal(x,y) for x,y in zip(h,head.parameters(),strict=True))
    assert same_values(auxiliary_before,cpu_copy(aux_opt.state_dict()))
    assert same_values(original,state(rt,opt)) and np.array_equal(physical,rt.predict_action(current,7))
    assert rt.teacher is None and rt.model.action_model.routing_trace==list(range(8))*4
    return dict(step=step,receipt=receipt,auxiliary=str(artifact),auxiliary_sha256=sha(artifact),
                fingerprint=fingerprint(rt.model),full_restore_exact=True)


def run():
    info=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked()
    job=os.environ['SLURM_JOB_ID'];out=OUT/f'GPU_{job}';out.mkdir()
    base=native_plan();origin,model=pinned_model('none');assert base['checkpoint_sha256']==model['sha256']==p['native']
    rt=restore(out/'runtime',base);opt=optimizer(rt)
    saved=load(model['receipt'],rt,origin,opt);assert saved['step']==FIRST
    del saved
    head=new_head()
    aux_opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001)
    weight=p['qualification']['weight']
    data=Windows('train');valid=read(TARGETS)['validation'];checkpoints=[]
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        for i in range(FIRST,LAST):
            item=data.get(i);rt.train_mode();opt.zero_grad(set_to_none=True);aux_opt.zero_grad(set_to_none=True)
            a,h=actor(rt,item,i)
            target=targets_at(data,data.spec(i));extra=None if target is None else loss(head,h,target)
            a.backward(retain_graph=extra is not None)
            if extra is not None:
                (extra*weight).backward();aux_opt.step()
            video=None
            if item['future_valid'].all():
                video=rt.video_training_pass(item['current'],item['future_rgb'],110000+i);video.backward()
            clipped=torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad],1.)
            assert torch.isfinite(clipped) and torch.isfinite(a) and (extra is None or torch.isfinite(extra))
            opt.step()
            step=i+1
            row=dict(step=step,action=float(a.detach()),auxiliary=float(extra.detach()) if extra is not None else None,
                     video=float(video.detach()) if video is not None else None)
            stream.write(json.dumps(row)+'\n')
            if step==FIRST+1 or step%100==0:
                write(out/'progress.json',dict(utc=now(),job=job,step=step));print('MOTION_ALIGNMENT',row,flush=True)
            if step in (7500,LAST):
                detail=out/f'clean_validation_{step}.json'
                write(detail,validate(rt,head,valid))
                point=terminal_candidate(rt,head,opt,aux_opt,data.coverage_report(),p,job,step)
                checkpoints.append(dict(point,validation=str(detail),validation_sha256=sha(detail)))
    coverage=data.coverage_report();assert coverage['split']=='train' and coverage['unique_episodes']==308
    write(out/'completed.json',dict(utc=now(),job=job,node=info['NodeList'],status='full_clean_motion_alignment_complete',
                                    plan_sha256=p['identity_sha256'],coverage=coverage,new_updates=LAST-FIRST,
                                    checkpoints=checkpoints,selected=checkpoints[-1],teacher_or_aux_in_policy=False,
                                    updates_sha256=sha(out/'updates.jsonl'),Plus_data_used=False,new_rollouts=0))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=OUT/'submission.json'
        assert not receipt.exists()
        admission='admitted' if PLAN.exists() else freeze()
        if admission!='admitted':
            write(OUT/'admission_pending.json',dict(utc=now(),reason=admission,job=os.environ['SLURM_JOB_ID']))
            return
        p=checked()
        gpu=submit(['--time-min=03:15:00',str(BASE/'TRAIN_GPU.sbatch')])
        if gpu is None:
            write(OUT/'admission_pending.json',dict(utc=now(),reason='slurm_user_submission_capacity'))
            return
        write(receipt,dict(utc=now(),training_job=gpu,plan_sha256=p['identity_sha256'],CPU_job=os.environ['SLURM_JOB_ID']))
        print('submitted',gpu,flush=True)


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--dispatch',action='store_true')
    dispatch() if cli.parse_args().dispatch else run()
